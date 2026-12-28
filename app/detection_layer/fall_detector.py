"""
BiLSTM Fall Detection Engine (Detection Layer)
Two-stage real-time fall detection pipeline matching the trained GMDCSA model:
- Stage 1: YOLO26s-Pose (`models/yolo26s-pose.pt`) extracts 17 COCO skeleton keypoints
  and person bounding boxes per frame (supports batched multi-camera inference).
- Stage 2: Enhanced Conv1D-BiLSTM (`models/fall_bilstm_best.pth`) classifies 24-frame
  sequences of 71 biomechanical features (34 hip-centered torso-normalized keypoints +
  34 joint velocities + 3 geometric posture features: spine angle, aspect ratio,
  head-to-hip vertical difference).

Maintains independent IoU-tracked 24-frame sequence buffers per person (and per
camera) so multi-worker CCTV scenes never mix joint velocities across individuals.
"""

from collections import deque
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from ultralytics import YOLO
from app.config.defaults import (
    DEFAULT_FALL_CONFIRM_WINDOWS,
    DEFAULT_FALL_MODEL_PATH,
    DEFAULT_FALL_SEQ_LENGTH,
    DEFAULT_FALL_THRESHOLD,
    DEFAULT_POSE_MODEL_PATH,
    INFERENCE_IMAGE_SIZE,
)
from app.detection_layer.detector import _precision_kwargs


class EnhancedFallBiLSTM(nn.Module):
    """Exact Conv1D + 2-layer Bidirectional LSTM architecture trained in FallDetectnew.ipynb."""

    def __init__(self, input_size: int = 71, hidden_size: int = 64, num_layers: int = 2) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(input_size, 64, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.bilstm = nn.LSTM(
            64,
            hidden_size,
            num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.3,
        )
        # Bidirectional (hidden_size * 2) * 2 (Mean + Max pooling) = hidden_size * 4
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 4, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv1(x.transpose(1, 2))).transpose(1, 2)
        out, _ = self.bilstm(x)
        avg_pool = out.mean(dim=1)
        max_pool = out.max(dim=1).values
        return self.classifier(torch.cat([avg_pool, max_pool], dim=1))


@st.cache_resource
def load_pose_model(model_path: str = DEFAULT_POSE_MODEL_PATH) -> YOLO:
    """Load and cache a single YOLO pose model instance per session."""
    return YOLO(model_path)


@st.cache_resource
def load_fall_model(model_path: str = DEFAULT_FALL_MODEL_PATH) -> EnhancedFallBiLSTM:
    """Load and cache the trained EnhancedFallBiLSTM weights once per session."""
    model = EnhancedFallBiLSTM(input_size=71, hidden_size=64, num_layers=2)
    try:
        state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    except TypeError:
        state_dict = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model


def _ensure_fall_device(fall_model: EnhancedFallBiLSTM, device: str) -> torch.device:
    target = torch.device(device)
    current = next(fall_model.parameters()).device
    if current != target:
        fall_model.to(target)
        fall_model.eval()
    return target


def warmup_fall_pipeline(
    pose_model: YOLO,
    fall_model: EnhancedFallBiLSTM,
    device: str = "cpu",
    use_half: bool = False,
    imgsz: int = INFERENCE_IMAGE_SIZE,
) -> None:
    """Warm up both YOLO-Pose and BiLSTM once per (device, half, imgsz) signature."""
    half_flag = bool(use_half and str(device).startswith("cuda"))
    sig = (str(device), half_flag, int(imgsz))
    if getattr(fall_model, "_warmed_signature", None) == sig:
        return

    dev = _ensure_fall_device(fall_model, device)
    dummy_img = np.zeros((int(imgsz), int(imgsz), 3), dtype=np.uint8)
    dummy_seq = torch.zeros((1, DEFAULT_FALL_SEQ_LENGTH, 71), dtype=torch.float32, device=dev)
    try:
        with torch.inference_mode():
            pose_model.predict(
                dummy_img,
                device=device,
                imgsz=int(imgsz),
                verbose=False,
                **_precision_kwargs(device, use_half),
            )
            _ = fall_model(dummy_seq)
        setattr(fall_model, "_warmed_signature", sig)
    except Exception:
        pass


def compute_frame_features(
    kpts: Optional[np.ndarray],
    prev_norm_kpts: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Compute the 71 biomechanical features from 17 normalized COCO keypoints (xyn):
    - 34 hip-centered, torso-length-normalized coordinates
    - 34 frame-to-frame joint velocities
    - 3 geometric posture features (spine angle rad, bbox aspect ratio, head-to-hip y)
    """
    if kpts is None or np.abs(kpts).sum() == 0:
        return (
            np.zeros(71, dtype=np.float32),
            np.zeros((17, 2), dtype=np.float32),
            0.0,
        )

    hip_center = (kpts[11] + kpts[12]) / 2.0
    shoulder_center = (kpts[5] + kpts[6]) / 2.0
    torso_vec = shoulder_center - hip_center
    torso_len = max(float(np.linalg.norm(torso_vec)), 1e-4)

    # 1. Scale-normalized positions (34)
    norm_kpts = ((kpts - hip_center) / torso_len).astype(np.float32)

    # 2. Frame-to-frame velocities (34)
    if np.abs(prev_norm_kpts).sum() > 0:
        velocity = (norm_kpts - prev_norm_kpts).astype(np.float32)
    else:
        velocity = np.zeros((17, 2), dtype=np.float32)

    # 3. Geometric posture features (3)
    spine_angle = float(np.arctan2(abs(torso_vec[0]), abs(torso_vec[1]) + 1e-4))
    valid_pts = kpts[np.abs(kpts).sum(axis=1) > 0]
    if len(valid_pts) > 1:
        w = float(valid_pts[:, 0].max() - valid_pts[:, 0].min())
        h = max(float(valid_pts[:, 1].max() - valid_pts[:, 1].min()), 1e-4)
        aspect_ratio = w / h
    else:
        aspect_ratio = 1.0
    head_hip_y = float(norm_kpts[0, 1])

    geom = np.array([spine_angle, aspect_ratio, head_hip_y], dtype=np.float32)
    features = np.concatenate([norm_kpts.flatten(), velocity.flatten(), geom]).astype(np.float32)
    return features, norm_kpts, float(np.degrees(spine_angle))


def _bbox_iou(a: List[float], b: List[float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
    area_b = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
    return inter / (area_a + area_b - inter)


class FallDetectionEngine:
    """
    Per-camera multi-person fall detection state machine.
    Maintains an independent 24-frame sequence buffer and confirmation streak for
    every tracked person so crowded CCTV views never mix keypoints across workers.
    """

    def __init__(
        self,
        seq_length: int = DEFAULT_FALL_SEQ_LENGTH,
        fall_threshold: float = DEFAULT_FALL_THRESHOLD,
        confirm_windows: int = DEFAULT_FALL_CONFIRM_WINDOWS,
        iou_threshold: float = 0.25,
        max_age: int = 30,
    ) -> None:
        self.seq_length = max(8, int(seq_length))
        self.fall_threshold = float(fall_threshold)
        self.confirm_windows = max(1, int(confirm_windows))
        self.iou_threshold = float(iou_threshold)
        self.max_age = max(5, int(max_age))
        self._next_pose_id = 1
        # pose_id -> track dict
        self._tracks: Dict[int, Dict[str, Any]] = {}

    def _extract_pose_persons(self, pose_result: Any) -> List[Tuple[List[float], np.ndarray]]:
        """Extract (bbox_xyxy, keypoints_xyn_17x2) pairs from a YOLO-Pose result."""
        if (
            pose_result is None
            or pose_result.keypoints is None
            or pose_result.keypoints.xyn is None
            or len(pose_result.keypoints.xyn) == 0
        ):
            return []

        kpts_all = pose_result.keypoints.xyn.cpu().numpy()
        boxes_all = (
            pose_result.boxes.xyxy.cpu().numpy().tolist()
            if pose_result.boxes is not None and len(pose_result.boxes) == len(kpts_all)
            else [[0.0, 0.0, 1.0, 1.0]] * len(kpts_all)
        )

        persons: List[Tuple[List[float], np.ndarray]] = []
        for bbox, kpts in zip(boxes_all, kpts_all):
            if kpts.shape[0] == 17:
                persons.append((bbox, kpts.astype(np.float32)))
        return persons

    def evaluate_pose_result(
        self,
        pose_result: Any,
        fall_model: EnhancedFallBiLSTM,
        device: str = "cpu",
        pose_ms: float = 0.0,
    ) -> Dict[str, Any]:
        """Update per-person 24-frame buffers from a YOLO-Pose result and run BiLSTM."""
        persons = self._extract_pose_persons(pose_result)

        # Match detected pose persons to existing per-person buffers via IoU
        candidates: List[Tuple[float, int, int]] = []
        for pid, tr in self._tracks.items():
            for idx, (bbox, _) in enumerate(persons):
                iou = _bbox_iou(tr["bbox"], bbox)
                if iou >= self.iou_threshold:
                    candidates.append((iou, pid, idx))

        candidates.sort(key=lambda item: item[0], reverse=True)
        matched_tracks = set()
        matched_persons = set()
        active_pids: List[int] = []

        for _, pid, idx in candidates:
            if pid in matched_tracks or idx in matched_persons:
                continue
            matched_tracks.add(pid)
            matched_persons.add(idx)
            bbox, kpts = persons[idx]
            tr = self._tracks[pid]
            feats, norm_kpts, spine_deg = compute_frame_features(kpts, tr["prev_norm_kpts"])
            tr["bbox"] = bbox
            tr["prev_norm_kpts"] = norm_kpts
            tr["spine_deg"] = spine_deg
            tr["buffer"].append(feats)
            tr["missed"] = 0
            active_pids.append(pid)

        # Age out unseen pose tracks
        for pid in list(self._tracks.keys()):
            if pid not in matched_tracks:
                self._tracks[pid]["missed"] += 1
                if self._tracks[pid]["missed"] > self.max_age:
                    del self._tracks[pid]

        # Spawn fresh buffers for newly seen persons
        for idx, (bbox, kpts) in enumerate(persons):
            if idx in matched_persons:
                continue
            pid = self._next_pose_id
            self._next_pose_id += 1
            prev_zero = np.zeros((17, 2), dtype=np.float32)
            feats, norm_kpts, spine_deg = compute_frame_features(kpts, prev_zero)
            buf: deque = deque(maxlen=self.seq_length)
            buf.append(feats)
            self._tracks[pid] = {
                "bbox": bbox,
                "prev_norm_kpts": norm_kpts,
                "spine_deg": spine_deg,
                "buffer": buf,
                "fall_streak": 0,
                "fall_prob": 0.0,
                "missed": 0,
            }
            active_pids.append(pid)

        # Batch BiLSTM inference across all active persons whose 24-frame buffer is full
        ready_pids = [
            pid for pid in active_pids
            if len(self._tracks[pid]["buffer"]) == self.seq_length
        ]
        t_lstm0 = time.perf_counter()
        if ready_pids:
            dev = _ensure_fall_device(fall_model, device)
            seq_np = np.stack(
                [np.asarray(self._tracks[pid]["buffer"], dtype=np.float32) for pid in ready_pids],
                axis=0,
            )
            seq_tensor = torch.from_numpy(seq_np).to(dev)
            with torch.inference_mode():
                logits = fall_model(seq_tensor)
                probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy().tolist()

            for pid, prob in zip(ready_pids, probs):
                tr = self._tracks[pid]
                tr["fall_prob"] = float(prob)
                if prob >= self.fall_threshold:
                    tr["fall_streak"] += 1
                else:
                    tr["fall_streak"] = 0
        bilstm_ms = round((time.perf_counter() - t_lstm0) * 1000.0, 2)

        person_falls: List[Dict[str, Any]] = []
        max_fall_prob = 0.0
        max_spine_deg = 0.0
        max_buf = 0
        any_confirmed_fall = False

        for pid in active_pids:
            tr = self._tracks[pid]
            buf_len = len(tr["buffer"])
            prob = float(tr["fall_prob"]) if buf_len == self.seq_length else 0.0
            is_fall = (
                buf_len == self.seq_length
                and tr["fall_streak"] >= self.confirm_windows
            )
            max_buf = max(max_buf, buf_len)
            if is_fall:
                any_confirmed_fall = True
            if prob >= max_fall_prob:
                max_fall_prob = prob
                max_spine_deg = float(tr["spine_deg"])
            person_falls.append(
                {
                    "pose_id": pid,
                    "bbox": tr["bbox"],
                    "fall_prob": round(prob, 3),
                    "is_fall": is_fall,
                    "spine_deg": round(float(tr["spine_deg"]), 1),
                    "buffer_fill": buf_len,
                }
            )

        if any_confirmed_fall:
            status = "FALL DETECTED"
        elif max_buf >= self.seq_length:
            status = "NORMAL"
        else:
            status = "BUFFERING"

        return {
            "enabled": True,
            "fall_detected": any_confirmed_fall,
            "max_fall_prob": round(max_fall_prob, 3),
            "max_spine_tilt_deg": round(max_spine_deg, 1),
            "buffer_frames": max_buf,
            "seq_length": self.seq_length,
            "status": status,
            "pose_ms": round(pose_ms, 2),
            "bilstm_ms": bilstm_ms,
            "total_ms": round(pose_ms + bilstm_ms, 2),
            "person_falls": person_falls,
        }


def run_fall_detection(
    pose_model: YOLO,
    fall_model: EnhancedFallBiLSTM,
    frame: np.ndarray,
    engine: FallDetectionEngine,
    device: str = "cpu",
    use_half: bool = False,
    imgsz: int = INFERENCE_IMAGE_SIZE,
) -> Dict[str, Any]:
    """Run Stage-1 YOLO-Pose + Stage-2 BiLSTM fall detection on a single camera frame."""
    t0 = time.perf_counter()
    with torch.inference_mode():
        pose_results = pose_model.predict(
            frame,
            device=device,
            imgsz=int(imgsz),
            verbose=False,
            **_precision_kwargs(device, use_half),
        )
    pose_ms = (time.perf_counter() - t0) * 1000.0
    return engine.evaluate_pose_result(
        pose_results[0],
        fall_model=fall_model,
        device=device,
        pose_ms=pose_ms,
    )


def run_batch_fall_detection(
    pose_model: YOLO,
    fall_model: EnhancedFallBiLSTM,
    frames_by_cam: Dict[str, np.ndarray],
    engines_by_cam: Dict[str, FallDetectionEngine],
    device: str = "cpu",
    use_half: bool = False,
    imgsz: int = INFERENCE_IMAGE_SIZE,
) -> Tuple[Dict[str, Dict[str, Any]], float]:
    """
    Run single-pass batched YOLO-Pose across multiple cameras simultaneously, then
    update each camera's isolated `FallDetectionEngine`.
    """
    if not frames_by_cam:
        return {}, 0.0

    cam_ids = list(frames_by_cam.keys())
    frame_list = [frames_by_cam[cid] for cid in cam_ids]

    t0 = time.perf_counter()
    with torch.inference_mode():
        batch_pose = pose_model.predict(
            frame_list,
            device=device,
            imgsz=int(imgsz),
            verbose=False,
            **_precision_kwargs(device, use_half),
        )
    batch_pose_ms = (time.perf_counter() - t0) * 1000.0
    per_cam_pose_ms = batch_pose_ms / max(len(cam_ids), 1)

    results_by_cam: Dict[str, Dict[str, Any]] = {}
    total_bilstm_ms = 0.0
    for cid, pres in zip(cam_ids, batch_pose):
        eng = engines_by_cam.setdefault(cid, FallDetectionEngine())
        f_res = eng.evaluate_pose_result(
            pres,
            fall_model=fall_model,
            device=device,
            pose_ms=per_cam_pose_ms,
        )
        total_bilstm_ms += f_res["bilstm_ms"]
        results_by_cam[cid] = f_res

    return results_by_cam, round(batch_pose_ms + total_bilstm_ms, 2)
