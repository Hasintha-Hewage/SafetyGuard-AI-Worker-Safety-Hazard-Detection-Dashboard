"""
YOLO Detection & Frame Annotation Layer (Detection Layer)
Handles model caching, hardware-aware single and multi-camera batched inference
(GPU CUDA FP16/FP32, MPS, or CPU), independent per-camera worker tracking,
one-time warm-up, active class filtering, lightweight skipped-frame overlays,
and display-sized OpenCV banner rendering.
"""

import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
import streamlit as st
import torch
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG
from app.config.defaults import (
    COMPLIANT_COLOR,
    DEFAULT_MODEL_PATH,
    INFERENCE_IMAGE_SIZE,
    PPE_REGISTRY,
    VIOLATION_COLOR,
    hex_to_bgr,
)

# Color palette for clean semantic box overlays (BGR)
_PERSON_OK_BGR = hex_to_bgr(COMPLIANT_COLOR)
_PERSON_HAZ_BGR = hex_to_bgr(VIOLATION_COLOR)
_PPE_BGR = hex_to_bgr("#2563EB")
_EXPOSED_BGR = hex_to_bgr("#F59E0B")
_EXPOSED_CLASS_IDS = {
    rule.exposed_body_class_id
    for rule in PPE_REGISTRY.values()
    if rule.exposed_body_class_id is not None
}
_HELMET_CLASS_IDS = set(PPE_REGISTRY["helmet"].required_class_ids) if "helmet" in PPE_REGISTRY else {10}
_HEAD_CLASS_ID = PPE_REGISTRY["helmet"].exposed_body_class_id if "helmet" in PPE_REGISTRY else 12
_SUPPORTS_QUANTIZE_ARG = hasattr(DEFAULT_CFG, "quantize")


def _precision_kwargs(device: str, use_half: bool) -> Dict[str, Any]:
    """Return FP16/FP32 kwargs compatible with both Ultralytics 8.3 (`half`) and 8.4+ (`quantize`)."""
    half_flag = bool(use_half and str(device).startswith("cuda"))
    if _SUPPORTS_QUANTIZE_ARG:
        return {"quantize": 16} if half_flag else {}
    return {"half": half_flag}


class SimpleCameraTracker:
    """
    Lightweight per-camera IoU tracker with multi-frame confirmation for person
    detections (class_id == 0).

    Mirrors BoT-SORT's noise suppression (high-confidence immediate confirmation,
    tentative `min_hits` gating for weak detections) while remaining completely
    isolated per camera during batched multi-camera GPU inference.
    """

    def __init__(
        self,
        iou_threshold: float = 0.30,
        max_age: int = 15,
        min_hits: int = 2,
        instant_confirm_conf: float = 0.65,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = max(1, int(min_hits))
        self.instant_confirm_conf = float(instant_confirm_conf)
        self._next_id = 1
        # track_id -> {"bbox": [x1, y1, x2, y2], "missed": int, "hits": int, "confirmed": bool}
        self._tracks: Dict[int, Dict[str, Any]] = {}

    @staticmethod
    def _iou(a: List[float], b: List[float]) -> float:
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

    def update(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Assign stable `track_id` values to confirmed person detections and drop
        unconfirmed 1-frame low-confidence phantom persons.
        """
        person_indices = [i for i, d in enumerate(detections) if d["class_id"] == 0]

        if not person_indices:
            for tid in list(self._tracks.keys()):
                self._tracks[tid]["missed"] += 1
                if self._tracks[tid]["missed"] > self.max_age:
                    del self._tracks[tid]
            return detections

        candidates: List[Tuple[float, int, int]] = []
        for tid, tr in self._tracks.items():
            for pi in person_indices:
                score = self._iou(tr["bbox"], detections[pi]["bbox"])
                if score >= self.iou_threshold:
                    candidates.append((score, tid, pi))

        candidates.sort(key=lambda item: item[0], reverse=True)
        matched_tracks = set()
        matched_persons = set()
        unconfirmed_person_indices = set()

        for _, tid, pi in candidates:
            if tid in matched_tracks or pi in matched_persons:
                continue
            matched_tracks.add(tid)
            matched_persons.add(pi)
            tr = self._tracks[tid]
            tr["bbox"] = detections[pi]["bbox"]
            tr["missed"] = 0
            tr["hits"] += 1
            if tr["hits"] >= self.min_hits or detections[pi]["conf"] >= self.instant_confirm_conf:
                tr["confirmed"] = True
            if tr["confirmed"]:
                detections[pi]["track_id"] = tid
            else:
                unconfirmed_person_indices.add(pi)

        # Age out unmatched tracks
        for tid in list(self._tracks.keys()):
            if tid not in matched_tracks:
                self._tracks[tid]["missed"] += 1
                if self._tracks[tid]["missed"] > self.max_age:
                    del self._tracks[tid]

        # Spawn fresh tracks for unmatched persons; gate low-confidence 1-frame flickers
        for pi in person_indices:
            if pi not in matched_persons:
                tid = self._next_id
                self._next_id += 1
                confirmed = (
                    self.min_hits <= 1
                    or detections[pi]["conf"] >= self.instant_confirm_conf
                )
                self._tracks[tid] = {
                    "bbox": detections[pi]["bbox"],
                    "missed": 0,
                    "hits": 1,
                    "confirmed": confirmed,
                }
                if confirmed:
                    detections[pi]["track_id"] = tid
                else:
                    unconfirmed_person_indices.add(pi)

        if not unconfirmed_person_indices:
            return detections
        return [d for idx, d in enumerate(detections) if idx not in unconfirmed_person_indices]


def _item_belongs_to_person(person_box: List[float], item_box: List[float]) -> bool:
    """
    Check whether a PPE/body-part box center falls inside a person's box,
    allowing an 8% upward tolerance above `py1` so hardhats perched at the top
    edge of a person box are never mistakenly dropped.
    """
    px1, py1, px2, py2 = person_box
    top_pad = max(0.0, (py2 - py1) * 0.08)
    ix1, iy1, ix2, iy2 = item_box
    cx = (ix1 + ix2) * 0.5
    cy = (iy1 + iy2) * 0.5
    return (px1 <= cx <= px2) and ((py1 - top_pad) <= cy <= py2)


def filter_false_positive_detections(
    detections: List[Dict[str, Any]],
    min_person_height_px: int = 40,
    drop_unassociated: bool = True,
    suppress_redundant_head: bool = True,
) -> List[Dict[str, Any]]:
    """
    Reduce false positives and overlay clutter before Decision Layer scoring and drawing:
    1. Drop tiny/distant person detections shorter than `min_person_height_px`.
    2. When `drop_unassociated` is True, drop floating background PPE/body detections
       (e.g. false safety-suit, hands, head on machinery) not associated with any valid person.
    3. When `suppress_redundant_head` is True, hide redundant `head` detections on workers
       who already have a confirmed `helmet` detected.
    """
    if not detections:
        return []

    persons = [
        d for d in detections
        if d["class_id"] == 0 and (d["bbox"][3] - d["bbox"][1]) >= min_person_height_px
    ]
    others = [d for d in detections if d["class_id"] != 0]

    if not drop_unassociated:
        return persons + others

    if not persons:
        return []

    # Map each non-person item to its tightest containing person
    kept_by_person: Dict[int, List[Dict[str, Any]]] = {i: [] for i in range(len(persons))}
    for item in others:
        best_idx: Optional[int] = None
        best_area = float("inf")
        for i, p in enumerate(persons):
            if _item_belongs_to_person(p["bbox"], item["bbox"]):
                area = (p["bbox"][2] - p["bbox"][0]) * (p["bbox"][3] - p["bbox"][1])
                if area < best_area:
                    best_area = area
                    best_idx = i
        if best_idx is not None:
            kept_by_person[best_idx].append(item)

    filtered: List[Dict[str, Any]] = list(persons)
    for i, items in kept_by_person.items():
        has_helmet = any(it["class_id"] in _HELMET_CLASS_IDS for it in items)
        for it in items:
            if suppress_redundant_head and has_helmet and it["class_id"] == _HEAD_CLASS_ID:
                continue
            filtered.append(it)

    return filtered


@st.cache_resource
def load_yolo_model(model_path: str = DEFAULT_MODEL_PATH) -> YOLO:
    """Load and cache a single YOLOv8 model instance per session to conserve RAM."""
    return YOLO(model_path)


def warmup_model(
    model: YOLO,
    device: str = "cpu",
    use_half: bool = False,
    imgsz: int = INFERENCE_IMAGE_SIZE,
) -> None:
    """
    Run a single dummy inference pass once per (device, half, imgsz) signature so the
    first real video frame avoids cold-start kernel compilation / JIT overhead.
    """
    half_flag = bool(use_half and str(device).startswith("cuda"))
    sig = (str(device), half_flag, int(imgsz))
    if getattr(model, "_warmed_signature", None) == sig:
        return

    dummy = np.zeros((int(imgsz), int(imgsz), 3), dtype=np.uint8)
    try:
        with torch.inference_mode():
            model.predict(
                dummy,
                device=device,
                imgsz=int(imgsz),
                verbose=False,
                **_precision_kwargs(device, use_half),
            )
        setattr(model, "_warmed_signature", sig)
    except Exception:
        # Never block monitoring if warm-up fails on an unusual backend.
        pass


def get_active_yolo_class_ids(enabled_ppe: Dict[str, bool]) -> List[int]:
    """
    Build the list of YOLO class IDs to detect based on enabled PPE toggles.
    Always includes class 0 ('person'). Missing keys fall back to each rule's
    `default_enabled` so this stays consistent with the Decision Layer.
    """
    active_ids = {0}  # Always detect persons
    for key, rule in PPE_REGISTRY.items():
        if enabled_ppe.get(key, rule.default_enabled):
            active_ids.update(rule.required_class_ids)
            if rule.exposed_body_class_id is not None:
                active_ids.add(rule.exposed_body_class_id)
    return sorted(active_ids)


def _extract_detections(model: YOLO, result: Any) -> List[Dict[str, Any]]:
    detections: List[Dict[str, Any]] = []
    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes.xyxy.cpu().numpy().tolist()
        confs = result.boxes.conf.cpu().numpy().tolist()
        cls_ids = result.boxes.cls.cpu().numpy().astype(int).tolist()
        ids = result.boxes.id
        track_ids = (
            ids.cpu().numpy().astype(int).tolist() if ids is not None else [None] * len(boxes)
        )

        for box, conf, cls_id, tid in zip(boxes, confs, cls_ids, track_ids):
            detections.append(
                {
                    "class_id": cls_id,
                    "class_name": model.names[cls_id],
                    "conf": conf,
                    "bbox": box,
                    "track_id": tid,
                }
            )
    return detections


def run_inference(
    model: YOLO,
    frame: np.ndarray,
    confidence_threshold: float,
    enabled_ppe: Optional[Dict[str, bool]] = None,
    active_classes: Optional[List[int]] = None,
    track: bool = False,
    reset_tracker: bool = False,
    device: str = "cpu",
    use_half: bool = False,
    imgsz: int = INFERENCE_IMAGE_SIZE,
) -> Tuple[Any, List[Dict[str, Any]], float]:
    """
    Execute YOLO inference on a single video frame and extract structured detections.
    """
    start_time = time.perf_counter()

    if active_classes is None and enabled_ppe is not None:
        active_classes = get_active_yolo_class_ids(enabled_ppe)

    kwargs: Dict[str, Any] = dict(
        conf=confidence_threshold,
        classes=active_classes,
        imgsz=int(imgsz),
        device=device,
        verbose=False,
        **_precision_kwargs(device, use_half),
    )

    results = None
    with torch.inference_mode():
        if track:
            try:
                results = model.track(frame, persist=not reset_tracker, **kwargs)
            except Exception:
                # Tracker unavailable (e.g. missing optional dependency): plain detection.
                results = None
        if results is None:
            results = model(frame, **kwargs)

    result = results[0]
    inference_ms = round((time.perf_counter() - start_time) * 1000, 2)
    detections = _extract_detections(model, result)
    return result, detections, inference_ms


def run_batch_inference(
    model: YOLO,
    frames_by_cam: Dict[str, np.ndarray],
    confidence_threshold: float,
    enabled_ppe: Optional[Dict[str, bool]] = None,
    active_classes: Optional[List[int]] = None,
    trackers_by_cam: Optional[Dict[str, SimpleCameraTracker]] = None,
    device: str = "cpu",
    use_half: bool = False,
    imgsz: int = INFERENCE_IMAGE_SIZE,
) -> Tuple[Dict[str, Any], Dict[str, List[Dict[str, Any]]], float]:
    """
    Run a single batched YOLO forward pass across multiple cameras simultaneously,
    then update independent per-camera worker trackers so IDs stay isolated per feed.

    Returns:
        (results_by_cam, detections_by_cam, batch_inference_ms)
    """
    if not frames_by_cam:
        return {}, {}, 0.0

    start_time = time.perf_counter()
    if active_classes is None and enabled_ppe is not None:
        active_classes = get_active_yolo_class_ids(enabled_ppe)

    cam_ids = list(frames_by_cam.keys())
    frame_list = [frames_by_cam[cid] for cid in cam_ids]

    kwargs: Dict[str, Any] = dict(
        conf=confidence_threshold,
        classes=active_classes,
        imgsz=int(imgsz),
        device=device,
        verbose=False,
        **_precision_kwargs(device, use_half),
    )

    with torch.inference_mode():
        batch_results = model.predict(frame_list, **kwargs)

    batch_ms = round((time.perf_counter() - start_time) * 1000, 2)
    results_by_cam: Dict[str, Any] = {}
    detections_by_cam: Dict[str, List[Dict[str, Any]]] = {}

    for cid, res in zip(cam_ids, batch_results):
        dets = _extract_detections(model, res)
        if trackers_by_cam is not None:
            tracker = trackers_by_cam.setdefault(cid, SimpleCameraTracker())
            dets = tracker.update(dets)
        results_by_cam[cid] = res
        detections_by_cam[cid] = dets

    return results_by_cam, detections_by_cam, batch_ms


def _draw_cached_boxes(
    frame: np.ndarray,
    detections: List[Dict[str, Any]],
    violating_worker_ids: Optional[set] = None,
) -> np.ndarray:
    """
    Clean semantic OpenCV box overlay matching filtered detections:
    - Person (compliant) -> green
    - Person (confirmed violation) -> red
    - Worn PPE -> blue
    - Exposed body part -> amber
    """
    canvas = frame.copy()
    viol_ids = violating_worker_ids or set()
    person_idx = 0
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        cid = det["class_id"]
        tid = det.get("track_id")
        if cid == 0:
            person_idx += 1
            eff_id = tid if tid is not None else person_idx
            color = _PERSON_HAZ_BGR if eff_id in viol_ids else _PERSON_OK_BGR
        elif cid in _EXPOSED_CLASS_IDS:
            color = _EXPOSED_BGR
        else:
            color = _PPE_BGR

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        prefix = f"id:{tid} " if tid is not None else ""
        label = f"{prefix}{det['class_name']} {det['conf']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(th + 6, y1)
        cv2.rectangle(canvas, (x1, ty - th - 6), (x1 + tw + 6, ty), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 3, ty - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


def _resize_for_display(frame: np.ndarray, max_width: Optional[int]) -> np.ndarray:
    """Downscale wide frames before JPEG encoding to cut render/transfer overhead."""
    if not max_width or max_width <= 0:
        return frame
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / float(w)
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (int(max_width), new_h), interpolation=cv2.INTER_AREA)


def annotate_frame(
    result: Any,
    decision: Dict[str, Any],
    inference_ms: float,
    frame: Optional[np.ndarray] = None,
    detections: Optional[List[Dict[str, Any]]] = None,
    display_max_width: Optional[int] = None,
    camera_label: Optional[str] = None,
    fall_result: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """
    Render bounding boxes, optional BiLSTM fall overlays, and the Decision Layer
    telemetry banner onto the frame, returning a display-sized RGB numpy array.

    - Pass `result` (with `frame=None`) to use `result.plot()`.
    - Pass `result=None` with `frame` and `detections` for fast OpenCV overlays
      (stride-skipped frames or multi-camera per-camera tracked IDs).
    """
    if result is not None:
        annotated_frame = result.plot()
    elif frame is not None:
        viol_ids = {
            r["worker_id"]
            for r in decision.get("worker_reports", [])
            if r.get("violations")
        }
        annotated_frame = _draw_cached_boxes(frame, detections or [], violating_worker_ids=viol_ids)
    else:
        raise ValueError("Either `result` or `frame` must be provided to annotate_frame.")

    # Draw bold red FALL DETECTED boxes in source coordinates before display resize
    if fall_result and fall_result.get("enabled"):
        for pf in fall_result.get("person_falls", []):
            if not pf.get("is_fall"):
                continue
            x1, y1, x2, y2 = [int(v) for v in pf["bbox"]]
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), _PERSON_HAZ_BGR, 3)
            flabel = f"FALL DETECTED ({pf['fall_prob']:.0%} | Tilt {pf['spine_deg']:.0f} deg)"
            (ftw, fth), _ = cv2.getTextSize(flabel, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            fty = max(fth + 10, y1)
            cv2.rectangle(annotated_frame, (x1, fty - fth - 10), (x1 + ftw + 12, fty), _PERSON_HAZ_BGR, -1)
            cv2.putText(
                annotated_frame,
                flabel,
                (x1 + 6, fty - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

    # Resize before drawing HUD banners so typography stays crisp and compact
    annotated_frame = _resize_for_display(annotated_frame, display_max_width)
    fh, fw = annotated_frame.shape[:2]

    font_scale = 0.52 if fw <= 680 else 0.65
    banner_h = 34 if fw <= 680 else 38
    banner_text = (
        f"{decision['alert_level']} | Score: {decision['max_severity_score']:.2f} | {inference_ms:.1f}ms"
    )
    (tw, _), _ = cv2.getTextSize(banner_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
    cv2.rectangle(annotated_frame, (10, 10), (20 + tw + 10, 10 + banner_h), (15, 23, 42), -1)
    cv2.rectangle(annotated_frame, (10, 10), (20 + tw + 10, 10 + banner_h), (148, 163, 184), 1)
    cv2.putText(
        annotated_frame,
        banner_text,
        (18, 10 + banner_h - 11),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        decision["alert_color"],
        2,
        cv2.LINE_AA,
    )

    # Optional compact Fall Detection status strip below the primary banner
    if fall_result and fall_result.get("enabled"):
        f_status = fall_result.get("status", "BUFFERING")
        if f_status == "FALL DETECTED":
            f_txt = (
                f"FALL DETECTED ({fall_result['max_fall_prob']:.0%} | "
                f"Tilt {fall_result['max_spine_tilt_deg']:.0f} deg)"
            )
            f_bg = _PERSON_HAZ_BGR
            f_fg = (255, 255, 255)
        elif f_status == "NORMAL":
            f_txt = f"FALL MONITOR: NORMAL ({1.0 - fall_result['max_fall_prob']:.0%})"
            f_bg = (15, 23, 42)
            f_fg = _PERSON_OK_BGR
        else:
            f_txt = (
                f"FALL MONITOR: BUFFERING "
                f"({fall_result.get('buffer_frames', 0)}/{fall_result.get('seq_length', 24)})"
            )
            f_bg = (15, 23, 42)
            f_fg = (203, 213, 225)

        f_scale = 0.45 if fw <= 680 else 0.52
        f_top = 10 + banner_h + 6
        f_h = 26 if fw <= 680 else 30
        (fw_txt, _), _ = cv2.getTextSize(f_txt, cv2.FONT_HERSHEY_SIMPLEX, f_scale, 1)
        cv2.rectangle(annotated_frame, (10, f_top), (22 + fw_txt + 8, f_top + f_h), f_bg, -1)
        cv2.rectangle(annotated_frame, (10, f_top), (22 + fw_txt + 8, f_top + f_h), (148, 163, 184), 1)
        cv2.putText(
            annotated_frame,
            f_txt,
            (18, f_top + f_h - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            f_scale,
            f_fg,
            2 if f_status == "FALL DETECTED" else 1,
            cv2.LINE_AA,
        )

    if camera_label:
        (cw, _), _ = cv2.getTextSize(camera_label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        x2 = fw - 10
        x1 = max(20 + tw + 18, x2 - cw - 16)
        if x2 - x1 > 40:
            cv2.rectangle(annotated_frame, (x1, 10), (x2, 10 + banner_h), (15, 23, 42), -1)
            cv2.rectangle(annotated_frame, (x1, 10), (x2, 10 + banner_h), (59, 130, 246), 1)
            cv2.putText(
                annotated_frame,
                camera_label,
                (x1 + 8, 10 + banner_h - 11),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (226, 232, 240),
                1,
                cv2.LINE_AA,
            )

    return cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
