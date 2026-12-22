"""
Before / After Detection Logic & False-Positive Evaluation Script
Evaluates raw single-frame detection/decision logic vs. the improved pipeline
(confirmed SimpleCameraTracker + background/redundant-head box filtering +
3-frame TemporalSafetyFilter + IncidentDeduplicator) on real CCTV footage.

Usage:
    python scripts/evaluate_detection_logic.py --footage-dir "H:\\project\\footage" --max-frames 120 --json-output data/detection_logic_eval.json
"""

import argparse
from datetime import datetime
import glob
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List
import cv2
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config.defaults import DEFAULT_MODEL_PATH
from app.config.hardware import configure_runtime, detect_hardware
from app.decision_layer.safety_evaluator import (
    IncidentDeduplicator,
    TemporalSafetyFilter,
    evaluate_frame_safety,
)
from app.detection_layer.detector import (
    SimpleCameraTracker,
    filter_false_positive_detections,
    get_active_yolo_class_ids,
    run_batch_inference,
    warmup_model,
)


def evaluate_video(
    model: YOLO,
    video_path: str,
    max_frames: int,
    device: str,
    use_half: bool,
) -> Dict[str, Any]:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while len(frames) < max_frames and cap.isOpened():
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()

    active = get_active_yolo_class_ids({})
    # Before: raw multi-camera predict (min_hits=1), no box filter, no temporal filter, log every 12 frames
    tracker_raw = {"CAM": SimpleCameraTracker(min_hits=1, instant_confirm_conf=0.0)}
    # After: confirmed tracker (min_hits=2, init_conf=0.65), box filter, 3-frame temporal filter, 5s cooldown
    tracker_opt = {"CAM": SimpleCameraTracker(min_hits=2, instant_confirm_conf=0.65)}
    tfilt = TemporalSafetyFilter(confirm_frames=3)
    dedup = IncidentDeduplicator(cooldown_seconds=5.0)

    raw_boxes = 0
    opt_boxes = 0
    raw_alert_transitions = 0
    opt_alert_transitions = 0
    raw_logs = 0
    opt_logs = 0
    raw_prev_alert = None
    opt_prev_alert = None

    for idx, fr in enumerate(frames, start=1):
        sim_t = idx / max(fps, 1.0)

        # BEFORE
        _, raw_map, _ = run_batch_inference(
            model, {"CAM": fr}, 0.40, active_classes=active, trackers_by_cam=tracker_raw,
            device=device, use_half=use_half, imgsz=640,
        )
        d_raw = raw_map["CAM"]
        raw_boxes += len(d_raw)
        dec_raw = evaluate_frame_safety(d_raw)
        if raw_prev_alert is not None and dec_raw["alert_level"] != raw_prev_alert:
            raw_alert_transitions += 1
        raw_prev_alert = dec_raw["alert_level"]
        if idx % 12 == 1 and dec_raw["worker_reports"]:
            viols = [r for r in dec_raw["worker_reports"] if r["violations"]]
            raw_logs += len(viols[:3] if viols else dec_raw["worker_reports"][:1])

        # AFTER
        _, opt_map, _ = run_batch_inference(
            model, {"CAM": fr}, 0.40, active_classes=active, trackers_by_cam=tracker_opt,
            device=device, use_half=use_half, imgsz=640,
        )
        d_opt = filter_false_positive_detections(
            opt_map["CAM"],
            min_person_height_px=40,
            drop_unassociated=True,
            suppress_redundant_head=True,
        )
        opt_boxes += len(d_opt)
        dec_opt = tfilt.apply(evaluate_frame_safety(d_opt))
        if opt_prev_alert is not None and dec_opt["alert_level"] != opt_prev_alert:
            opt_alert_transitions += 1
        opt_prev_alert = dec_opt["alert_level"]
        if dec_opt["worker_reports"]:
            viols = [r for r in dec_opt["worker_reports"] if r["violations"]]
            for rep in (viols[:3] if viols else dec_opt["worker_reports"][:1]):
                st_txt = ", ".join(rep["violations"]) if rep["violations"] else "Compliant (Full PPE)"
                if dedup.should_log("CAM", rep["worker_id"], st_txt, now=sim_t):
                    opt_logs += 1

    h, w = frames[0].shape[:2] if frames else (0, 0)
    box_reduction_pct = (
        round((1.0 - opt_boxes / raw_boxes) * 100.0, 1) if raw_boxes > 0 else 0.0
    )
    return {
        "video": os.path.basename(video_path),
        "resolution": f"{w}x{h}",
        "frames": len(frames),
        "raw_boxes": raw_boxes,
        "filtered_boxes": opt_boxes,
        "box_noise_reduction_pct": box_reduction_pct,
        "raw_alert_flips": raw_alert_transitions,
        "filtered_alert_flips": opt_alert_transitions,
        "raw_audit_logs": raw_logs,
        "dedup_audit_logs": opt_logs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Before/After detection logic on CCTV clips.")
    parser.add_argument("--footage-dir", type=str, required=True, help="Directory containing .mp4 clips.")
    parser.add_argument("--max-frames", type=int, default=120, help="Frames per video.")
    parser.add_argument("--json-output", type=str, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    hw = detect_hardware("Auto", use_fp16=True)
    configure_runtime(hw)
    model = YOLO(DEFAULT_MODEL_PATH)
    warmup_model(model, device=hw.device, use_half=hw.supports_fp16, imgsz=640)

    vids = sorted(glob.glob(os.path.join(args.footage_dir, "*.mp4")))
    if not vids:
        raise FileNotFoundError(f"No .mp4 files found in {args.footage_dir}")

    rows: List[Dict[str, Any]] = []
    for v in vids:
        print(f"Evaluating: {os.path.basename(v)} ...", flush=True)
        rows.append(evaluate_video(model, v, args.max_frames, hw.device, hw.supports_fp16))

    print("\n| Video | Frames | Raw Boxes | Filtered Boxes | Noise Cut | Raw Alert Flips | Filtered Flips | Raw Logs | Dedup Logs |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['video'][:36]} | {r['frames']} | {r['raw_boxes']} | {r['filtered_boxes']} | "
            f"-{r['box_noise_reduction_pct']:.1f}% | {r['raw_alert_flips']} | {r['filtered_alert_flips']} | "
            f"{r['raw_audit_logs']} | {r['dedup_audit_logs']} |"
        )

    if args.json_output:
        out = {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "device": hw.runtime_label,
            "videos": rows,
        }
        p = Path(args.json_output)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nSaved JSON to: {p}")


if __name__ == "__main__":
    main()
