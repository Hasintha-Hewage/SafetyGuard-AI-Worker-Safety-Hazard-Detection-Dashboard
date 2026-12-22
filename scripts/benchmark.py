"""
Before / After Performance Benchmark for SafetyGuard AI (Task 3)
Measures inference latency, end-to-end render-loop FPS (including decision layer,
frame annotation, display resize, and JPEG encoding), cold-start Frame 1 latency,
and process RAM usage across CPU and GPU (CUDA FP32 / FP16) profiles.

Usage:
    python scripts/benchmark.py
    python scripts/benchmark.py --video Samples/Construction.mp4 --frames 90
    python scripts/benchmark.py --output data/benchmark_report.md
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config.defaults import DEFAULT_MODEL_PATH
from app.config.hardware import (
    configure_runtime,
    detect_hardware,
    get_process_ram_mb,
    release_runtime_memory,
)
from app.decision_layer.safety_evaluator import (
    aggregate_multi_camera_decisions,
    evaluate_frame_safety,
)
from app.detection_layer.detector import (
    SimpleCameraTracker,
    annotate_frame,
    get_active_yolo_class_ids,
    run_batch_inference,
    run_inference,
    warmup_model,
)


def _load_frames(video_path: Optional[str], num_frames: int) -> tuple[List[np.ndarray], str]:
    """Load `num_frames` frames from a video file, or synthesize deterministic 1280x720 frames."""
    if video_path:
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"Video file not found: {path}")
        cap = cv2.VideoCapture(str(path))
        frames: List[np.ndarray] = []
        try:
            while len(frames) < num_frames and cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
        finally:
            cap.release()
        if not frames:
            raise RuntimeError(f"Could not read frames from: {path}")
        h, w = frames[0].shape[:2]
        return frames, f"{path.name} ({w}x{h}, {len(frames)} frames)"

    rng = np.random.default_rng(42)
    frames = []
    for i in range(num_frames):
        img = rng.integers(30, 220, (720, 1280, 3), dtype=np.uint8)
        # Add simple moving shapes so JPEG compression & tracking behave consistently
        x = (i * 15) % 1000 + 80
        cv2.rectangle(img, (x, 180), (x + 140, 620), (180, 140, 100), -1)
        frames.append(img)
    return frames, f"Synthetic HD CCTV (1280x720, {num_frames} frames)"


def _benchmark_scenario(
    label: str,
    model_path: str,
    frames: List[np.ndarray],
    device: str,
    use_half: bool,
    imgsz: int,
    stride: int,
    display_max_width: int,
    do_warmup: bool,
    tune_threads: bool,
) -> Dict[str, Any]:
    """Run one end-to-end benchmark configuration and return timing & memory stats."""
    hw = detect_hardware(
        preference="CPU" if device == "cpu" else "GPU (CUDA)",
        use_fp16=use_half,
    )
    if tune_threads:
        configure_runtime(hw)
    else:
        try:
            torch.set_num_threads(hw.cpu_cores)
        except Exception:
            pass

    model = YOLO(model_path)
    active_classes = get_active_yolo_class_ids({})
    if do_warmup:
        warmup_model(model, device=device, use_half=use_half, imgsz=imgsz)

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()

    infer_times: List[float] = []
    loop_times: List[float] = []
    last_detections: List[Dict[str, Any]] = []
    last_decision: Optional[Dict[str, Any]] = None
    last_ims = 0.0

    for idx, frame in enumerate(frames, start=1):
        t0 = time.perf_counter()
        should_infer = (idx == 1) or ((idx - 1) % stride == 0)

        if should_infer or last_decision is None:
            res, dets, ims = run_inference(
                model=model,
                frame=frame,
                confidence_threshold=0.40,
                active_classes=active_classes,
                track=True,
                reset_tracker=(idx == 1),
                device=device,
                use_half=use_half,
                imgsz=imgsz,
            )
            dec = evaluate_frame_safety(dets)
            last_detections = dets
            last_decision = dec
            last_ims = ims
            infer_times.append(ims)
            rgb = annotate_frame(res, dec, ims, display_max_width=display_max_width)
        else:
            rgb = annotate_frame(
                None,
                last_decision,
                last_ims,
                frame=frame,
                detections=last_detections,
                display_max_width=display_max_width,
            )

        # Simulate Streamlit's output_format="JPEG" encoding step
        cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        loop_times.append((time.perf_counter() - t0) * 1000.0)

    ram_mb = get_process_ram_mb()
    del model
    release_runtime_memory(is_gpu=device.startswith("cuda"))

    steady_inf = np.array(infer_times[1:] if len(infer_times) > 1 else infer_times)
    steady_loop = np.array(loop_times[1:] if len(loop_times) > 1 else loop_times)
    mean_loop = float(steady_loop.mean())
    fps = 1000.0 / max(mean_loop, 1e-6)

    return {
        "label": label,
        "device": device,
        "precision": "FP16" if (use_half and device.startswith("cuda")) else "FP32",
        "imgsz": imgsz,
        "stride": stride,
        "display_w": "Orig" if display_max_width == 0 else f"{display_max_width}px",
        "cold_frame1_ms": round(loop_times[0], 1),
        "infer_mean_ms": round(float(steady_inf.mean()), 1),
        "infer_p95_ms": round(float(np.percentile(steady_inf, 95)), 1),
        "loop_mean_ms": round(mean_loop, 1),
        "fps": round(fps, 2),
        "ram_mb": round(ram_mb, 1),
    }


def _benchmark_multi_camera(
    label: str,
    model_path: str,
    frames: List[np.ndarray],
    num_cameras: int,
    device: str,
    use_half: bool,
    imgsz: int,
    stride: int,
    tile_display_w: int = 640,
) -> Dict[str, Any]:
    """Benchmark batched multi-camera inference + per-camera tracking + tile rendering."""
    hw = detect_hardware(
        preference="CPU" if device == "cpu" else "GPU (CUDA)",
        use_fp16=use_half,
    )
    configure_runtime(hw)
    model = YOLO(model_path)
    active_classes = get_active_yolo_class_ids({})
    warmup_model(model, device=device, use_half=use_half, imgsz=imgsz)

    cam_ids = [f"CAM-0{i + 1}" for i in range(num_cameras)]
    trackers = {cid: SimpleCameraTracker() for cid in cam_ids}
    last_dets: Dict[str, List[Dict[str, Any]]] = {}
    last_decs: Dict[str, Dict[str, Any]] = {}
    last_bms = 0.0

    batch_inf_times: List[float] = []
    wall_loop_times: List[float] = []

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()

    for idx, base_frame in enumerate(frames, start=1):
        t0 = time.perf_counter()
        # Simulate N distinct camera frames
        frames_by_cam = {
            cid: frames[(idx - 1 + c_i * 3) % len(frames)]
            for c_i, cid in enumerate(cam_ids)
        }
        should_infer = (idx == 1) or ((idx - 1) % stride == 0)

        if should_infer or not last_decs:
            _, dets_by_cam, bms = run_batch_inference(
                model=model,
                frames_by_cam=frames_by_cam,
                confidence_threshold=0.40,
                active_classes=active_classes,
                trackers_by_cam=trackers,
                device=device,
                use_half=use_half,
                imgsz=imgsz,
            )
            last_bms = bms
            batch_inf_times.append(bms)
            for cid, dets in dets_by_cam.items():
                last_dets[cid] = dets
                last_decs[cid] = evaluate_frame_safety(dets)

        aggregate_multi_camera_decisions(last_decs)
        per_cam_ms = last_bms / max(num_cameras, 1)
        for cid, frame in frames_by_cam.items():
            rgb = annotate_frame(
                None,
                last_decs[cid],
                per_cam_ms,
                frame=frame,
                detections=last_dets.get(cid, []),
                display_max_width=tile_display_w,
                camera_label=cid,
            )
            cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_loop_times.append((time.perf_counter() - t0) * 1000.0)

    ram_mb = get_process_ram_mb()
    del model
    release_runtime_memory(is_gpu=device.startswith("cuda"))

    steady_inf = np.array(batch_inf_times[1:] if len(batch_inf_times) > 1 else batch_inf_times)
    steady_loop = np.array(wall_loop_times[1:] if len(wall_loop_times) > 1 else wall_loop_times)
    wall_ms = float(steady_loop.mean())
    per_cam_fps = 1000.0 / max(wall_ms, 1e-6)
    return {
        "label": label,
        "cameras": num_cameras,
        "device": device,
        "precision": "FP16" if (use_half and device.startswith("cuda")) else "FP32",
        "imgsz": imgsz,
        "stride": stride,
        "batch_infer_ms": round(float(steady_inf.mean()), 1),
        "wall_loop_ms": round(wall_ms, 1),
        "per_cam_fps": round(per_cam_fps, 2),
        "aggregate_fps": round(per_cam_fps * num_cameras, 2),
        "ram_mb": round(ram_mb, 1),
    }


def format_markdown_report(
    results: List[Dict[str, Any]],
    source_desc: str,
    multi_cam_results: Optional[List[Dict[str, Any]]] = None,
) -> str:
    hw_auto = detect_hardware("Auto", use_fp16=True)
    baseline_fps = results[0]["fps"] if results else 1.0
    lines = [
        "# SafetyGuard AI — Processing Speed Benchmark (Before vs. After)",
        "",
        f"- **Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"- **Input:** {source_desc}",
        f"- **Host Hardware:** {hw_auto.device_name} | {hw_auto.cpu_cores} logical cores | "
        f"{hw_auto.ram_available_gb:.1f} GB free / {hw_auto.ram_total_gb:.1f} GB RAM"
        + (f" | {hw_auto.vram_gb:.1f} GB VRAM" if hw_auto.vram_gb else ""),
        f"- **PyTorch:** `{torch.__version__}` (CUDA available: `{torch.cuda.is_available()}`)",
        "",
        "| Profile | Config | Frame 1 (ms) | Infer Mean (ms) | Infer P95 (ms) | Loop Mean (ms) | Effective FPS | Speedup | RAM (MB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        speedup = r["fps"] / max(baseline_fps, 1e-6)
        cfg = f"{r['precision']}, {r['imgsz']}px, stride {r['stride']}×, disp {r['display_w']}"
        lines.append(
            f"| {r['label']} | {cfg} | {r['cold_frame1_ms']:.1f} | {r['infer_mean_ms']:.1f} | "
            f"{r['infer_p95_ms']:.1f} | {r['loop_mean_ms']:.1f} | **{r['fps']:.2f}** | "
            f"**{speedup:.2f}×** | {r['ram_mb']:.1f} |"
        )
    if multi_cam_results:
        lines.extend(
            [
                "",
                "## Multi-Camera Batched Scaling Benchmark (1 vs. 2 vs. 4 Feeds)",
                "",
                "| Profile | Cameras | Config | Batch Infer (ms) | Wall Loop (ms) | Per-Camera FPS | Aggregate FPS | RAM (MB) |",
                "|---|---:|---|---:|---:|---:|---:|---:|",
            ]
        )
        for m in multi_cam_results:
            cfg = f"{m['precision']}, {m['imgsz']}px, stride {m['stride']}×, tile 640px"
            lines.append(
                f"| {m['label']} | {m['cameras']} | {cfg} | {m['batch_infer_ms']:.1f} | "
                f"{m['wall_loop_ms']:.1f} | **{m['per_cam_fps']:.2f}** | "
                f"**{m['aggregate_fps']:.2f}** | {m['ram_mb']:.1f} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark SafetyGuard AI inference and render loop.")
    parser.add_argument("--video", type=str, default=None, help="Optional path to a test video.")
    parser.add_argument("--frames", type=int, default=40, help="Number of frames per scenario.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_PATH, help="Path to YOLO weights.")
    parser.add_argument("--output", type=str, default=None, help="Optional Markdown report output path.")
    parser.add_argument("--json-output", type=str, default=None, help="Optional JSON metrics output path.")
    parser.add_argument("--multi-camera", action="store_true", help="Also benchmark 1, 2, and 4 simultaneous cameras.")
    args = parser.parse_args()

    frames, source_desc = _load_frames(args.video, args.frames)
    scenarios = [
        # 1. Exact pre-optimization baseline on CPU
        ("Before (Baseline CPU)", "cpu", False, 640, 1, 0, False, False),
        # 2. General-use CPU default (tuned threads, warmup, 512px, stride 2, 960px display)
        ("After (CPU Balanced)", "cpu", False, 512, 2, 960, True, True),
        # 3. Low-RAM CPU preset (416px, stride 2, 720px display)
        ("After (CPU Low-RAM)", "cpu", False, 416, 2, 720, True, True),
    ]

    if torch.cuda.is_available():
        scenarios.extend(
            [
                ("After (GPU CUDA FP32)", "cuda:0", False, 640, 1, 960, True, True),
                ("After (GPU CUDA FP16)", "cuda:0", True, 640, 1, 960, True, True),
            ]
        )

    results: List[Dict[str, Any]] = []
    for name, dev, half, imgsz, stride, disp_w, do_warm, tune in scenarios:
        print(f"Running: {name} ...", flush=True)
        res = _benchmark_scenario(
            label=name,
            model_path=args.model,
            frames=frames,
            device=dev,
            use_half=half,
            imgsz=imgsz,
            stride=stride,
            display_max_width=disp_w,
            do_warmup=do_warm,
            tune_threads=tune,
        )
        results.append(res)

    multi_results: List[Dict[str, Any]] = []
    if args.multi_camera:
        mc_scenarios = [
            ("CPU Balanced (2 Cams)", 2, "cpu", False, 512, 2),
            ("CPU Balanced (4 Cams)", 4, "cpu", False, 416, 2),
        ]
        if torch.cuda.is_available():
            mc_scenarios.extend(
                [
                    ("GPU CUDA FP16 (1 Cam)", 1, "cuda:0", True, 640, 1),
                    ("GPU CUDA FP16 (2 Cams)", 2, "cuda:0", True, 640, 1),
                    ("GPU CUDA FP16 (4 Cams)", 4, "cuda:0", True, 640, 1),
                ]
            )
        for name, n_cams, dev, half, imgsz, stride in mc_scenarios:
            print(f"Running multi-cam: {name} ...", flush=True)
            multi_results.append(
                _benchmark_multi_camera(
                    label=name,
                    model_path=args.model,
                    frames=frames,
                    num_cameras=n_cams,
                    device=dev,
                    use_half=half,
                    imgsz=imgsz,
                    stride=stride,
                )
            )

    report = format_markdown_report(results, source_desc, multi_cam_results=multi_results or None)
    print("\n" + report)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
        print(f"Saved benchmark report to: {out_path}")

    if args.json_output:
        hw_auto = detect_hardware("Auto", use_fp16=True)
        payload = {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "source": source_desc,
            "host_device": hw_auto.device_name,
            "cpu_cores": hw_auto.cpu_cores,
            "ram_total_gb": hw_auto.ram_total_gb,
            "ram_available_gb": hw_auto.ram_available_gb,
            "vram_gb": hw_auto.vram_gb,
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "results": results,
            "multi_camera_results": multi_results,
        }
        jpath = Path(args.json_output)
        jpath.parent.mkdir(parents=True, exist_ok=True)
        jpath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved benchmark JSON to: {jpath}")


if __name__ == "__main__":
    main()
