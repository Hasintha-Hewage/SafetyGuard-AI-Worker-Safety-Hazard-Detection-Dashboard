"""
Hardware & Resource Detection (Configuration Layer)
Detects available GPU (CUDA / MPS), CPU cores, and system RAM so the system
automatically picks the fastest safe runtime configuration on any machine.
"""

from dataclasses import dataclass
import gc
import os
from typing import Optional
import cv2
import psutil
import torch


@dataclass(frozen=True)
class HardwareProfile:
    """Snapshot of the active compute device and host memory resources."""

    device: str                     # "cuda:0", "mps", or "cpu"
    backend: str                    # "CUDA", "MPS", or "CPU"
    device_name: str                # Human-readable device name
    short_badge: str                # Compact header badge, e.g. "GPU:0 • FP16" or "CPU • 8T"
    runtime_label: str              # Detailed footer/KPI label
    is_gpu: bool
    supports_fp16: bool
    cpu_cores: int
    cpu_threads: int                # Tuned PyTorch CPU thread count
    ram_total_gb: float
    ram_available_gb: float
    vram_gb: Optional[float]
    low_memory_mode: bool
    recommended_imgsz: int
    recommended_stride: int
    recommended_display_width: int


def _mps_available() -> bool:
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def _tuned_cpu_threads(logical_cores: int, physical_cores: Optional[int]) -> int:
    """
    Pick an optimal CPU thread count for PyTorch without oversubscribing
    hyperthreads or starving OpenCV / Streamlit UI threads.
    """
    base = physical_cores if physical_cores and physical_cores > 0 else max(1, logical_cores // 2)
    return max(1, min(base, 8))


def detect_hardware(
    preference: str = "Auto",
    use_fp16: bool = True,
) -> HardwareProfile:
    """
    Inspect host GPU, CPU, and RAM and resolve the active compute profile.

    Args:
        preference: "Auto", "GPU (CUDA)", or "CPU".
        use_fp16: Whether FP16 half precision is requested (applied on CUDA only).
    """
    vm = psutil.virtual_memory()
    ram_total_gb = round(vm.total / (1024 ** 3), 1)
    ram_available_gb = round(vm.available / (1024 ** 3), 1)
    low_memory_mode = ram_available_gb < 4.0

    logical_cores = os.cpu_count() or 4
    physical_cores = psutil.cpu_count(logical=False)
    cpu_threads = _tuned_cpu_threads(logical_cores, physical_cores)

    cuda_ok = torch.cuda.is_available()
    mps_ok = _mps_available()

    want_cpu = preference == "CPU"
    want_cuda = preference in ("Auto", "GPU (CUDA)")

    if not want_cpu and want_cuda and cuda_ok:
        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / (1024 ** 3), 1)
        gpu_name = props.name
        fp16_active = bool(use_fp16)
        precision = "FP16" if fp16_active else "FP32"
        # Shorten long GPU names for compact badges
        compact_gpu = gpu_name.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "")
        return HardwareProfile(
            device="cuda:0",
            backend="CUDA",
            device_name=gpu_name,
            short_badge=f"GPU:0 • {precision}",
            runtime_label=f"CUDA {compact_gpu} ({precision})",
            is_gpu=True,
            supports_fp16=True,
            cpu_cores=logical_cores,
            cpu_threads=cpu_threads,
            ram_total_gb=ram_total_gb,
            ram_available_gb=ram_available_gb,
            vram_gb=vram_gb,
            low_memory_mode=low_memory_mode,
            recommended_imgsz=640,
            recommended_stride=1,
            recommended_display_width=960,
        )

    if not want_cpu and preference == "Auto" and mps_ok:
        return HardwareProfile(
            device="mps",
            backend="MPS",
            device_name="Apple Silicon GPU (MPS)",
            short_badge="MPS • FP32",
            runtime_label="Apple MPS (FP32)",
            is_gpu=True,
            supports_fp16=False,
            cpu_cores=logical_cores,
            cpu_threads=cpu_threads,
            ram_total_gb=ram_total_gb,
            ram_available_gb=ram_available_gb,
            vram_gb=None,
            low_memory_mode=low_memory_mode,
            recommended_imgsz=640,
            recommended_stride=1,
            recommended_display_width=960,
        )

    # CPU fallback (general-use laptops/desktops without CUDA/MPS)
    # Keep 640px by default to preserve small-PPE recall; drop to 512px only in low-RAM mode.
    rec_imgsz = 512 if low_memory_mode else 640
    rec_stride = 2
    rec_display = 720 if low_memory_mode else 960
    return HardwareProfile(
        device="cpu",
        backend="CPU",
        device_name=f"CPU ({logical_cores} cores, {ram_available_gb:.1f} GB RAM free)",
        short_badge=f"CPU • {cpu_threads}T",
        runtime_label=f"PyTorch CPU ({cpu_threads}T, {ram_available_gb:.1f}GB free)",
        is_gpu=False,
        supports_fp16=False,
        cpu_cores=logical_cores,
        cpu_threads=cpu_threads,
        ram_total_gb=ram_total_gb,
        ram_available_gb=ram_available_gb,
        vram_gb=None,
        low_memory_mode=low_memory_mode,
        recommended_imgsz=rec_imgsz,
        recommended_stride=rec_stride,
        recommended_display_width=rec_display,
    )


def configure_runtime(profile: HardwareProfile) -> None:
    """Apply thread tuning for CPU execution without oversubscribing system resources."""
    try:
        torch.set_num_threads(profile.cpu_threads)
    except Exception:
        pass
    try:
        cv2.setNumThreads(min(4, profile.cpu_threads))
    except Exception:
        pass


def release_runtime_memory(is_gpu: bool = False) -> None:
    """Encourage timely memory cleanup after stopping a stream."""
    gc.collect()
    if is_gpu and torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_process_ram_mb() -> float:
    """Return current process resident memory (RSS) in megabytes."""
    return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
