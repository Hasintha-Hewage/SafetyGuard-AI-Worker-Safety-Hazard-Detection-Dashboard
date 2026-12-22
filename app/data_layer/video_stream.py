"""
Video Stream Handler (Data / Input Layer)
Manages single and multi-camera video capture from uploaded files, local file paths,
local webcams, RTSP/HTTP CCTV streams (with a low-latency threaded frame grabber),
or fallback sample videos.
"""

from dataclasses import dataclass
import os
import tempfile
import threading
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np
from app.config.defaults import DEFAULT_SAMPLE_VIDEOS, PROJECT_ROOT


class ThreadedVideoCapture:
    """
    Low-latency background frame grabber for live camera streams (webcam / RTSP).
    Continuously reads into a single-frame slot so inference always receives the
    newest frame without building buffer lag or growing RAM usage.
    """

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self._cap = cap
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._stopped = False
        self._ret = False
        self._frame: Optional[np.ndarray] = None
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        while not self._stopped:
            if not self._cap.isOpened():
                with self._lock:
                    self._ret = False
                self._ready.set()
                break
            ret, frame = self._cap.read()
            with self._lock:
                self._ret = ret
                self._frame = frame if ret else None
            self._ready.set()
            if not ret:
                break

    def isOpened(self) -> bool:
        return not self._stopped and self._cap.isOpened()

    def read(self, timeout: float = 2.0) -> Tuple[bool, Optional[np.ndarray]]:
        """Return the latest frame (blocking briefly only until the first frame arrives)."""
        if not self._ready.wait(timeout=timeout):
            return False, None
        with self._lock:
            if not self._ret or self._frame is None:
                return False, None
            return True, self._frame.copy()

    def release(self) -> None:
        self._stopped = True
        self._ready.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._cap.release()
        with self._lock:
            self._frame = None


VideoCaptureLike = Union[cv2.VideoCapture, ThreadedVideoCapture]


def _write_uploaded_temp(uploaded_file: object) -> str:
    """Persist an uploaded Streamlit file to a closed temporary file (Windows-safe)."""
    name = getattr(uploaded_file, "name", "") or ""
    suffix = os.path.splitext(name)[1] or ".mp4"
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        data = (
            uploaded_file.getvalue()
            if hasattr(uploaded_file, "getvalue")
            else uploaded_file.read()
        )
        tfile.write(data)
    finally:
        tfile.close()
    return tfile.name


def open_video_source(
    use_webcam: bool = False,
    uploaded_file: Optional[object] = None,
    fallback_path: Optional[str] = None,
    threaded_webcam: bool = True,
    webcam_index: int = 0,
    rtsp_url: Optional[str] = None,
) -> Tuple[VideoCaptureLike, Optional[str]]:
    """
    Open a single video source and return (capture, temp_path).

    temp_path is a temporary file created for an uploaded video (else None).
    The caller must pass both to `release_video_source` when finished so the
    capture is released and the temp file is deleted.
    """
    if rtsp_url and str(rtsp_url).strip():
        url = str(rtsp_url).strip()
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if threaded_webcam and cap.isOpened():
            return ThreadedVideoCapture(cap), None
        return cap, None

    if use_webcam:
        idx = int(webcam_index)
        # DirectShow opens much faster / more reliably than MSMF on Windows.
        if os.name == "nt":
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(idx)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep latency low for live feeds
        if threaded_webcam and cap.isOpened():
            return ThreadedVideoCapture(cap), None
        return cap, None

    if uploaded_file is not None:
        tmp = _write_uploaded_temp(uploaded_file)
        return cv2.VideoCapture(tmp), tmp

    if fallback_path and os.path.exists(fallback_path):
        return cv2.VideoCapture(fallback_path), None

    for candidate in DEFAULT_SAMPLE_VIDEOS:
        if os.path.exists(candidate):
            return cv2.VideoCapture(candidate), None

    # Final fallback matching original Dashboard1.py (resolved from the project root)
    return cv2.VideoCapture(str(PROJECT_ROOT / "Samples" / "Construction.mp4")), None


def release_video_source(
    cap: Optional[VideoCaptureLike], temp_path: Optional[str] = None
) -> None:
    """Release the capture (stopping any background reader thread) and delete any temp upload."""
    if cap is not None:
        cap.release()
    if temp_path:
        try:
            os.remove(temp_path)
        except OSError:
            pass


def get_video_capture(
    use_webcam: bool = False,
    uploaded_file: Optional[object] = None,
    fallback_path: Optional[str] = None,
) -> VideoCaptureLike:
    """
    Backward-compatible wrapper returning only the capture.
    Note: temp files for uploads are not cleaned up; prefer `open_video_source`.
    """
    cap, _ = open_video_source(use_webcam, uploaded_file, fallback_path)
    return cap


@dataclass
class ManagedCamera:
    """Runtime handle for one camera feed inside CameraStreamManager."""

    cam_id: str
    zone: str
    source_type: str
    cap: Optional[VideoCaptureLike]
    temp_path: Optional[str]
    is_live: bool
    status: str = "OFFLINE"       # "ONLINE", "ENDED", "OFFLINE"
    error: Optional[str] = None


class CameraStreamManager:
    """
    Coordinates opening, synchronized reading, optional video looping, and
    guaranteed teardown across multiple CCTV camera feeds simultaneously.
    """

    def __init__(self, loop_videos: bool = True) -> None:
        self.loop_videos = bool(loop_videos)
        self.cameras: Dict[str, ManagedCamera] = {}

    def open_cameras(
        self,
        camera_configs: List[Dict[str, Any]],
        uploaded_files: Optional[Dict[str, object]] = None,
    ) -> Dict[str, ManagedCamera]:
        """Open every enabled camera config; failed feeds stay marked OFFLINE without blocking others."""
        uploads = uploaded_files or {}
        for cfg in camera_configs:
            if not cfg.get("enabled", True):
                continue

            cam_id = str(cfg.get("id", "CAM-01"))
            zone = str(cfg.get("zone") or cam_id).strip()
            source_type = str(cfg.get("source_type", "Upload Video"))
            source_val = str(cfg.get("source_value", "")).strip()
            webcam_idx = int(cfg.get("webcam_index", 0))

            cap: Optional[VideoCaptureLike] = None
            temp_path: Optional[str] = None
            is_live = False
            error: Optional[str] = None

            try:
                if source_type == "Local Webcam":
                    is_live = True
                    cap, temp_path = open_video_source(
                        use_webcam=True, webcam_index=webcam_idx
                    )
                    if not cap.isOpened():
                        error = f"Webcam {webcam_idx} unavailable"
                elif source_type == "RTSP / Network URL":
                    is_live = True
                    if not source_val:
                        error = "No RTSP / HTTP stream URL configured"
                    else:
                        cap, temp_path = open_video_source(rtsp_url=source_val)
                        if not cap.isOpened():
                            error = f"Could not connect to {source_val}"
                elif source_type == "Local File Path":
                    if not source_val:
                        error = "No local video path configured"
                    elif not os.path.exists(source_val):
                        error = f"File not found: {source_val}"
                    else:
                        cap = cv2.VideoCapture(source_val)
                        if not cap.isOpened():
                            error = f"Could not decode {source_val}"
                else:  # "Upload Video"
                    up = uploads.get(cam_id)
                    if up is None:
                        error = "No video uploaded for this camera"
                    else:
                        cap, temp_path = open_video_source(uploaded_file=up)
                        if not cap.isOpened():
                            error = "Could not decode uploaded video"
            except Exception as exc:
                error = str(exc)

            if error is not None or cap is None or not cap.isOpened():
                release_video_source(cap, temp_path)
                self.cameras[cam_id] = ManagedCamera(
                    cam_id=cam_id,
                    zone=zone,
                    source_type=source_type,
                    cap=None,
                    temp_path=None,
                    is_live=is_live,
                    status="OFFLINE",
                    error=error or "Camera failed to open",
                )
            else:
                self.cameras[cam_id] = ManagedCamera(
                    cam_id=cam_id,
                    zone=zone,
                    source_type=source_type,
                    cap=cap,
                    temp_path=temp_path,
                    is_live=is_live,
                    status="ONLINE",
                )

        return self.cameras

    def online_ids(self) -> List[str]:
        return [cid for cid, cam in self.cameras.items() if cam.status == "ONLINE"]

    def read_all(self) -> Dict[str, np.ndarray]:
        """Read one frame from every ONLINE camera; loops recorded videos if enabled."""
        frames: Dict[str, np.ndarray] = {}
        for cid, cam in self.cameras.items():
            if cam.status != "ONLINE" or cam.cap is None:
                continue

            ok, frame = cam.cap.read()
            if (not ok or frame is None) and (not cam.is_live) and self.loop_videos:
                # Rewind recorded video clips so multi-camera monitoring continues smoothly
                if isinstance(cam.cap, cv2.VideoCapture):
                    cam.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cam.cap.read()

            if ok and frame is not None:
                frames[cid] = frame
            else:
                cam.status = "ENDED" if not cam.is_live else "OFFLINE"
                cam.error = "End of stream" if not cam.is_live else "Signal lost"

        return frames

    def release_all(self) -> None:
        """Stop all camera threads, release OpenCV handles, and clean up temp files."""
        for cam in self.cameras.values():
            release_video_source(cam.cap, cam.temp_path)
            cam.cap = None
            cam.temp_path = None
            if cam.status == "ONLINE":
                cam.status = "ENDED"
