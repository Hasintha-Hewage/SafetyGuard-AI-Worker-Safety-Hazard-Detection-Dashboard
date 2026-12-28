"""
State Manager (Configuration & State Layer)
Centralizes all Streamlit session state operations, live incident log history,
and synchronized widget helpers (Slider <-> Number Input) for weights and thresholds.
"""

from typing import Any, Dict, List
import streamlit as st
from app.data_layer.audit_store import (
    AUDIT_BACKENDS,
    DEFAULT_AUDIT_BACKEND,
    DEFAULT_AUDIT_DIR,
    get_audit_store,
    resolve_audit_dir,
)
from app.config.defaults import (
    CAMERA_SOURCE_TYPES,
    DEFAULT_ALERT_COOLDOWN_SECONDS,
    DEFAULT_CAMERAS,
    DEFAULT_CONFIDENCE,
    DEFAULT_DEVICE_PREFERENCE,
    DEFAULT_DISPLAY_MAX_WIDTH,
    DEFAULT_FALL_CONFIRM_WINDOWS,
    DEFAULT_FALL_ENABLED,
    DEFAULT_FALL_MODEL_PATH,
    DEFAULT_FALL_THRESHOLD,
    DEFAULT_FALL_WEIGHT,
    DEFAULT_FILTER_UNASSOCIATED_BOXES,
    DEFAULT_INFERENCE_STRIDE,
    DEFAULT_MIN_PERSON_HEIGHT_PX,
    DEFAULT_MODEL_PATH,
    DEFAULT_POSE_MODEL_PATH,
    DEFAULT_THEME_NAME,
    DEFAULT_THRESHOLDS,
    DEFAULT_USE_FP16,
    DEFAULT_VIOLATION_CONFIRM_FRAMES,
    DEVICE_PREFERENCES,
    DISPLAY_WIDTH_OPTIONS,
    INFERENCE_IMAGE_SIZE,
    INFERENCE_IMAGE_SIZES,
    MAX_CAMERAS,
    PPE_REGISTRY,
    THEME_PRESETS,
)
from app.config.hardware import HardwareProfile, detect_hardware

MAX_AUDIT_LOGS = 5000  # cap on the in-session audit history


DEFAULT_INCIDENT_LOGS: List[Dict[str, Any]] = [
    {
        "timestamp": "14:32:08.412",
        "worker_id": "#107",
        "zone": "South Scaffolding Bay 2",
        "status": "Missing Hardhat",
        "is_violation": True,
        "confidence": 0.88,
        "action": "Audio Hooter Triggered",
    },
    {
        "timestamp": "14:31:54.120",
        "worker_id": "#104",
        "zone": "Rebar Assembly Zone",
        "status": "Compliant (Full PPE)",
        "is_violation": False,
        "confidence": 0.94,
        "action": "Logged",
    },
    {
        "timestamp": "14:31:22.091",
        "worker_id": "#112",
        "zone": "Perimeter Crane Base",
        "status": "Compliant (Full PPE)",
        "is_violation": False,
        "confidence": 0.91,
        "action": "Logged",
    },
]


class StateManager:
    """Manages application state in st.session_state."""

    @staticmethod
    def initialize() -> None:
        """Initialize all default session state variables if not already present."""
        if "app_initialized" in st.session_state:
            if (
                st.session_state.get("theme_preset") not in THEME_PRESETS
                or not st.session_state.get("dark_default_migrated")
            ):
                st.session_state["theme_preset"] = DEFAULT_THEME_NAME
                st.session_state["theme_colors"] = dict(THEME_PRESETS[DEFAULT_THEME_NAME])
                st.session_state["dark_default_migrated"] = True
            if "incident_logs" not in st.session_state:
                st.session_state["incident_logs"] = list(DEFAULT_INCIDENT_LOGS)
            st.session_state.setdefault("audit_save_enabled", True)
            st.session_state.setdefault("audit_backend", DEFAULT_AUDIT_BACKEND)
            st.session_state.setdefault("audit_dir", DEFAULT_AUDIT_DIR)
            if "device_preference" not in st.session_state:
                hw = detect_hardware(DEFAULT_DEVICE_PREFERENCE, DEFAULT_USE_FP16)
                st.session_state["device_preference"] = DEFAULT_DEVICE_PREFERENCE
                st.session_state["use_fp16"] = DEFAULT_USE_FP16
                st.session_state["inference_imgsz"] = hw.recommended_imgsz
                st.session_state["inference_stride"] = hw.recommended_stride
                st.session_state["display_max_width"] = hw.recommended_display_width
            st.session_state.setdefault("view_mode", "Single Camera")
            st.session_state.setdefault("cameras", [dict(c) for c in DEFAULT_CAMERAS])
            st.session_state.setdefault("multi_loop_videos", True)
            st.session_state.setdefault("violation_confirm_frames", DEFAULT_VIOLATION_CONFIRM_FRAMES)
            st.session_state.setdefault("min_person_height_px", DEFAULT_MIN_PERSON_HEIGHT_PX)
            st.session_state.setdefault("filter_unassociated_boxes", DEFAULT_FILTER_UNASSOCIATED_BOXES)
            st.session_state.setdefault("alert_cooldown_seconds", DEFAULT_ALERT_COOLDOWN_SECONDS)
            st.session_state.setdefault("fall_detection_enabled", DEFAULT_FALL_ENABLED)
            st.session_state.setdefault("fall_model_path", DEFAULT_FALL_MODEL_PATH)
            st.session_state.setdefault("pose_model_path", DEFAULT_POSE_MODEL_PATH)
            st.session_state.setdefault("fall_threshold", DEFAULT_FALL_THRESHOLD)
            st.session_state.setdefault("fall_weight", DEFAULT_FALL_WEIGHT)
            st.session_state.setdefault("fall_confirm_windows", DEFAULT_FALL_CONFIRM_WINDOWS)
            return

        hw = detect_hardware(DEFAULT_DEVICE_PREFERENCE, DEFAULT_USE_FP16)
        st.session_state["current_page"] = "Home"
        st.session_state["model_path"] = DEFAULT_MODEL_PATH
        st.session_state["confidence_threshold"] = DEFAULT_CONFIDENCE
        st.session_state["view_mode"] = "Single Camera"
        st.session_state["cameras"] = [dict(c) for c in DEFAULT_CAMERAS]
        st.session_state["multi_loop_videos"] = True
        st.session_state["violation_confirm_frames"] = DEFAULT_VIOLATION_CONFIRM_FRAMES
        st.session_state["min_person_height_px"] = DEFAULT_MIN_PERSON_HEIGHT_PX
        st.session_state["filter_unassociated_boxes"] = DEFAULT_FILTER_UNASSOCIATED_BOXES
        st.session_state["alert_cooldown_seconds"] = DEFAULT_ALERT_COOLDOWN_SECONDS
        st.session_state["fall_detection_enabled"] = DEFAULT_FALL_ENABLED
        st.session_state["fall_model_path"] = DEFAULT_FALL_MODEL_PATH
        st.session_state["pose_model_path"] = DEFAULT_POSE_MODEL_PATH
        st.session_state["fall_threshold"] = DEFAULT_FALL_THRESHOLD
        st.session_state["fall_weight"] = DEFAULT_FALL_WEIGHT
        st.session_state["fall_confirm_windows"] = DEFAULT_FALL_CONFIRM_WINDOWS

        # Hardware-aware performance defaults (GPU -> 640/stride 1; CPU -> 512 or 416/stride 2)
        st.session_state["device_preference"] = DEFAULT_DEVICE_PREFERENCE
        st.session_state["use_fp16"] = DEFAULT_USE_FP16
        st.session_state["inference_imgsz"] = hw.recommended_imgsz
        st.session_state["inference_stride"] = hw.recommended_stride
        st.session_state["display_max_width"] = hw.recommended_display_width

        # Initialize PPE weights & enabled flags from PPE_REGISTRY
        st.session_state["ppe_weights"] = {
            key: rule.default_weight for key, rule in PPE_REGISTRY.items()
        }
        st.session_state["ppe_enabled"] = {
            key: rule.default_enabled for key, rule in PPE_REGISTRY.items()
        }

        # Initialize Alert Thresholds
        st.session_state["alert_thresholds"] = dict(DEFAULT_THRESHOLDS)

        # Initialize Theme Settings
        st.session_state["theme_preset"] = DEFAULT_THEME_NAME
        st.session_state["theme_colors"] = dict(THEME_PRESETS[DEFAULT_THEME_NAME])
        st.session_state["dark_default_migrated"] = True

        # Initialize Live Incident Logs
        st.session_state["incident_logs"] = list(DEFAULT_INCIDENT_LOGS)

        # Audit log persistence (default: ON, CSV)
        st.session_state["audit_save_enabled"] = True
        st.session_state["audit_backend"] = DEFAULT_AUDIT_BACKEND
        st.session_state["audit_dir"] = DEFAULT_AUDIT_DIR

        st.session_state["app_initialized"] = True

    @staticmethod
    def reset_to_defaults() -> None:
        """Reset all configurable settings back to defaults."""
        hw = detect_hardware(DEFAULT_DEVICE_PREFERENCE, DEFAULT_USE_FP16)
        st.session_state["confidence_threshold"] = DEFAULT_CONFIDENCE
        st.session_state["device_preference"] = DEFAULT_DEVICE_PREFERENCE
        st.session_state["use_fp16"] = DEFAULT_USE_FP16
        st.session_state["inference_imgsz"] = hw.recommended_imgsz
        st.session_state["inference_stride"] = hw.recommended_stride
        st.session_state["display_max_width"] = hw.recommended_display_width
        st.session_state["ppe_weights"] = {
            key: rule.default_weight for key, rule in PPE_REGISTRY.items()
        }
        st.session_state["ppe_enabled"] = {
            key: rule.default_enabled for key, rule in PPE_REGISTRY.items()
        }
        st.session_state["alert_thresholds"] = dict(DEFAULT_THRESHOLDS)
        st.session_state["theme_preset"] = DEFAULT_THEME_NAME
        st.session_state["theme_colors"] = dict(THEME_PRESETS[DEFAULT_THEME_NAME])
        st.session_state["incident_logs"] = list(DEFAULT_INCIDENT_LOGS)
        st.session_state["audit_save_enabled"] = True
        st.session_state["audit_backend"] = DEFAULT_AUDIT_BACKEND
        st.session_state["audit_dir"] = DEFAULT_AUDIT_DIR
        st.session_state["view_mode"] = "Single Camera"
        st.session_state["cameras"] = [dict(c) for c in DEFAULT_CAMERAS]
        st.session_state["multi_loop_videos"] = True
        st.session_state["violation_confirm_frames"] = DEFAULT_VIOLATION_CONFIRM_FRAMES
        st.session_state["min_person_height_px"] = DEFAULT_MIN_PERSON_HEIGHT_PX
        st.session_state["filter_unassociated_boxes"] = DEFAULT_FILTER_UNASSOCIATED_BOXES
        st.session_state["alert_cooldown_seconds"] = DEFAULT_ALERT_COOLDOWN_SECONDS
        st.session_state["fall_detection_enabled"] = DEFAULT_FALL_ENABLED
        st.session_state["fall_model_path"] = DEFAULT_FALL_MODEL_PATH
        st.session_state["pose_model_path"] = DEFAULT_POSE_MODEL_PATH
        st.session_state["fall_threshold"] = DEFAULT_FALL_THRESHOLD
        st.session_state["fall_weight"] = DEFAULT_FALL_WEIGHT
        st.session_state["fall_confirm_windows"] = DEFAULT_FALL_CONFIRM_WINDOWS

        keys_to_remove = [
            k for k in st.session_state.keys()
            if k.startswith(("slider_", "num_", "toggle_", "sel_", "txt_", "home_slider_", "perf_", "cam_", "logic_", "fall_"))
        ]
        for k in keys_to_remove:
            del st.session_state[k]

    @staticmethod
    def get_confidence() -> float:
        return float(st.session_state.get("confidence_threshold", DEFAULT_CONFIDENCE))

    @staticmethod
    def set_confidence(value: float) -> None:
        val = round(float(value), 2)
        st.session_state["confidence_threshold"] = val

    @staticmethod
    def get_weights() -> Dict[str, float]:
        return st.session_state.get("ppe_weights", {})

    @staticmethod
    def set_weight(ppe_key: str, value: float) -> None:
        val = round(float(value), 2)
        st.session_state["ppe_weights"][ppe_key] = val

    @staticmethod
    def get_enabled_classes() -> Dict[str, bool]:
        return st.session_state.get("ppe_enabled", {})

    @staticmethod
    def set_class_enabled(ppe_key: str, enabled: bool) -> None:
        st.session_state["ppe_enabled"][ppe_key] = bool(enabled)

    @staticmethod
    def get_thresholds() -> Dict[str, float]:
        return st.session_state.get("alert_thresholds", dict(DEFAULT_THRESHOLDS))

    @staticmethod
    def set_threshold(level: str, value: float) -> None:
        val = round(float(value), 2)
        st.session_state["alert_thresholds"][level] = val

    @staticmethod
    def get_theme_colors() -> Dict[str, str]:
        return st.session_state.get(
            "theme_colors", dict(THEME_PRESETS[DEFAULT_THEME_NAME])
        )

    @staticmethod
    def get_incident_logs() -> List[Dict[str, Any]]:
        return st.session_state.get("incident_logs", list(DEFAULT_INCIDENT_LOGS))

    @staticmethod
    def add_incident_log(entry: Dict[str, Any]) -> None:
        logs = st.session_state.get("incident_logs", list(DEFAULT_INCIDENT_LOGS))
        logs.insert(0, entry)
        st.session_state["incident_logs"] = logs[:15]

        # Full, persistent-for-the-session history for the Audit Log page (oldest first)
        audit = st.session_state.setdefault("audit_logs", [])
        audit.append(entry)
        if len(audit) > MAX_AUDIT_LOGS:
            del audit[: len(audit) - MAX_AUDIT_LOGS]

        # Persist to the selected backend (CSV / SQLite) when saving is enabled
        if StateManager.is_audit_save_enabled():
            try:
                StateManager.current_audit_store().append(entry)
                st.session_state["audit_save_error"] = None
            except Exception as exc:  # never break live monitoring on a storage error
                st.session_state["audit_save_error"] = str(exc)

    @staticmethod
    def is_audit_save_enabled() -> bool:
        return bool(st.session_state.get("audit_save_enabled", True))

    @staticmethod
    def set_audit_save_enabled(enabled: bool) -> None:
        st.session_state["audit_save_enabled"] = bool(enabled)

    @staticmethod
    def get_audit_backend() -> str:
        backend = st.session_state.get("audit_backend", DEFAULT_AUDIT_BACKEND)
        return backend if backend in AUDIT_BACKENDS else DEFAULT_AUDIT_BACKEND

    @staticmethod
    def set_audit_backend(backend: str) -> None:
        if backend in AUDIT_BACKENDS:
            st.session_state["audit_backend"] = backend

    @staticmethod
    def get_audit_dir() -> str:
        return st.session_state.get("audit_dir", DEFAULT_AUDIT_DIR)

    @staticmethod
    def set_audit_dir(directory: str) -> None:
        # Always stored as an absolute path (relative input is resolved from the project root)
        st.session_state["audit_dir"] = (
            str(resolve_audit_dir(directory)) if directory.strip() else DEFAULT_AUDIT_DIR
        )

    @staticmethod
    def current_audit_store():
        """Store for the currently selected format and folder."""
        return get_audit_store(StateManager.get_audit_backend(), StateManager.get_audit_dir())

    @staticmethod
    def get_audit_error() -> Any:
        return st.session_state.get("audit_save_error")

    @staticmethod
    def get_audit_logs() -> List[Dict[str, Any]]:
        """
        Audit history, newest first. When saving is enabled this reads the selected
        persistent store (so history survives restarts); otherwise session memory.
        """
        if StateManager.is_audit_save_enabled():
            try:
                return list(
                    reversed(
                        StateManager.current_audit_store().load(MAX_AUDIT_LOGS)
                    )
                )
            except Exception as exc:
                st.session_state["audit_save_error"] = str(exc)
        return list(reversed(st.session_state.get("audit_logs", [])))

    @staticmethod
    def clear_audit_logs() -> None:
        """Clear session history and the selected persistent store."""
        st.session_state["audit_logs"] = []
        if StateManager.is_audit_save_enabled():
            try:
                StateManager.current_audit_store().clear()
            except Exception as exc:
                st.session_state["audit_save_error"] = str(exc)

    # ---------------------------------------------------------
    # HARDWARE & PERFORMANCE SETTINGS
    # ---------------------------------------------------------
    @staticmethod
    def get_device_preference() -> str:
        pref = st.session_state.get("device_preference", DEFAULT_DEVICE_PREFERENCE)
        return pref if pref in DEVICE_PREFERENCES else DEFAULT_DEVICE_PREFERENCE

    @staticmethod
    def set_device_preference(preference: str) -> None:
        if preference in DEVICE_PREFERENCES:
            st.session_state["device_preference"] = preference

    @staticmethod
    def get_use_fp16() -> bool:
        return bool(st.session_state.get("use_fp16", DEFAULT_USE_FP16))

    @staticmethod
    def set_use_fp16(enabled: bool) -> None:
        st.session_state["use_fp16"] = bool(enabled)

    @staticmethod
    def get_inference_imgsz() -> int:
        val = int(st.session_state.get("inference_imgsz", INFERENCE_IMAGE_SIZE))
        return val if val in INFERENCE_IMAGE_SIZES else INFERENCE_IMAGE_SIZE

    @staticmethod
    def set_inference_imgsz(imgsz: int) -> None:
        if int(imgsz) in INFERENCE_IMAGE_SIZES:
            st.session_state["inference_imgsz"] = int(imgsz)

    @staticmethod
    def get_inference_stride() -> int:
        return max(1, min(5, int(st.session_state.get("inference_stride", DEFAULT_INFERENCE_STRIDE))))

    @staticmethod
    def set_inference_stride(stride: int) -> None:
        st.session_state["inference_stride"] = max(1, min(5, int(stride)))

    @staticmethod
    def get_display_max_width() -> int:
        val = int(st.session_state.get("display_max_width", DEFAULT_DISPLAY_MAX_WIDTH))
        return val if val in DISPLAY_WIDTH_OPTIONS else DEFAULT_DISPLAY_MAX_WIDTH

    @staticmethod
    def set_display_max_width(width: int) -> None:
        if int(width) in DISPLAY_WIDTH_OPTIONS:
            st.session_state["display_max_width"] = int(width)

    @staticmethod
    def get_hardware_profile() -> HardwareProfile:
        return detect_hardware(
            preference=StateManager.get_device_preference(),
            use_fp16=StateManager.get_use_fp16(),
        )

    # ---------------------------------------------------------
    # MULTI-CAMERA CCTV FLEET SETTINGS
    # ---------------------------------------------------------
    @staticmethod
    def get_view_mode() -> str:
        mode = st.session_state.get("view_mode", "Single Camera")
        return mode if mode in ("Single Camera", "Multi-Camera Grid") else "Single Camera"

    @staticmethod
    def set_view_mode(mode: str) -> None:
        if mode in ("Single Camera", "Multi-Camera Grid"):
            st.session_state["view_mode"] = mode

    @staticmethod
    def get_cameras() -> List[Dict[str, Any]]:
        cams = st.session_state.get("cameras")
        if not isinstance(cams, list) or not cams:
            cams = [dict(c) for c in DEFAULT_CAMERAS]
            st.session_state["cameras"] = cams
        return cams[:MAX_CAMERAS]

    @staticmethod
    def update_camera(cam_id: str, **updates: Any) -> None:
        cams = StateManager.get_cameras()
        for cam in cams:
            if cam.get("id") == cam_id:
                for k, v in updates.items():
                    if k == "source_type" and v not in CAMERA_SOURCE_TYPES:
                        continue
                    cam[k] = v
                break

    @staticmethod
    def get_multi_loop_videos() -> bool:
        return bool(st.session_state.get("multi_loop_videos", True))

    @staticmethod
    def set_multi_loop_videos(enabled: bool) -> None:
        st.session_state["multi_loop_videos"] = bool(enabled)

    # ---------------------------------------------------------
    # DETECTION LOGIC & FALSE-POSITIVE SUPPRESSION SETTINGS
    # ---------------------------------------------------------
    @staticmethod
    def get_violation_confirm_frames() -> int:
        return max(1, min(10, int(st.session_state.get("violation_confirm_frames", DEFAULT_VIOLATION_CONFIRM_FRAMES))))

    @staticmethod
    def set_violation_confirm_frames(frames: int) -> None:
        st.session_state["violation_confirm_frames"] = max(1, min(10, int(frames)))

    @staticmethod
    def get_min_person_height_px() -> int:
        return max(0, min(200, int(st.session_state.get("min_person_height_px", DEFAULT_MIN_PERSON_HEIGHT_PX))))

    @staticmethod
    def set_min_person_height_px(height_px: int) -> None:
        st.session_state["min_person_height_px"] = max(0, min(200, int(height_px)))

    @staticmethod
    def get_filter_unassociated_boxes() -> bool:
        return bool(st.session_state.get("filter_unassociated_boxes", DEFAULT_FILTER_UNASSOCIATED_BOXES))

    @staticmethod
    def set_filter_unassociated_boxes(enabled: bool) -> None:
        st.session_state["filter_unassociated_boxes"] = bool(enabled)

    @staticmethod
    def get_alert_cooldown_seconds() -> float:
        return max(0.0, min(60.0, round(float(st.session_state.get("alert_cooldown_seconds", DEFAULT_ALERT_COOLDOWN_SECONDS)), 1)))

    @staticmethod
    def set_alert_cooldown_seconds(seconds: float) -> None:
        st.session_state["alert_cooldown_seconds"] = max(0.0, min(60.0, round(float(seconds), 1)))

    # ---------------------------------------------------------
    # FALL DETECTION SETTINGS (BiLSTM + YOLO26s-Pose)
    # ---------------------------------------------------------
    @staticmethod
    def is_fall_detection_enabled() -> bool:
        return bool(st.session_state.get("fall_detection_enabled", DEFAULT_FALL_ENABLED))

    @staticmethod
    def set_fall_detection_enabled(enabled: bool) -> None:
        st.session_state["fall_detection_enabled"] = bool(enabled)

    @staticmethod
    def get_fall_threshold() -> float:
        return round(float(st.session_state.get("fall_threshold", DEFAULT_FALL_THRESHOLD)), 2)

    @staticmethod
    def set_fall_threshold(value: float) -> None:
        st.session_state["fall_threshold"] = max(0.30, min(0.95, round(float(value), 2)))

    @staticmethod
    def get_fall_weight() -> float:
        return round(float(st.session_state.get("fall_weight", DEFAULT_FALL_WEIGHT)), 2)

    @staticmethod
    def set_fall_weight(value: float) -> None:
        st.session_state["fall_weight"] = max(0.0, min(1.0, round(float(value), 2)))

    @staticmethod
    def get_fall_confirm_windows() -> int:
        return max(1, min(10, int(st.session_state.get("fall_confirm_windows", DEFAULT_FALL_CONFIRM_WINDOWS))))

    @staticmethod
    def set_fall_confirm_windows(windows: int) -> None:
        st.session_state["fall_confirm_windows"] = max(1, min(10, int(windows)))

    @staticmethod
    def get_fall_model_path() -> str:
        return str(st.session_state.get("fall_model_path", DEFAULT_FALL_MODEL_PATH))

    @staticmethod
    def get_pose_model_path() -> str:
        return str(st.session_state.get("pose_model_path", DEFAULT_POSE_MODEL_PATH))
