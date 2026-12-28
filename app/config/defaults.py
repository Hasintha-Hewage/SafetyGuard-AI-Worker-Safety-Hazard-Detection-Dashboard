"""
Default configuration values and extensible registries for the Hazard Detection System.
To add a new PPE class or theme preset in the future, simply extend the dictionaries below.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Model & Video Defaults
DEFAULT_MODEL_PATH = str(PROJECT_ROOT / "models" / "best.pt")
DEFAULT_FALL_MODEL_PATH = str(PROJECT_ROOT / "models" / "fall_bilstm_best.pth")
DEFAULT_POSE_MODEL_PATH = str(PROJECT_ROOT / "models" / "yolo26s-pose.pt")
DEFAULT_SAMPLE_VIDEOS = [
    str(PROJECT_ROOT / "Samples" / "Construction.mp4"),
    str(PROJECT_ROOT / "Construction.mp4"),
    str(PROJECT_ROOT / "Samples" / "Example.mp4"),
    str(PROJECT_ROOT / "Samples" / "Video.mp4"),
]
DEFAULT_CONFIDENCE = 0.40

# Multi-Camera CCTV defaults
MAX_CAMERAS = 4
CAMERA_SOURCE_TYPES = [
    "Upload Video",
    "Local File Path",
    "RTSP / Network URL",
    "Local Webcam",
]
DEFAULT_CAMERAS: List[Dict[str, object]] = [
    {
        "id": "CAM-01",
        "zone": "Bay South Gate",
        "source_type": "Upload Video",
        "source_value": "",
        "webcam_index": 0,
        "enabled": True,
    },
    {
        "id": "CAM-02",
        "zone": "Scaffolding Zone 2",
        "source_type": "Upload Video",
        "source_value": "",
        "webcam_index": 1,
        "enabled": True,
    },
    {
        "id": "CAM-03",
        "zone": "Rebar Assembly Area",
        "source_type": "RTSP / Network URL",
        "source_value": "",
        "webcam_index": 2,
        "enabled": False,
    },
    {
        "id": "CAM-04",
        "zone": "Perimeter Crane Base",
        "source_type": "RTSP / Network URL",
        "source_value": "",
        "webcam_index": 3,
        "enabled": False,
    },
]

# YOLO inference & runtime performance defaults
INFERENCE_IMAGE_SIZE = 640
INFERENCE_IMAGE_SIZES = [416, 512, 640]
DEVICE_PREFERENCES = ["Auto", "GPU (CUDA)", "CPU"]
DEFAULT_DEVICE_PREFERENCE = "Auto"
DEFAULT_USE_FP16 = True
DEFAULT_INFERENCE_STRIDE = 1
DISPLAY_WIDTH_OPTIONS = [720, 960, 1280, 0]  # 0 = Original resolution
DEFAULT_DISPLAY_MAX_WIDTH = 960
# Refresh the heavier HTML widgets (KPI cards, footer, header) every N frames
UI_REFRESH_EVERY_N_FRAMES = 5


@dataclass
class PPERuleConfig:
    """Extensible definition for a PPE detection rule."""
    key: str
    label: str
    violation_label: str
    icon: str                            # Google Material Symbol name
    default_weight: float
    default_enabled: bool
    required_class_ids: List[int]        # At least one of these classes means PPE is worn
    exposed_body_class_id: Optional[int] # Optional body part class ID (e.g., bare hands, head, face)
    require_exposed_part: bool           # If True, violation triggers only when exposed body part is detected
    description: str


# Extensible PPE Class Registry (SH17 Dataset Class IDs)
# 0: person, 3: face, 4: face-guard, 5: face-mask, 9: gloves,
# 10: helmet, 11: hands, 12: head, 15: safety-suit, 16: safety-vest
PPE_REGISTRY: Dict[str, PPERuleConfig] = {
    "helmet": PPERuleConfig(
        key="helmet",
        label="Safety Helmet",
        violation_label="No Helmet",
        icon="engineering",
        default_weight=0.40,
        default_enabled=True,
        required_class_ids=[10],
        exposed_body_class_id=12,
        require_exposed_part=False,
        description="Detects missing safety helmet (Class 10: helmet, Class 12: exposed head).",
    ),
    "vest": PPERuleConfig(
        key="vest",
        label="Safety Vest",
        violation_label="No Safety Vest",
        icon="checkroom",
        default_weight=0.30,
        default_enabled=True,
        required_class_ids=[16, 15],
        exposed_body_class_id=None,
        require_exposed_part=False,
        description="Detects missing safety vest or safety suit (Class 16: safety-vest, Class 15: safety-suit).",
    ),
    "gloves": PPERuleConfig(
        key="gloves",
        label="Gloves",
        violation_label="No Gloves",
        icon="back_hand",
        default_weight=0.15,
        default_enabled=True,
        required_class_ids=[9],
        exposed_body_class_id=11,
        require_exposed_part=False,
        description="Detects missing safety gloves (Class 9: gloves, Class 11: bare hands).",
    ),
    "mask": PPERuleConfig(
        key="mask",
        label="Face Mask",
        violation_label="No Face Mask",
        icon="masks",
        default_weight=0.15,
        default_enabled=True,
        required_class_ids=[5, 4],
        exposed_body_class_id=3,
        require_exposed_part=False,
        description="Detects missing face-mask or face-guard (Class 5: face-mask, Class 4: face-guard, Class 3: face).",
    ),
}

# Default Severity Alert Thresholds
DEFAULT_THRESHOLDS: Dict[str, float] = {
    "HIGH": 0.60,
    "MEDIUM": 0.30,
    "LOW": 0.10,
}

# False-positive suppression & temporal smoothing defaults (Decision / Detection Layers)
DEFAULT_VIOLATION_CONFIRM_FRAMES = 3
DEFAULT_MIN_PERSON_HEIGHT_PX = 40
DEFAULT_FILTER_UNASSOCIATED_BOXES = True
DEFAULT_ALERT_COOLDOWN_SECONDS = 5.0

# BiLSTM Fall Detection defaults (Enhanced Conv1D-BiLSTM + YOLO26s-Pose)
DEFAULT_FALL_ENABLED = True
DEFAULT_FALL_SEQ_LENGTH = 24
DEFAULT_FALL_THRESHOLD = 0.70
DEFAULT_FALL_WEIGHT = 0.90
DEFAULT_FALL_CONFIRM_WINDOWS = 3
FALL_VIOLATION_LABEL = "Worker Fall Detected"

# Semantic alert colors (error = red, warning = amber, safe = green)
ALERT_STYLES: Dict[str, Dict[str, str]] = {
    "HIGH": {"label": "HIGH ALERT", "hex": "#DC2626", "icon": "error"},
    "MEDIUM": {"label": "MEDIUM ALERT", "hex": "#F59E0B", "icon": "warning"},
    "LOW": {"label": "LOW ALERT", "hex": "#EAB308", "icon": "info"},
    "SAFE": {"label": "SAFE", "hex": "#16A34A", "icon": "check_circle"},
}
VIOLATION_COLOR = ALERT_STYLES["HIGH"]["hex"]   # red
COMPLIANT_COLOR = ALERT_STYLES["SAFE"]["hex"]   # green


def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    """OpenCV draws in BGR order."""
    r, g, b = hex_to_rgb(hex_color)
    return b, g, r


def alert_style_for(alert_level: str) -> Dict[str, str]:
    """Look up the style for a label such as 'HIGH ALERT' (defaults to SAFE)."""
    for key in ("HIGH", "MEDIUM", "LOW"):
        if key in alert_level:
            return ALERT_STYLES[key]
    return ALERT_STYLES["SAFE"]


# Modern 2-Tone & 3-Tone Blue UI Theme Presets
DEFAULT_THEME_NAME = "Cobalt Modern Dark (2-Tone Slate)"

THEME_PRESETS: Dict[str, Dict[str, str]] = {
    "Cobalt Modern Dark (2-Tone Slate)": {
        "primary_color": "#3B82F6",
        "background_color": "#0B0F17",
        "secondary_bg_color": "#111827",
        "sidebar_bg_color": "#111827",
        "text_color": "#F8FAFC",
        "accent_color": "#60A5FA",
    },
    "Cobalt Enterprise Light (3-Tone)": {
        "primary_color": "#2563EB",
        "background_color": "#F8FAFC",
        "secondary_bg_color": "#FFFFFF",
        "sidebar_bg_color": "#FFFFFF",
        "text_color": "#0F172A",
        "accent_color": "#0EA5E9",
    },
    "Deep Sapphire Dark (3-Tone)": {
        "primary_color": "#6366F1",
        "background_color": "#090D16",
        "secondary_bg_color": "#111827",
        "sidebar_bg_color": "#111827",
        "text_color": "#F9FAFB",
        "accent_color": "#818CF8",
    },
    "Nordic Ice Blue Light (2-Tone)": {
        "primary_color": "#0284C7",
        "background_color": "#F0F6FC",
        "secondary_bg_color": "#FFFFFF",
        "sidebar_bg_color": "#FFFFFF",
        "text_color": "#0F172A",
        "accent_color": "#38BDF8",
    },
}
