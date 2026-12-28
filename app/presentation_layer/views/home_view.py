"""
Home View (Presentation Layer)
Implements the exact Stitch UI layout:
- Top 8:4 Grid:
  - Left (8/12): Live CCTV Feed & Inference View Card (with REC badge, FPS/RES badges,
    interactive CCTV HUD standby viewport / live OpenCV video stream, and dynamic BBox Filter footer
    reflecting all enabled PPE classes)
  - Right (4/12): STREAM CONTROLS Contextual Panel (Video Input Source, Use Local Webcam toggle,
    YOLO Confidence Threshold slider with badge, Start/Stop buttons, and Active Detection Profile)
- Bottom 4-Column KPI Grid: System Telemetry & Decision Layer Logs
- Bottom Incident Table: Real-Time Hazard Incident Stream
"""

from datetime import datetime
import time
from typing import Any, Dict, List, Optional
import streamlit as st
from app.config.defaults import (
    CAMERA_SOURCE_TYPES,
    COMPLIANT_COLOR,
    DEFAULT_FALL_SEQ_LENGTH,
    FALL_VIOLATION_LABEL,
    PPE_REGISTRY,
    UI_REFRESH_EVERY_N_FRAMES,
    VIOLATION_COLOR,
    alert_style_for,
    hex_to_rgb,
)
from app.config.hardware import configure_runtime, release_runtime_memory
from app.config.state_manager import StateManager
from app.data_layer.video_stream import (
    CameraStreamManager,
    open_video_source,
    release_video_source,
)
from app.decision_layer.safety_evaluator import (
    IncidentDeduplicator,
    TemporalSafetyFilter,
    aggregate_multi_camera_decisions,
    evaluate_frame_safety,
)
from app.detection_layer.detector import (
    SimpleCameraTracker,
    annotate_frame,
    filter_false_positive_detections,
    get_active_yolo_class_ids,
    load_yolo_model,
    run_batch_inference,
    run_inference,
    warmup_model,
)
from app.detection_layer.fall_detector import (
    FallDetectionEngine,
    load_fall_model,
    load_pose_model,
    run_batch_fall_detection,
    run_fall_detection,
    warmup_fall_pipeline,
)


def _rgba(hex_color: str, alpha: float) -> str:
    """Convert '#RRGGBB' into a CSS rgba() string."""
    r, g, b = hex_to_rgb(hex_color)
    return f"rgba({r},{g},{b},{alpha})"


def _html_fragment(markup: str) -> str:
    """Normalize generated HTML by stripping line-leading whitespace so Markdown never treats it as an indented code block."""
    return "\n".join(
        line.strip() for line in markup.strip().splitlines() if line.strip()
    )


def _render_feed_header_html(
    fps: float = 0.0,
    res: str = "Standby",
    title: str = "Live CCTV Feed & Inference View",
    badge_text: str = "REC",
) -> str:
    """Return HTML for the Live CCTV Feed card header."""
    return _html_fragment(f"""
    <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px; padding-bottom:12px; margin-bottom:12px; border-bottom:1px solid rgba(148,163,184,0.22);">
        <div style="display:flex; align-items:center; gap:9px; flex-wrap:wrap;">
            <span class="material-symbols-rounded" style="color:#2563EB; font-size:21px;">videocam</span>
            <span style="font-family:'Plus Jakarta Sans',sans-serif; font-size:14px; font-weight:700;">{title}</span>
            <span style="display:inline-flex; align-items:center; gap:5px; padding:2px 8px; border-radius:9999px; font-family:'JetBrains Mono',monospace; font-size:10px; font-weight:700; background:rgba(37,99,235,0.12); color:#2563EB; border:1px solid rgba(37,99,235,0.30);">
                <span style="width:6px; height:6px; border-radius:50%; background:#3B82F6; display:inline-block;"></span> {badge_text}
            </span>
        </div>
        <div style="display:flex; align-items:center; gap:8px;">
            <div style="padding:3px 8px; border-radius:6px; background:rgba(148,163,184,0.12); border:1px solid rgba(148,163,184,0.25); font-family:'JetBrains Mono',monospace; font-size:11px;">
                <span style="opacity:0.6;">FPS:</span> <strong style="color:#2563EB;">{fps:.1f}</strong>
            </div>
            <div style="padding:3px 8px; border-radius:6px; background:rgba(148,163,184,0.12); border:1px solid rgba(148,163,184,0.25); font-family:'JetBrains Mono',monospace; font-size:11px;">
                <span style="opacity:0.6;">RES:</span> <strong>{res}</strong>
            </div>
            <span class="material-symbols-rounded" style="font-size:19px; opacity:0.55;">fullscreen</span>
        </div>
    </div>
    """)


def _render_cam_tile_header_html(
    cam_id: str,
    zone: str,
    status: str = "STANDBY",
    alert_level: str = "SAFE",
    worker_count: int = 0,
    violating_count: int = 0,
) -> str:
    """Compact header strip rendered above each tile in the Multi-Camera CCTV grid."""
    if status == "ONLINE":
        st_color, st_bg = "#16A34A", "rgba(22,163,74,0.14)"
    elif status == "OFFLINE":
        st_color, st_bg = VIOLATION_COLOR, _rgba(VIOLATION_COLOR, 0.14)
    else:
        st_color, st_bg = "#64748B", "rgba(148,163,184,0.14)"

    alert_sty = alert_style_for(alert_level)
    alert_hex = alert_sty["hex"]
    workers_chip = (
        f"<span style='font-family:\"JetBrains Mono\",monospace; font-size:10px; opacity:0.8;'>"
        f"{worker_count}W ({violating_count} HAZ)</span>"
        if status == "ONLINE"
        else ""
    )
    alert_chip = (
        f"<span style='padding:1px 6px; border-radius:9999px; font-family:\"JetBrains Mono\",monospace; "
        f"font-size:9.5px; font-weight:700; background:{_rgba(alert_hex, 0.15)}; color:{alert_hex}; "
        f"border:1px solid {_rgba(alert_hex, 0.35)};'>{alert_level}</span>"
        if status == "ONLINE"
        else ""
    )
    return _html_fragment(f"""
    <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:6px; padding-bottom:6px; margin-bottom:6px; border-bottom:1px solid rgba(148,163,184,0.20);">
        <div style="display:flex; align-items:center; gap:6px; min-width:0;">
            <span style="font-family:'JetBrains Mono',monospace; font-size:10.5px; font-weight:700; color:#2563EB;">{cam_id}</span>
            <span style="font-size:12px; font-weight:600; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">{zone}</span>
        </div>
        <div style="display:flex; align-items:center; gap:6px;">
            {workers_chip}
            {alert_chip}
            <span style="padding:1px 6px; border-radius:9999px; font-family:'JetBrains Mono',monospace; font-size:9.5px; font-weight:700; background:{st_bg}; color:{st_color};">{status}</span>
        </div>
    </div>
    """)


def _render_cam_tile_standby_html(
    cam_id: str,
    zone: str,
    source_type: str,
    note: str = "Ready — Click Start Monitoring",
    is_error: bool = False,
) -> str:
    """Compact 16:9 standby/offline placeholder card for a Multi-Camera CCTV tile."""
    accent = VIOLATION_COLOR if is_error else "#38BDF8"
    icon = "videocam_off" if is_error else "videocam"
    return _html_fragment(f"""
    <div style="position:relative; width:100%; height:195px; background:linear-gradient(180deg, #0F172A 0%, #1E293B 100%); border-radius:9px; overflow:hidden; border:1px solid #1E293B; display:flex; flex-direction:column; align-items:center; justify-content:center; text-align:center; padding:12px;">
        <div class="cctv-scanline" style="position:absolute; inset:0; opacity:0.28; pointer-events:none;"></div>
        <span class="material-symbols-rounded" style="font-size:30px; color:{accent}; margin-bottom:6px; z-index:2;">{icon}</span>
        <div style="font-family:'JetBrains Mono',monospace; font-size:11px; font-weight:700; color:#F8FAFC; z-index:2;">{cam_id} • {zone}</div>
        <div style="font-family:'JetBrains Mono',monospace; font-size:10px; color:#94A3B8; margin-top:3px; z-index:2;">Source: {source_type}</div>
        <div style="font-family:'JetBrains Mono',monospace; font-size:10px; color:{accent}; margin-top:6px; z-index:2;">{note}</div>
    </div>
    """)


def _render_standby_cctv_hud_html(enabled_ppe: Dict[str, bool]) -> str:
    """Return the modern 2/3-tone blue simulated 16:9 CCTV HUD viewport dynamically showing enabled PPE classes."""
    helmet_box = (
        """
        <div style="position:absolute; top:5%; left:16%; width:68%; height:16%; border:1px solid rgba(59,130,246,0.85); background:rgba(37,99,235,0.20); border-radius:2px;">
            <span style="font-family:'JetBrains Mono',monospace; font-size:8px; color:#FFFFFF; background:#2563EB; padding:1px 3px; position:absolute; bottom:2px; right:2px; border-radius:2px;">Helmet 0.97</span>
        </div>
        """
        if enabled_ppe.get("helmet", True)
        else ""
    )
    mask_box = (
        """
        <div style="position:absolute; top:23%; left:22%; width:56%; height:10%; border:1px solid rgba(56,189,248,0.85); background:rgba(56,189,248,0.20); border-radius:2px;">
            <span style="font-family:'JetBrains Mono',monospace; font-size:8px; color:#FFFFFF; background:#0284C7; padding:1px 3px; position:absolute; bottom:1px; right:2px; border-radius:2px;">Mask 0.91</span>
        </div>
        """
        if enabled_ppe.get("mask", True)
        else ""
    )
    vest_box = (
        """
        <div style="position:absolute; top:36%; left:8%; width:84%; height:32%; border:1px solid rgba(79,70,229,0.85); background:rgba(79,70,229,0.20); border-radius:2px;">
            <span style="font-family:'JetBrains Mono',monospace; font-size:8px; color:#FFFFFF; background:#4F46E5; padding:1px 3px; position:absolute; bottom:2px; right:2px; border-radius:2px;">Vest 0.92</span>
        </div>
        """
        if enabled_ppe.get("vest", True)
        else ""
    )
    gloves_box = (
        """
        <div style="position:absolute; top:70%; left:6%; width:32%; height:16%; border:1px solid rgba(14,165,233,0.85); background:rgba(14,165,233,0.20); border-radius:2px;">
            <span style="font-family:'JetBrains Mono',monospace; font-size:8px; color:#FFFFFF; background:#0EA5E9; padding:1px 3px; position:absolute; bottom:2px; right:2px; border-radius:2px;">Gloves 0.89</span>
        </div>
        """
        if enabled_ppe.get("gloves", True)
        else ""
    )

    return _html_fragment(f"""
    <div style="position:relative; width:100%; height:410px; background:linear-gradient(180deg, #0F172A 0%, #1E293B 50%, #0F172A 100%); border-radius:12px; overflow:hidden; user-select:none; border:1px solid #1E293B;">
        <div class="cctv-scanline" style="position:absolute; inset:0; opacity:0.35; pointer-events:none;"></div>

        <!-- Top-Left HUD Alert Banner -->
        <div style="position:absolute; top:12px; left:12px; z-index:10; display:flex; align-items:center; gap:8px; background:rgba(15,23,42,0.92); padding:6px 12px; border-radius:8px; border:1px solid rgba(59,130,246,0.35); color:#FFFFFF; font-family:'JetBrains Mono',monospace; font-size:11px;">
            <span style="display:inline-flex; align-items:center; gap:5px; font-weight:700; color:#60A5FA;">
                <span style="width:7px; height:7px; border-radius:50%; background:#3B82F6; display:inline-block;"></span>
                MEDIUM ALERT
            </span>
            <span style="opacity:0.4;">|</span>
            <span>Score: <strong>0.40</strong></span>
            <span style="opacity:0.4;">|</span>
            <span>Inference: <strong style="color:#38BDF8;">18.4ms</strong></span>
        </div>

        <!-- Top-Right Camera Metadata -->
        <div style="position:absolute; top:12px; right:12px; z-index:10; display:flex; align-items:center; gap:7px; background:rgba(15,23,42,0.85); padding:5px 10px; border-radius:6px; border:1px solid rgba(148,163,184,0.28); color:#CBD5E1; font-family:'JetBrains Mono',monospace; font-size:10px;">
            <span>CAM-04 [BAY_SOUTH_ZONE]</span>
            <span style="width:6px; height:6px; border-radius:50%; background:#38BDF8; display:inline-block;"></span>
        </div>

        <!-- Simulated Worker 1: Compliant (Shows all active PPE sub-boxes) -->
        <div style="position:absolute; top:22%; left:14%; width:17%; height:56%; border:2px solid #0EA5E9; background:rgba(14,165,233,0.12); border-radius:3px;">
            <div style="position:absolute; top:-22px; left:-2px; background:#0284C7; color:#FFFFFF; font-family:'JetBrains Mono',monospace; font-size:10px; font-weight:700; padding:2px 6px; border-radius:3px 3px 0 0; white-space:nowrap;">
                ✓ ID: #104 COMPLIANT 0.94
            </div>
            {helmet_box}
            {mask_box}
            {vest_box}
            {gloves_box}
        </div>

        <!-- Simulated Worker 2: Hazard No Helmet / Missing Gloves -->
        <div style="position:absolute; top:24%; left:40%; width:18%; height:58%; border:2px solid #2563EB; background:rgba(37,99,235,0.14); box-shadow:0 0 16px rgba(37,99,235,0.30); border-radius:3px;">
            <div style="position:absolute; top:-22px; left:-2px; background:#1D4ED8; color:#FFFFFF; font-family:'JetBrains Mono',monospace; font-size:10px; font-weight:700; padding:2px 6px; border-radius:3px 3px 0 0; white-space:nowrap;">
                ▲ ID: #107 HAZARD: NO HELMET
            </div>
            <div style="position:absolute; top:5%; left:16%; width:68%; height:18%; border:2px dashed #60A5FA; background:rgba(37,99,235,0.28); border-radius:2px;">
                <span style="font-family:'JetBrains Mono',monospace; font-size:8px; font-weight:700; color:#FFFFFF; background:#2563EB; padding:1px 3px; position:absolute; bottom:2px; right:2px; border-radius:2px;">NO HELMET (0.88)</span>
            </div>
            <div style="position:absolute; top:28%; left:10%; width:80%; height:36%; border:1px solid rgba(79,70,229,0.85); background:rgba(79,70,229,0.20); border-radius:2px;">
                <span style="font-family:'JetBrains Mono',monospace; font-size:8px; color:#FFFFFF; background:#4F46E5; padding:1px 3px; position:absolute; bottom:2px; right:2px; border-radius:2px;">Vest 0.89</span>
            </div>
        </div>

        <!-- Simulated Worker 3: Compliant -->
        <div style="position:absolute; top:26%; left:66%; width:15%; height:54%; border:2px solid #0EA5E9; background:rgba(14,165,233,0.10); border-radius:3px;">
            <div style="position:absolute; top:-22px; left:-2px; background:#0284C7; color:#FFFFFF; font-family:'JetBrains Mono',monospace; font-size:10px; font-weight:700; padding:2px 6px; border-radius:3px 3px 0 0; white-space:nowrap;">
                ✓ ID: #112 COMPLIANT 0.91
            </div>
        </div>

        <!-- Simulated Worker 4: Background Compliant -->
        <div style="position:absolute; top:32%; left:85%; width:11%; height:38%; border:2px solid rgba(14,165,233,0.8); background:rgba(14,165,233,0.10); border-radius:3px;">
            <div style="position:absolute; top:-18px; left:-2px; background:#0284C7; color:#FFFFFF; font-family:'JetBrains Mono',monospace; font-size:8px; padding:1px 4px; border-radius:3px 3px 0 0; white-space:nowrap;">
                ID: #118 PPE OK 0.84
            </div>
        </div>

        <!-- Bottom Video HUD Bar -->
        <div style="position:absolute; bottom:12px; left:12px; right:12px; z-index:10; display:flex; align-items:center; justify-content:space-between; background:rgba(15,23,42,0.92); padding:7px 14px; border-radius:8px; border:1px solid rgba(148,163,184,0.25); color:#CBD5E1; font-family:'JetBrains Mono',monospace; font-size:11px;">
            <div style="display:flex; align-items:center; gap:12px; flex-wrap:wrap;">
                <span style="color:#38BDF8; font-weight:600;">((•)) YOLOv8s Standby Preview</span>
                <span style="opacity:0.4;">|</span>
                <span>Frame: 14,892</span>
                <span style="opacity:0.4;">|</span>
                <span>Decisions/Sec: 32</span>
            </div>
            <div style="color:#93C5FD; font-weight:600;">
                Zone 3: Monitored Industrial Bay
            </div>
        </div>
    </div>
    """)


def _render_bbox_footer_html(
    ppe_counts: Optional[Dict[str, int]] = None,
    enabled_ppe: Optional[Dict[str, bool]] = None,
    violation_count: int = 1,
    engine_label: str = "PyTorch Auto Engine",
    fall_enabled: bool = False,
    fall_status: str = "STANDBY",
    fall_prob: float = 0.0,
    fall_buffer: int = 0,
    fall_seq_len: int = DEFAULT_FALL_SEQ_LENGTH,
) -> str:
    """
    Return HTML for the BBox Filter footer below the video viewport.
    Dynamically renders pills for all enabled PPE classes in PPE_REGISTRY + Fall Monitor!
    """
    default_standby_counts = {"helmet": 3, "vest": 4, "gloves": 3, "mask": 2}
    counts = ppe_counts if ppe_counts is not None else default_standby_counts
    enabled = (
        enabled_ppe
        if enabled_ppe is not None
        else {k: r.default_enabled for k, r in PPE_REGISTRY.items()}
    )

    pills_html = ""
    for key, rule in PPE_REGISTRY.items():
        if enabled.get(key, rule.default_enabled):
            c = counts.get(key, 0)
            pills_html += f"""
            <span style="display:inline-flex; align-items:center; gap:5px; padding:2px 8px; border-radius:5px; background:rgba(37,99,235,0.10); color:#2563EB; border:1px solid rgba(37,99,235,0.28); font-family:'JetBrains Mono',monospace; font-size:11px;">
                <span style="width:6px; height:6px; border-radius:50%; background:#3B82F6;"></span> {rule.label} ({c})
            </span>
            """

    fall_pill_html = ""
    if fall_enabled:
        if fall_status == "FALL DETECTED":
            fc, fbg, fbd = VIOLATION_COLOR, _rgba(VIOLATION_COLOR, 0.18), _rgba(VIOLATION_COLOR, 0.45)
            ftxt = f"FALL DETECTED ({fall_prob:.0%})"
        elif fall_status == "NORMAL":
            fc, fbg, fbd = COMPLIANT_COLOR, _rgba(COMPLIANT_COLOR, 0.12), _rgba(COMPLIANT_COLOR, 0.35)
            ftxt = "Fall Monitor: OK"
        elif fall_status == "BUFFERING":
            fc, fbg, fbd = "#0284C7", "rgba(14,165,233,0.12)", "rgba(14,165,233,0.32)"
            ftxt = f"Fall Buffer ({fall_buffer}/{fall_seq_len})"
        else:
            fc, fbg, fbd = "#0284C7", "rgba(14,165,233,0.12)", "rgba(14,165,233,0.32)"
            ftxt = "Fall Monitor: Active"
        fall_pill_html = f"""
        <span style="display:inline-flex; align-items:center; gap:5px; padding:2px 8px; border-radius:5px; background:{fbg}; color:{fc}; border:1px solid {fbd}; font-family:'JetBrains Mono',monospace; font-size:11px; font-weight:600;">
            <span style="width:6px; height:6px; border-radius:50%; background:{fc};"></span> {ftxt}
        </span>
        """

    return _html_fragment(f"""
    <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; padding-top:12px; margin-top:10px; border-top:1px solid rgba(148,163,184,0.22); font-size:12px;">
        <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
            <span style="opacity:0.65; font-weight:500;">BBox Filter:</span>
            {pills_html}
            {fall_pill_html}
            <span style="display:inline-flex; align-items:center; gap:5px; padding:2px 8px; border-radius:5px; background:{_rgba(VIOLATION_COLOR, 0.14)}; color:{VIOLATION_COLOR}; border:1px solid {_rgba(VIOLATION_COLOR, 0.35)}; font-family:'JetBrains Mono',monospace; font-size:11px;">
                <span style="width:6px; height:6px; border-radius:50%; background:{VIOLATION_COLOR};"></span> Violation ({violation_count})
            </span>
        </div>
        <div style="font-family:'JetBrains Mono',monospace; font-size:11px; opacity:0.55;">
            {engine_label}
        </div>
    </div>
    """)


def _render_kpi_grid_html(
    alert_level: str = "MEDIUM ALERT",
    compliance_pct: float = 75.0,
    worker_count: int = 4,
    compliant_count: int = 3,
    violating_count: int = 1,
    max_score: float = 0.40,
    high_threshold: float = 0.60,
    latency_ms: float = 18.4,
    hardware_label: str = "Auto",
) -> str:
    """Render the 4-column KPI Grid HTML (red = error, amber = warning, green = safe)."""
    style = alert_style_for(alert_level)
    alert_color = style["hex"]
    alert_bg = _rgba(alert_color, 0.14)
    alert_icon = style["icon"]
    ok_color = COMPLIANT_COLOR
    haz_color = VIOLATION_COLOR

    return _html_fragment(f"""
    <div style="margin-top:22px; margin-bottom:22px;">
        <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:12px;">
            <div style="display:flex; align-items:center; gap:8px;">
                <span class="material-symbols-rounded" style="font-size:18px; opacity:0.65;">speed</span>
                <span style="font-family:'JetBrains Mono',monospace; font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:0.06em; opacity:0.7;">System Telemetry &amp; Decision Layer Logs</span>
            </div>
            <span style="font-family:'JetBrains Mono',monospace; font-size:11px; opacity:0.55;">Sample Frequency: 60Hz</span>
        </div>

        <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:16px;">
            <!-- Card 1: SYSTEM ALERT STATUS -->
            <div class="kpi-card" style="border-color:{alert_color}55;">
                <div class="kpi-card-top">
                    <span class="kpi-label">System Alert Status</span>
                    <div class="kpi-icon-box" style="background:{alert_bg};">
                        <span class="material-symbols-rounded" style="font-size:18px; color:{alert_color};">{alert_icon}</span>
                    </div>
                </div>
                <div class="kpi-value-row">
                    <span style="font-family:'Plus Jakarta Sans',sans-serif; font-size:19px; font-weight:800; color:{alert_color};">{alert_level}</span>
                </div>
                <div class="kpi-footer">
                    <span>Safety Compliance:</span>
                    <span style="font-family:'JetBrains Mono',monospace; font-weight:700; color:{alert_color};">{compliance_pct:.1f}%</span>
                </div>
            </div>

            <!-- Card 2: ACTIVE WORKERS DETECTED -->
            <div class="kpi-card">
                <div class="kpi-card-top">
                    <span class="kpi-label">Active Workers Detected</span>
                    <div class="kpi-icon-box" style="background:rgba(37,99,235,0.10);">
                        <span class="material-symbols-rounded" style="font-size:18px; color:#2563EB;">groups</span>
                    </div>
                </div>
                <div class="kpi-value-row">
                    <span style="font-family:'JetBrains Mono',monospace; font-size:28px; font-weight:700;">{worker_count}</span>
                    <span style="font-family:'JetBrains Mono',monospace; font-size:11px; opacity:0.55;">person instances</span>
                </div>
                <div class="kpi-footer">
                    <span>Compliant / Violating:</span>
                    <span style="font-family:'JetBrains Mono',monospace; font-weight:600;">
                        <span style="color:{ok_color};">{compliant_count} OK</span> / <span style="color:{haz_color}; font-weight:700;">{violating_count} HAZ</span>
                    </span>
                </div>
            </div>

            <!-- Card 3: MAX SEVERITY SCORE -->
            <div class="kpi-card">
                <div class="kpi-card-top">
                    <span class="kpi-label">Max Severity Score</span>
                    <div class="kpi-icon-box" style="background:{alert_bg};">
                        <span class="material-symbols-rounded" style="font-size:18px; color:{alert_color};">speed</span>
                    </div>
                </div>
                <div class="kpi-value-row">
                    <span style="font-family:'JetBrains Mono',monospace; font-size:28px; font-weight:700; color:{alert_color};">{max_score:.2f}</span>
                    <span style="font-family:'JetBrains Mono',monospace; font-size:11px; opacity:0.55;">/ 1.00 index</span>
                </div>
                <div class="kpi-footer">
                    <span>Escalation Trigger:</span>
                    <span style="font-family:'JetBrains Mono',monospace; font-weight:600;">&gt; {high_threshold:.2f} (High Alert)</span>
                </div>
            </div>

            <!-- Card 4: INFERENCE LATENCY -->
            <div class="kpi-card">
                <div class="kpi-card-top">
                    <span class="kpi-label">Inference Latency</span>
                    <div class="kpi-icon-box" style="background:rgba(14,165,233,0.12);">
                        <span class="material-symbols-rounded" style="font-size:18px; color:#0284C7;">timer</span>
                    </div>
                </div>
                <div class="kpi-value-row">
                    <span style="font-family:'JetBrains Mono',monospace; font-size:28px; font-weight:700; color:#0284C7;">{latency_ms:.1f}</span>
                    <span style="font-family:'JetBrains Mono',monospace; font-size:11px; opacity:0.55;">ms / frame</span>
                </div>
                <div class="kpi-footer">
                    <span>Hardware Profile:</span>
                    <span style="font-family:'JetBrains Mono',monospace; font-weight:600;">{hardware_label}</span>
                </div>
            </div>
        </div>
    </div>
    """)


def _render_incident_table_html(logs: List[Dict[str, Any]]) -> str:
    """Render the Real-Time Hazard Incident Stream table HTML in 2/3-tone blue palette."""
    rows_html = ""
    for item in logs[:6]:
        if item.get("is_violation"):
            badge_html = f"""
            <span style="display:inline-flex; align-items:center; gap:4px; padding:2px 8px; border-radius:9999px; font-family:'JetBrains Mono',monospace; font-size:10px; font-weight:700; background:{_rgba(VIOLATION_COLOR, 0.14)}; color:{VIOLATION_COLOR}; border:1px solid {_rgba(VIOLATION_COLOR, 0.35)};">
                <span class="material-symbols-rounded" style="font-size:13px;">error</span> {item['status']}
            </span>
            """
        else:
            badge_html = f"""
            <span style="display:inline-flex; align-items:center; gap:4px; padding:2px 8px; border-radius:9999px; font-family:'JetBrains Mono',monospace; font-size:10px; font-weight:700; background:{_rgba(COMPLIANT_COLOR, 0.12)}; color:{COMPLIANT_COLOR}; border:1px solid {_rgba(COMPLIANT_COLOR, 0.30)};">
                <span class="material-symbols-rounded" style="font-size:13px;">check_circle</span> {item['status']}
            </span>
            """

        rows_html += f"""
        <tr>
            <td style="font-family:'JetBrains Mono',monospace; font-size:11px; opacity:0.65;">{item['timestamp']}</td>
            <td style="font-family:'JetBrains Mono',monospace; font-weight:700;">{item['worker_id']}</td>
            <td style="font-weight:500;">{item['zone']}</td>
            <td>{badge_html}</td>
            <td style="font-family:'JetBrains Mono',monospace;">{item['confidence']:.2f}</td>
            <td style="font-family:'JetBrains Mono',monospace; font-size:11px; opacity:0.75;">{item['action']}</td>
        </tr>
        """

    return _html_fragment(f"""
    <div style="display:flex; align-items:center; justify-content:space-between; padding-bottom:12px; margin-bottom:6px; border-bottom:1px solid rgba(148,163,184,0.22);">
        <div style="display:flex; align-items:center; gap:8px;">
            <span class="material-symbols-rounded" style="color:#4F46E5; font-size:20px;">receipt_long</span>
            <span style="font-family:'Plus Jakarta Sans',sans-serif; font-size:14px; font-weight:700;">Real-Time Hazard Incident Stream</span>
        </div>
        <span style="font-family:'JetBrains Mono',monospace; font-size:11px; opacity:0.55;">Auto-refresh: 1s</span>
    </div>
    <div style="overflow-x:auto;">
        <table class="incident-table">
            <thead>
                <tr>
                    <th>Timestamp</th>
                    <th>Tracking ID</th>
                    <th>Location Zone</th>
                    <th>Detected Status</th>
                    <th>Confidence</th>
                    <th>Action Taken</th>
                </tr>
            </thead>
            <tbody>
                {rows_html}
            </tbody>
        </table>
    </div>
    """)


def render_home_view() -> None:
    """Render the Stitch Home Dashboard view."""
    enabled_map = StateManager.get_enabled_classes()
    hw = StateManager.get_hardware_profile()
    imgsz = StateManager.get_inference_imgsz()
    stride = StateManager.get_inference_stride()
    display_max_width = StateManager.get_display_max_width()
    use_fp16 = StateManager.get_use_fp16() and hw.supports_fp16
    engine_footer_label = f"{hw.runtime_label} • {imgsz}px • Stride {stride}×"
    view_mode = StateManager.get_view_mode()
    cameras_cfg = StateManager.get_cameras()
    enabled_cams = [c for c in cameras_cfg if c.get("enabled", True)]
    fall_enabled = StateManager.is_fall_detection_enabled()
    fall_weight = StateManager.get_fall_weight()
    fall_threshold = StateManager.get_fall_threshold()
    fall_confirm_windows = StateManager.get_fall_confirm_windows()

    # Placeholders populated by whichever view mode is active
    tile_header_placeholders: Dict[str, Any] = {}
    tile_video_placeholders: Dict[str, Any] = {}
    multi_uploads: Dict[str, object] = {}
    uploaded_file = None
    use_webcam = False
    single_rtsp_url = ""

    # =========================================================
    # TOP 8:4 ASYMMETRIC GRID (Feed Left + Stream Controls Right)
    # =========================================================
    col_feed, col_controls = st.columns([2, 1], gap="medium")

    with col_feed:
        with st.container(border=True):
            feed_header_placeholder = st.empty()
            if view_mode == "Multi-Camera Grid":
                feed_header_placeholder.markdown(
                    _render_feed_header_html(
                        fps=0.0,
                        res=f"{len(enabled_cams)} Cam Grid",
                        title="Multi-Camera CCTV Wall & Batched Inference",
                        badge_text=f"{len(enabled_cams)} FEEDS",
                    ),
                    unsafe_allow_html=True,
                )
                if not enabled_cams:
                    st.warning(
                        "Enable at least one camera in Stream Controls to start multi-camera monitoring.",
                        icon=":material/videocam_off:",
                    )
                else:
                    # Responsive 2-column CCTV grid (1x1, 2x1, or 2x2)
                    num_cols = 1 if len(enabled_cams) == 1 else 2
                    for row_start in range(0, len(enabled_cams), num_cols):
                        row_cams = enabled_cams[row_start : row_start + num_cols]
                        grid_cols = st.columns(num_cols, gap="small")
                        for gcol, cam in zip(grid_cols, row_cams):
                            cid = str(cam["id"])
                            czone = str(cam.get("zone") or cid)
                            with gcol:
                                with st.container(border=True):
                                    hp = st.empty()
                                    hp.markdown(
                                        _render_cam_tile_header_html(cid, czone, status="STANDBY"),
                                        unsafe_allow_html=True,
                                    )
                                    vp = st.empty()
                                    vp.markdown(
                                        _render_cam_tile_standby_html(
                                            cid,
                                            czone,
                                            str(cam.get("source_type", "Upload Video")),
                                        ),
                                        unsafe_allow_html=True,
                                    )
                                    tile_header_placeholders[cid] = hp
                                    tile_video_placeholders[cid] = vp
            else:
                feed_header_placeholder.markdown(
                    _render_feed_header_html(fps=0.0, res="Standby"),
                    unsafe_allow_html=True,
                )

                video_placeholder = st.empty()
                video_placeholder.markdown(
                    _render_standby_cctv_hud_html(enabled_ppe=enabled_map),
                    unsafe_allow_html=True,
                )

            feed_footer_placeholder = st.empty()
            feed_footer_placeholder.markdown(
                _render_bbox_footer_html(
                    ppe_counts=None,
                    enabled_ppe=enabled_map,
                    violation_count=1,
                    engine_label=engine_footer_label,
                    fall_enabled=fall_enabled,
                    fall_status="STANDBY",
                ),
                unsafe_allow_html=True,
            )

    with col_controls:
        with st.container(border=True):
            # Stream Controls Panel Header
            st.markdown(
                _html_fragment(f"""
                <div style="display:flex; align-items:center; justify-content:space-between; padding-bottom:12px; margin-bottom:12px; border-bottom:1px solid rgba(148,163,184,0.22);">
                    <div style="display:flex; align-items:center; gap:8px;">
                        <div style="width:28px; height:28px; border-radius:7px; background:rgba(79,70,229,0.12); display:flex; align-items:center; justify-content:center;">
                            <span class="material-symbols-rounded" style="color:#4F46E5; font-size:18px;">tune</span>
                        </div>
                        <span style="font-family:'Plus Jakarta Sans',sans-serif; font-size:12px; font-weight:800; text-transform:uppercase; letter-spacing:0.06em;">Stream Controls</span>
                    </div>
                    <span style="font-family:'JetBrains Mono',monospace; font-size:10px; font-weight:700; padding:3px 8px; border-radius:5px; background:rgba(148,163,184,0.14); opacity:0.85;">{hw.short_badge}</span>
                </div>
                """),
                unsafe_allow_html=True,
            )

            # 0. Camera Mode Switcher (Single vs Multi-Camera Grid)
            def _on_mode_change() -> None:
                StateManager.set_view_mode(st.session_state["cam_view_mode_sel"])

            mode_options = ["Single Camera", "Multi-Camera Grid"]
            if st.session_state.get("cam_view_mode_sel") != view_mode:
                st.session_state["cam_view_mode_sel"] = view_mode
            st.selectbox(
                "Monitoring Mode",
                options=mode_options,
                key="cam_view_mode_sel",
                on_change=_on_mode_change,
                help="Monitor a single video/camera feed or run up to 4 simultaneous CCTV feeds in a grid.",
            )

            if view_mode == "Single Camera":
                # 1. Video Input Source
                st.markdown(
                    '<div style="font-size:12px; font-weight:600; margin-bottom:4px;">Video Input Source</div>',
                    unsafe_allow_html=True,
                )
                uploaded_file = st.file_uploader(
                    "Upload Industrial Video MP4/AVI",
                    type=["mp4", "avi", "mov"],
                    help="MAX 500MB • H.264 / HEVC",
                    label_visibility="collapsed",
                )

                # 2. Use Local Webcam Toggle Box
                with st.container(border=True):
                    wc_left, wc_right = st.columns([3, 1], vertical_alignment="center")
                    with wc_left:
                        st.markdown(
                            _html_fragment("""
                            <div style="display:flex; align-items:center; gap:9px;">
                                <div style="width:28px; height:28px; border-radius:7px; border:1px solid rgba(148,163,184,0.28); display:flex; align-items:center; justify-content:center; flex-shrink:0;">
                                    <span class="material-symbols-rounded" style="font-size:16px; opacity:0.75;">camera</span>
                                </div>
                                <div>
                                    <div style="font-size:12px; font-weight:600; line-height:1.2;">Use Local Webcam</div>
                                    <div style="font-family:'JetBrains Mono',monospace; font-size:10px; opacity:0.6;">Low-Latency Threaded Capture</div>
                                </div>
                            </div>
                            """),
                            unsafe_allow_html=True,
                        )
                    with wc_right:
                        use_webcam = st.toggle(
                            "Webcam",
                            value=False,
                            label_visibility="collapsed",
                        )

                with st.expander("RTSP / IP Camera URL (Optional)", expanded=False):
                    single_rtsp_url = st.text_input(
                        "RTSP / HTTP Stream URL",
                        placeholder="rtsp://user:pass@192.168.1.50:554/stream1",
                        key="cam_single_rtsp_url",
                        help="Takes priority over uploaded video / webcam when filled.",
                    )
            else:
                # Multi-Camera Fleet Configurator (up to 4 cameras)
                st.markdown(
                    '<div style="font-size:12px; font-weight:600; margin-bottom:4px;">CCTV Camera Feeds (1–4 Simultaneous)</div>',
                    unsafe_allow_html=True,
                )
                tabs = st.tabs([
                    f"{'● ' if c.get('enabled', True) else '○ '}{c['id']}"
                    for c in cameras_cfg
                ])
                for tab, cam in zip(tabs, cameras_cfg):
                    cid = str(cam["id"])
                    with tab:
                        en = st.toggle(
                            f"Enable {cid}",
                            value=bool(cam.get("enabled", True)),
                            key=f"cam_en_{cid}",
                        )
                        zone_val = st.text_input(
                            "Zone / Location Name",
                            value=str(cam.get("zone", cid)),
                            key=f"cam_zone_{cid}",
                        )
                        src_type = st.selectbox(
                            "Input Source",
                            options=CAMERA_SOURCE_TYPES,
                            index=CAMERA_SOURCE_TYPES.index(
                                cam.get("source_type", "Upload Video")
                                if cam.get("source_type") in CAMERA_SOURCE_TYPES
                                else "Upload Video"
                            ),
                            key=f"cam_src_type_{cid}",
                        )
                        src_val = str(cam.get("source_value", ""))
                        wc_idx = int(cam.get("webcam_index", 0))

                        if src_type == "Upload Video":
                            multi_uploads[cid] = st.file_uploader(
                                f"Upload video for {cid}",
                                type=["mp4", "avi", "mov"],
                                key=f"cam_upload_{cid}",
                                label_visibility="collapsed",
                            )
                        elif src_type == "Local File Path":
                            src_val = st.text_input(
                                "Local Video File Path",
                                value=src_val,
                                placeholder=r"H:\project\footage\Construction-Site-CCTV.html.mp4",
                                key=f"cam_path_{cid}",
                            )
                        elif src_type == "RTSP / Network URL":
                            src_val = st.text_input(
                                "RTSP / HTTP Stream URL",
                                value=src_val,
                                placeholder="rtsp://user:pass@192.168.1.50:554/stream1",
                                key=f"cam_rtsp_{cid}",
                            )
                        elif src_type == "Local Webcam":
                            wc_idx = int(
                                st.number_input(
                                    "Webcam Device Index",
                                    min_value=0,
                                    max_value=8,
                                    value=wc_idx,
                                    step=1,
                                    key=f"cam_wc_{cid}",
                                )
                            )

                        changed = (
                            en != bool(cam.get("enabled", True))
                            or zone_val != str(cam.get("zone", cid))
                            or src_type != str(cam.get("source_type", "Upload Video"))
                            or src_val != str(cam.get("source_value", ""))
                            or wc_idx != int(cam.get("webcam_index", 0))
                        )
                        if changed:
                            StateManager.update_camera(
                                cid,
                                enabled=en,
                                zone=zone_val,
                                source_type=src_type,
                                source_value=src_val,
                                webcam_index=wc_idx,
                            )
                            if en != bool(cam.get("enabled", True)):
                                st.rerun()

                def _on_loop_toggle() -> None:
                    StateManager.set_multi_loop_videos(st.session_state["cam_multi_loop"])

                st.toggle(
                    "Loop recorded videos while monitoring",
                    value=StateManager.get_multi_loop_videos(),
                    key="cam_multi_loop",
                    on_change=_on_loop_toggle,
                    help="Keeps shorter test CCTV clips running alongside longer feeds.",
                )

            # 3. YOLO Confidence Threshold Slider Card
            current_conf = StateManager.get_confidence()
            if (
                "home_slider_conf" not in st.session_state
                or round(float(st.session_state["home_slider_conf"]), 2) != round(current_conf, 2)
            ):
                st.session_state["home_slider_conf"] = current_conf

            def _on_home_conf_change() -> None:
                StateManager.set_confidence(st.session_state["home_slider_conf"])

            with st.container(border=True):
                st.markdown(
                    _html_fragment(f"""
                    <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:4px;">
                        <span style="display:inline-flex; align-items:center; gap:6px; font-size:12px; font-weight:600;">
                            <span class="material-symbols-rounded" style="color:#4F46E5; font-size:17px;">tune</span>
                            YOLO Confidence Threshold
                        </span>
                        <span style="font-family:'JetBrains Mono',monospace; font-size:12px; font-weight:700; color:#4F46E5; background:rgba(79,70,229,0.10); padding:2px 8px; border-radius:5px; border:1px solid rgba(79,70,229,0.25);">{current_conf:.2f}</span>
                    </div>
                    """),
                    unsafe_allow_html=True,
                )
                confidence_threshold = st.slider(
                    "YOLO Confidence Threshold",
                    min_value=0.05,
                    max_value=0.95,
                    step=0.05,
                    key="home_slider_conf",
                    on_change=_on_home_conf_change,
                    label_visibility="collapsed",
                )
                st.markdown(
                    _html_fragment("""
                    <div class="slider-custom-ticks">
                        <span>0.10 (High Recall)</span>
                        <span>0.50 (Balanced)</span>
                        <span>0.95 (High Precision)</span>
                    </div>
                    """),
                    unsafe_allow_html=True,
                )

            # 4. Action Buttons (Start / Stop Monitoring)
            btn_col1, btn_col2 = st.columns(2)
            with btn_col1:
                run_processing = st.button(
                    "Start Monitoring",
                    icon=":material/play_arrow:",
                    type="primary",
                    use_container_width=True,
                )
            with btn_col2:
                stop_processing = st.button(
                    "Stop Monitoring",
                    icon=":material/stop:",
                    use_container_width=True,
                )

            # 5. Active Detection Profile Card
            weights_map = StateManager.get_weights()
            active_count = sum(
                1 for k, r in PPE_REGISTRY.items() if enabled_map.get(k, r.default_enabled)
            ) + (1 if fall_enabled else 0)

            dot_colors = {
                "helmet": "#2563EB",
                "vest": "#4F46E5",
                "gloves": "#0284C7",
                "mask": "#38BDF8",
            }
            priority_labels = {
                "helmet": "Critical",
                "vest": "High",
                "gloves": "Moderate",
                "mask": "Moderate",
            }

            profile_rows = ""
            for key, rule in PPE_REGISTRY.items():
                is_on = enabled_map.get(key, rule.default_enabled)
                w_val = weights_map.get(key, rule.default_weight)
                dot_c = dot_colors.get(key, "#2563EB") if is_on else "#94A3B8"
                p_label = priority_labels.get(key, "Normal") if is_on else "Disabled"
                profile_rows += f"""
                <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:4px; padding:5px 0; font-size:12px; opacity:{'1.0' if is_on else '0.45'};">
                    <span style="display:inline-flex; align-items:center; gap:7px; font-weight:500;">
                        <span style="width:7px; height:7px; border-radius:50%; background:{dot_c}; display:inline-block; flex-shrink:0;"></span>
                        {rule.label}
                    </span>
                    <span style="font-family:'JetBrains Mono',monospace; font-size:11px; opacity:0.75;">Weight: {w_val:.2f} ({p_label})</span>
                </div>
                """

            fall_dot = VIOLATION_COLOR if fall_enabled else "#94A3B8"
            fall_label = "Emergency" if fall_enabled else "Disabled"
            profile_rows += f"""
            <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:4px; padding:5px 0; font-size:12px; opacity:{'1.0' if fall_enabled else '0.45'};">
                <span style="display:inline-flex; align-items:center; gap:7px; font-weight:500;">
                    <span style="width:7px; height:7px; border-radius:50%; background:{fall_dot}; display:inline-block; flex-shrink:0;"></span>
                    Fall Detection (BiLSTM)
                </span>
                <span style="font-family:'JetBrains Mono',monospace; font-size:11px; opacity:0.75;">Weight: {fall_weight:.2f} ({fall_label})</span>
            </div>
            """

            st.markdown(
                _html_fragment(f"""
                <div style="border:1px solid rgba(148,163,184,0.25); border-radius:12px; overflow:hidden; margin-top:4px;">
                    <div style="padding:9px 12px; background:rgba(148,163,184,0.10); display:flex; align-items:center; justify-content:space-between; border-bottom:1px solid rgba(148,163,184,0.18);">
                        <span style="display:inline-flex; align-items:center; gap:6px; font-size:12px; font-weight:600;">
                            <span class="material-symbols-rounded" style="font-size:17px; opacity:0.7;">list_alt</span>
                            Active Detection Profile
                        </span>
                        <span style="font-family:'JetBrains Mono',monospace; font-size:10px; opacity:0.65;">{active_count} Classes Active</span>
                    </div>
                    <div style="padding:10px 12px;">
                        {profile_rows}
                        <div style="margin-top:8px; padding-top:8px; border-top:1px solid rgba(148,163,184,0.18); display:flex; align-items:center; justify-content:space-between; font-family:'JetBrains Mono',monospace; font-size:11px;">
                            <span style="opacity:0.65;">Decision Logic:</span>
                            <span style="color:#4F46E5; font-weight:600;">Weighted Severity Matrix</span>
                        </div>
                    </div>
                </div>
                """),
                unsafe_allow_html=True,
            )

    # =========================================================
    # BOTTOM 4-COLUMN KPI GRID & INCIDENT STREAM TABLE
    # =========================================================
    thresholds = StateManager.get_thresholds()
    kpi_placeholder = st.empty()
    kpi_placeholder.markdown(
        _render_kpi_grid_html(
            alert_level="MEDIUM ALERT",
            compliance_pct=75.0,
            worker_count=4,
            compliant_count=3,
            violating_count=1,
            max_score=0.40,
            high_threshold=thresholds.get("HIGH", 0.60),
            latency_ms=18.4,
            hardware_label=hw.runtime_label,
        ),
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        incident_table_placeholder = st.empty()
        incident_table_placeholder.markdown(
            _render_incident_table_html(StateManager.get_incident_logs()),
            unsafe_allow_html=True,
        )

    # =========================================================
    # REAL-TIME VIDEO PROCESSING EXECUTION
    # =========================================================
    if stop_processing:
        st.toast("Monitoring stopped.", icon=":material/pause_circle:")
        return

    if not run_processing:
        return

    configure_runtime(hw)
    try:
        model = load_yolo_model(st.session_state["model_path"])
        warmup_model(model, device=hw.device, use_half=use_fp16, imgsz=imgsz)
    except Exception as exc:
        st.error(f"Failed to load YOLO model: {exc}", icon=":material/error:")
        return

    # Load Fall Detection models ONLY when the Fall Detection toggle is Active
    pose_model = None
    fall_model = None
    fall_active = False
    if fall_enabled:
        try:
            pose_model = load_pose_model(StateManager.get_pose_model_path())
            fall_model = load_fall_model(StateManager.get_fall_model_path())
            warmup_fall_pipeline(
                pose_model,
                fall_model,
                device=hw.device,
                use_half=use_fp16,
                imgsz=imgsz,
            )
            fall_active = True
        except Exception as exc:
            st.warning(
                f"Fall Detection weights unavailable ({exc}). Continuing with PPE detection only.",
                icon=":material/warning:",
            )

    weights = StateManager.get_weights()
    enabled_ppe = StateManager.get_enabled_classes()
    active_classes = get_active_yolo_class_ids(enabled_ppe)  # compute once per run
    refresh_every = max(1, UI_REFRESH_EVERY_N_FRAMES)
    confirm_frames = StateManager.get_violation_confirm_frames()
    min_person_h = StateManager.get_min_person_height_px()
    filter_bg = StateManager.get_filter_unassociated_boxes()
    deduplicator = IncidentDeduplicator(cooldown_seconds=StateManager.get_alert_cooldown_seconds())

    # ---------------------------------------------------------
    # MULTI-CAMERA BATCHED CCTV LOOP
    # ---------------------------------------------------------
    if view_mode == "Multi-Camera Grid":
        stream_mgr = CameraStreamManager(loop_videos=StateManager.get_multi_loop_videos())
        managed_cams = stream_mgr.open_cameras(
            camera_configs=StateManager.get_cameras(),
            uploaded_files=multi_uploads,
        )

        # Show immediate OFFLINE status for any misconfigured/unreachable cameras
        for cid, mcam in managed_cams.items():
            if mcam.status != "ONLINE":
                if cid in tile_header_placeholders:
                    tile_header_placeholders[cid].markdown(
                        _render_cam_tile_header_html(cid, mcam.zone, status="OFFLINE"),
                        unsafe_allow_html=True,
                    )
                if cid in tile_video_placeholders:
                    tile_video_placeholders[cid].markdown(
                        _render_cam_tile_standby_html(
                            cid,
                            mcam.zone,
                            mcam.source_type,
                            note=mcam.error or "Camera offline",
                            is_error=True,
                        ),
                        unsafe_allow_html=True,
                    )

        if not stream_mgr.online_ids():
            stream_mgr.release_all()
            release_runtime_memory(is_gpu=hw.is_gpu)
            st.error(
                "No cameras could be opened. Configure at least one valid video, webcam, or RTSP stream.",
                icon=":material/error:",
            )
            return

        trackers_by_cam: Dict[str, SimpleCameraTracker] = {
            cid: SimpleCameraTracker() for cid in stream_mgr.online_ids()
        }
        temporal_filters_by_cam: Dict[str, TemporalSafetyFilter] = {
            cid: TemporalSafetyFilter(confirm_frames=confirm_frames)
            for cid in stream_mgr.online_ids()
        }
        fall_engines_by_cam: Dict[str, FallDetectionEngine] = (
            {
                cid: FallDetectionEngine(
                    seq_length=DEFAULT_FALL_SEQ_LENGTH,
                    fall_threshold=fall_threshold,
                    confirm_windows=fall_confirm_windows,
                )
                for cid in stream_mgr.online_ids()
            }
            if fall_active
            else {}
        )
        last_detections_by_cam: Dict[str, List[Dict[str, Any]]] = {}
        last_decisions_by_cam: Dict[str, Dict[str, Any]] = {}
        last_falls_by_cam: Dict[str, Optional[Dict[str, Any]]] = {}
        last_batch_ms = 0.0
        frame_idx = 0
        last_tick = time.perf_counter()
        live_fps = 0.0
        # Keep per-tile display width compact so 2–4 tiles transfer quickly over WebSocket
        tile_display_w = min(display_max_width, 640) if display_max_width > 0 else 640

        try:
            while stream_mgr.online_ids():
                frames_by_cam = stream_mgr.read_all()
                if not frames_by_cam:
                    st.info("All camera streams have ended.", icon=":material/info:")
                    break

                frame_idx += 1
                should_infer = (frame_idx == 1) or ((frame_idx - 1) % stride == 0)

                if should_infer or not last_decisions_by_cam:
                    _, raw_detections_by_cam, batch_ms = run_batch_inference(
                        model=model,
                        frames_by_cam=frames_by_cam,
                        confidence_threshold=confidence_threshold,
                        enabled_ppe=enabled_ppe,
                        active_classes=active_classes,
                        trackers_by_cam=trackers_by_cam,
                        device=hw.device,
                        use_half=use_fp16,
                        imgsz=imgsz,
                    )
                    fall_batch_ms = 0.0
                    if fall_active and pose_model is not None and fall_model is not None:
                        falls_map, fall_batch_ms = run_batch_fall_detection(
                            pose_model=pose_model,
                            fall_model=fall_model,
                            frames_by_cam=frames_by_cam,
                            engines_by_cam=fall_engines_by_cam,
                            device=hw.device,
                            use_half=use_fp16,
                            imgsz=imgsz,
                        )
                        last_falls_by_cam.update(falls_map)

                    last_batch_ms = round(batch_ms + fall_batch_ms, 2)
                    per_cam_ms = last_batch_ms / max(len(frames_by_cam), 1)
                    for cid, raw_dets in raw_detections_by_cam.items():
                        dets = filter_false_positive_detections(
                            raw_dets,
                            min_person_height_px=min_person_h,
                            drop_unassociated=filter_bg,
                            suppress_redundant_head=filter_bg,
                        )
                        raw_dec = evaluate_frame_safety(
                            detections=dets,
                            weights=weights,
                            enabled_ppe=enabled_ppe,
                            thresholds=thresholds,
                            fall_result=last_falls_by_cam.get(cid) if fall_active else None,
                            fall_weight=fall_weight,
                        )
                        tfilt = temporal_filters_by_cam.setdefault(
                            cid, TemporalSafetyFilter(confirm_frames=confirm_frames)
                        )
                        last_detections_by_cam[cid] = dets
                        last_decisions_by_cam[cid] = tfilt.apply(raw_dec, thresholds=thresholds)
                else:
                    per_cam_ms = last_batch_ms / max(len(frames_by_cam), 1)

                # Render each online camera tile with per-camera tracked boxes & fall overlays
                for cid, frame in frames_by_cam.items():
                    mcam = managed_cams[cid]
                    dec = last_decisions_by_cam.get(cid)
                    if dec is None:
                        continue
                    rgb = annotate_frame(
                        None,
                        dec,
                        per_cam_ms,
                        frame=frame,
                        detections=last_detections_by_cam.get(cid, []),
                        display_max_width=tile_display_w,
                        camera_label=f"{cid} | {mcam.zone}",
                        fall_result=last_falls_by_cam.get(cid) if fall_active else None,
                    )
                    if cid in tile_video_placeholders:
                        tile_video_placeholders[cid].image(
                            rgb,
                            channels="RGB",
                            width="stretch",
                            output_format="JPEG",
                        )

                # Update any tiles that just dropped offline / ended
                for cid, mcam in managed_cams.items():
                    if cid not in frames_by_cam and mcam.status != "ONLINE":
                        if cid in tile_header_placeholders:
                            tile_header_placeholders[cid].markdown(
                                _render_cam_tile_header_html(cid, mcam.zone, status=mcam.status),
                                unsafe_allow_html=True,
                            )

                # End-to-end multi-camera wall FPS (full batch loop)
                now_tick = time.perf_counter()
                inst_fps = 1.0 / max(now_tick - last_tick, 1e-6)
                last_tick = now_tick
                live_fps = inst_fps if live_fps == 0.0 else 0.9 * live_fps + 0.1 * inst_fps

                active_decisions = {
                    cid: last_decisions_by_cam[cid]
                    for cid in frames_by_cam
                    if cid in last_decisions_by_cam
                }
                agg = aggregate_multi_camera_decisions(active_decisions, thresholds=thresholds)

                if frame_idx % refresh_every == 1 or refresh_every == 1:
                    n_online = len(frames_by_cam)
                    feed_header_placeholder.markdown(
                        _render_feed_header_html(
                            fps=round(live_fps, 1),
                            res=f"{n_online}× Batch ({live_fps * n_online:.0f} agg FPS)",
                            title="Multi-Camera CCTV Wall & Batched Inference",
                            badge_text=f"{n_online} LIVE",
                        ),
                        unsafe_allow_html=True,
                    )
                    for cid, dec in active_decisions.items():
                        if cid in tile_header_placeholders:
                            tile_header_placeholders[cid].markdown(
                                _render_cam_tile_header_html(
                                    cid,
                                    managed_cams[cid].zone,
                                    status="ONLINE",
                                    alert_level=dec["alert_level"],
                                    worker_count=dec["worker_count"],
                                    violating_count=dec["violating_count"],
                                ),
                                unsafe_allow_html=True,
                            )
                    agg_fall_prob = max(
                        (
                            float((last_falls_by_cam.get(cid) or {}).get("max_fall_prob", 0.0))
                            for cid in frames_by_cam
                        ),
                        default=0.0,
                    )
                    agg_fall_buf = max(
                        (
                            int((last_falls_by_cam.get(cid) or {}).get("buffer_frames", 0))
                            for cid in frames_by_cam
                        ),
                        default=0,
                    )
                    agg_fall_status = (
                        "FALL DETECTED"
                        if agg.get("fall_detected")
                        else ("NORMAL" if agg_fall_buf >= DEFAULT_FALL_SEQ_LENGTH else "BUFFERING")
                    )
                    feed_footer_placeholder.markdown(
                        _render_bbox_footer_html(
                            ppe_counts=agg["ppe_counts"],
                            enabled_ppe=enabled_ppe,
                            violation_count=agg["violating_count"],
                            engine_label=f"Batch {n_online}× • {engine_footer_label}",
                            fall_enabled=fall_active,
                            fall_status=agg_fall_status,
                            fall_prob=agg_fall_prob,
                            fall_buffer=agg_fall_buf,
                        ),
                        unsafe_allow_html=True,
                    )
                    kpi_placeholder.markdown(
                        _render_kpi_grid_html(
                            alert_level=agg["alert_level"],
                            compliance_pct=agg["compliance_pct"],
                            worker_count=agg["worker_count"],
                            compliant_count=agg["compliant_count"],
                            violating_count=agg["violating_count"],
                            max_score=agg["max_severity_score"],
                            high_threshold=thresholds.get("HIGH", 0.60),
                            latency_ms=last_batch_ms,
                            hardware_label=f"{hw.runtime_label} ({n_online} cams)",
                        ),
                        unsafe_allow_html=True,
                    )

                # Log confirmed incidents with per-worker cooldown deduplication
                if should_infer and active_decisions:
                    now_dt = datetime.now()
                    now_str = now_dt.strftime("%H:%M:%S.%f")[:-3]
                    date_str = now_dt.strftime("%Y-%m-%d")
                    logged_any = False

                    for cid, dec in active_decisions.items():
                        reports = dec.get("worker_reports", [])
                        if not reports:
                            continue
                        zone_label = f"{cid} · {managed_cams[cid].zone}"
                        violators = [r for r in reports if r["violations"]]
                        to_log = violators[:3] if violators else reports[:1]
                        for rep in reversed(to_log):
                            has_v = len(rep["violations"]) > 0
                            status_txt = (
                                ", ".join(rep["violations"])
                                if has_v
                                else "Compliant (Full PPE)"
                            )
                            if not deduplicator.should_log(cid, rep["worker_id"], status_txt):
                                continue
                            has_fall_v = FALL_VIOLATION_LABEL in rep["violations"]
                            action_txt = (
                                "Emergency Fall Alert Triggered"
                                if has_fall_v
                                else ("Audio Hooter Triggered" if has_v else "Logged")
                            )
                            StateManager.add_incident_log(
                                {
                                    "timestamp": now_str,
                                    "date": date_str,
                                    "worker_id": f"{cid} #{rep['worker_id']}",
                                    "zone": zone_label,
                                    "status": status_txt,
                                    "is_violation": has_v,
                                    "confidence": rep.get("conf", 0.90),
                                    "action": action_txt,
                                }
                            )
                            logged_any = True

                    if logged_any:
                        incident_table_placeholder.markdown(
                            _render_incident_table_html(StateManager.get_incident_logs()),
                            unsafe_allow_html=True,
                        )
        finally:
            stream_mgr.release_all()
            release_runtime_memory(is_gpu=hw.is_gpu)
        return

    # ---------------------------------------------------------
    # SINGLE-CAMERA REAL-TIME LOOP
    # ---------------------------------------------------------
    cap, temp_path = open_video_source(
        use_webcam=use_webcam,
        uploaded_file=uploaded_file,
        rtsp_url=single_rtsp_url or None,
    )

    if not cap.isOpened():
        release_video_source(cap, temp_path)
        st.error(
            "Could not open video source. Please check file path, RTSP URL, or webcam connection.",
            icon=":material/error:",
        )
        return

    frame_idx = 0
    last_tick = time.perf_counter()
    live_fps = 0.0
    last_detections: List[Dict[str, Any]] = []
    last_decision: Optional[Dict[str, Any]] = None
    last_fall_result: Optional[Dict[str, Any]] = None
    last_inference_ms = 0.0
    single_temporal_filter = TemporalSafetyFilter(confirm_frames=confirm_frames)
    single_fall_engine = (
        FallDetectionEngine(
            seq_length=DEFAULT_FALL_SEQ_LENGTH,
            fall_threshold=fall_threshold,
            confirm_windows=fall_confirm_windows,
        )
        if fall_active
        else None
    )

    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success or frame is None:
                st.info("End of video stream reached.", icon=":material/info:")
                break

            frame_idx += 1
            h, w = frame.shape[:2]
            should_infer = (frame_idx == 1) or ((frame_idx - 1) % stride == 0)

            if should_infer or last_decision is None:
                # Run YOLO Inference (tracking gives workers stable IDs across frames)
                result, raw_detections, ppe_ms = run_inference(
                    model=model,
                    frame=frame,
                    confidence_threshold=confidence_threshold,
                    enabled_ppe=enabled_ppe,
                    active_classes=active_classes,
                    track=True,
                    reset_tracker=(frame_idx == 1),
                    device=hw.device,
                    use_half=use_fp16,
                    imgsz=imgsz,
                )

                fall_res: Optional[Dict[str, Any]] = None
                fall_ms = 0.0
                if (
                    fall_active
                    and single_fall_engine is not None
                    and pose_model is not None
                    and fall_model is not None
                ):
                    fall_res = run_fall_detection(
                        pose_model=pose_model,
                        fall_model=fall_model,
                        frame=frame,
                        engine=single_fall_engine,
                        device=hw.device,
                        use_half=use_fp16,
                        imgsz=imgsz,
                    )
                    fall_ms = float(fall_res.get("total_ms", 0.0))

                inference_ms = round(ppe_ms + fall_ms, 2)
                detections = filter_false_positive_detections(
                    raw_detections,
                    min_person_height_px=min_person_h,
                    drop_unassociated=filter_bg,
                    suppress_redundant_head=filter_bg,
                )

                # Evaluate Frame via Decision Layer + Temporal Confirmation + Fall Alerts
                raw_decision = evaluate_frame_safety(
                    detections=detections,
                    weights=weights,
                    enabled_ppe=enabled_ppe,
                    thresholds=thresholds,
                    fall_result=fall_res,
                    fall_weight=fall_weight,
                )
                decision = single_temporal_filter.apply(raw_decision, thresholds=thresholds)

                last_detections = detections
                last_decision = decision
                last_fall_result = fall_res
                last_inference_ms = inference_ms
                if filter_bg:
                    annotated_frame_rgb = annotate_frame(
                        None,
                        decision,
                        inference_ms,
                        frame=frame,
                        detections=detections,
                        display_max_width=display_max_width,
                        fall_result=fall_res,
                    )
                else:
                    annotated_frame_rgb = annotate_frame(
                        result,
                        decision,
                        inference_ms,
                        display_max_width=display_max_width,
                        fall_result=fall_res,
                    )
            else:
                # Reuse cached detections on the fresh frame so video stays smooth
                decision = last_decision
                inference_ms = last_inference_ms
                annotated_frame_rgb = annotate_frame(
                    None,
                    decision,
                    inference_ms,
                    frame=frame,
                    detections=last_detections,
                    display_max_width=display_max_width,
                    fall_result=last_fall_result,
                )

            # End-to-end FPS (decode + inference + render), smoothed
            now_tick = time.perf_counter()
            inst_fps = 1.0 / max(now_tick - last_tick, 1e-6)
            last_tick = now_tick
            live_fps = inst_fps if live_fps == 0.0 else 0.9 * live_fps + 0.1 * inst_fps

            # Update Annotated Video Frame (every frame)
            video_placeholder.image(
                annotated_frame_rgb,
                channels="RGB",
                width="stretch",
                output_format="JPEG",
            )

            # Heavier HTML widgets are refreshed periodically, not every frame
            if frame_idx % refresh_every == 1 or refresh_every == 1:
                feed_header_placeholder.markdown(
                    _render_feed_header_html(fps=round(live_fps, 1), res=f"{w}×{h}"),
                    unsafe_allow_html=True,
                )
                feed_footer_placeholder.markdown(
                    _render_bbox_footer_html(
                        ppe_counts=decision.get("ppe_counts", {}),
                        enabled_ppe=enabled_ppe,
                        violation_count=decision.get("violating_count", 0),
                        engine_label=engine_footer_label,
                        fall_enabled=fall_active,
                        fall_status=decision.get("fall_status", "BUFFERING"),
                        fall_prob=decision.get("fall_prob", 0.0),
                        fall_buffer=decision.get("fall_buffer", 0),
                    ),
                    unsafe_allow_html=True,
                )
                kpi_placeholder.markdown(
                    _render_kpi_grid_html(
                        alert_level=decision["alert_level"],
                        compliance_pct=decision["compliance_pct"],
                        worker_count=decision["worker_count"],
                        compliant_count=decision["compliant_count"],
                        violating_count=decision["violating_count"],
                        max_score=decision["max_severity_score"],
                        high_threshold=thresholds.get("HIGH", 0.60),
                        latency_ms=inference_ms,
                        hardware_label=hw.runtime_label,
                    ),
                    unsafe_allow_html=True,
                )

            # Log confirmed worker status with per-worker cooldown deduplication
            if should_infer and decision["worker_reports"]:
                now_dt = datetime.now()
                now_str = now_dt.strftime("%H:%M:%S.%f")[:-3]
                date_str = now_dt.strftime("%Y-%m-%d")
                reports = decision["worker_reports"]
                violators = [r for r in reports if r["violations"]]
                to_log = violators[:3] if violators else reports[:1]
                logged_any = False
                for rep in reversed(to_log):
                    has_v = len(rep["violations"]) > 0
                    status_txt = (
                        ", ".join(rep["violations"])
                        if has_v
                        else "Compliant (Full PPE)"
                    )
                    if not deduplicator.should_log("SINGLE", rep["worker_id"], status_txt):
                        continue
                    has_fall_v = FALL_VIOLATION_LABEL in rep["violations"]
                    action_txt = (
                        "Emergency Fall Alert Triggered"
                        if has_fall_v
                        else ("Audio Hooter Triggered" if has_v else "Logged")
                    )
                    StateManager.add_incident_log(
                        {
                            "timestamp": now_str,
                            "date": date_str,
                            "worker_id": f"#{rep['worker_id']}",
                            "zone": "Live Feed",
                            "status": status_txt,
                            "is_violation": has_v,
                            "confidence": rep.get("conf", 0.90),
                            "action": action_txt,
                        }
                    )
                    logged_any = True
                if logged_any:
                    incident_table_placeholder.markdown(
                        _render_incident_table_html(StateManager.get_incident_logs()),
                        unsafe_allow_html=True,
                    )

    finally:
        release_video_source(cap, temp_path)
        release_runtime_memory(is_gpu=hw.is_gpu)
