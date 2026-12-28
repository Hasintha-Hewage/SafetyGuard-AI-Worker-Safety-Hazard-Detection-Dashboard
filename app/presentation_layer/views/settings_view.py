"""
Settings View (Presentation Layer)
Styled to match the Stitch UI design system with clean bordered cards,
monospace telemetry badges, and Google Material Symbols:
1. PPE Detection Classes (Toggle On / Off for Safety Helmet, Safety Vest, Gloves, Face Mask)
2. YOLO Confidence Score Threshold (Synchronized Slider + Number Input)
3. Decision Layer PPE Severity Weights (Synchronized Slider + Number Input)
4. Audit Log Storage (Save toggle + CSV / SQL selector)
5. UI Theme & Color Customization (Presets + Live Color Pickers)
"""

import streamlit as st
from app.config.defaults import (
    DEVICE_PREFERENCES,
    DISPLAY_WIDTH_OPTIONS,
    INFERENCE_IMAGE_SIZES,
    PPE_REGISTRY,
    THEME_PRESETS,
)
from app.config.state_manager import StateManager
from app.data_layer.audit_store import AUDIT_BACKENDS, validate_audit_dir
from app.presentation_layer.components import synced_slider_and_number
from app.presentation_layer.theme import _clean_html, render_section_header


def render_settings_view() -> None:
    """Render the Stitch-styled Settings & Configuration page."""
    top_left, top_right = st.columns([4, 1])
    with top_left:
        render_section_header(
            icon_name="settings",
            title="System Settings & Decision Layer Configuration",
            subtitle="Configure AI Inference Confidence, PPE Detection Classes, Weighted Severity Matrix, and UI Theme Colors.",
        )
    with top_right:
        if st.button(
            "Reset All to Defaults",
            icon=":material/restart_alt:",
            use_container_width=True,
        ):
            StateManager.reset_to_defaults()
            st.rerun()

    # ---------------------------------------------------------
    # SECTION 1: DETECTION CLASSES TOGGLE BUTTONS (PPE + FALL)
    # ---------------------------------------------------------
    with st.container(border=True):
        render_section_header(
            icon_name="verified_user",
            title="1. PPE & Hazard Detection Classes (Toggle On / Off)",
            subtitle="Enable or disable PPE classes (YOLOv8) and Worker Fall Detection (YOLO26s-Pose + BiLSTM). All items default to Active.",
        )

        enabled_classes = StateManager.get_enabled_classes()
        fall_enabled = StateManager.is_fall_detection_enabled()
        cols = st.columns(len(PPE_REGISTRY) + 1)

        for idx, (key, rule) in enumerate(PPE_REGISTRY.items()):
            with cols[idx]:
                with st.container(border=True):
                    current_state = enabled_classes.get(key, rule.default_enabled)
                    status_icon = "check_circle" if current_state else "cancel"
                    status_text = "Active" if current_state else "Disabled"
                    badge_color = "#2563EB" if current_state else "#64748B"
                    badge_bg = (
                        "rgba(37,99,235,0.12)"
                        if current_state
                        else "rgba(148,163,184,0.14)"
                    )

                    st.markdown(
                        _clean_html(f"""
                        <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:6px; margin-bottom:8px;">
                            <div style="display:flex; align-items:center; gap:7px;">
                                <span class="material-symbols-rounded" style="font-size:19px; color:#4F46E5;">{rule.icon}</span>
                                <span style="font-weight:700; font-size:13px;">{rule.label}</span>
                            </div>
                            <span style="display:inline-flex; align-items:center; gap:3px; padding:2px 6px; border-radius:9999px; font-family:'JetBrains Mono',monospace; font-size:10px; font-weight:700; background:{badge_bg}; color:{badge_color};">
                                <span class="material-symbols-rounded" style="font-size:12px;">{status_icon}</span> {status_text}
                            </span>
                        </div>
                        """),
                        unsafe_allow_html=True,
                    )

                    toggle_key = f"toggle_ppe_{key}"
                    new_state = st.toggle(
                        f"Enable {rule.label}",
                        value=current_state,
                        key=toggle_key,
                        help=rule.description,
                    )
                    if new_state != current_state:
                        StateManager.set_class_enabled(key, new_state)
                        st.rerun()

        # 5th Toggle Card: Fall Detection (BiLSTM + YOLO26s-Pose), default ON
        with cols[len(PPE_REGISTRY)]:
            with st.container(border=True):
                f_icon = "check_circle" if fall_enabled else "cancel"
                f_text = "Active" if fall_enabled else "Disabled"
                f_color = "#DC2626" if fall_enabled else "#64748B"
                f_bg = (
                    "rgba(220,38,38,0.12)"
                    if fall_enabled
                    else "rgba(148,163,184,0.14)"
                )

                st.markdown(
                    _clean_html(f"""
                    <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:6px; margin-bottom:8px;">
                        <div style="display:flex; align-items:center; gap:7px;">
                            <span class="material-symbols-rounded" style="font-size:19px; color:#DC2626;">falling</span>
                            <span style="font-weight:700; font-size:13px;">Fall Detection</span>
                        </div>
                        <span style="display:inline-flex; align-items:center; gap:3px; padding:2px 6px; border-radius:9999px; font-family:'JetBrains Mono',monospace; font-size:10px; font-weight:700; background:{f_bg}; color:{f_color};">
                            <span class="material-symbols-rounded" style="font-size:12px;">{f_icon}</span> {f_text}
                        </span>
                    </div>
                    """),
                    unsafe_allow_html=True,
                )

                new_fall_state = st.toggle(
                    "Enable Fall Detection",
                    value=fall_enabled,
                    key="toggle_fall_detection",
                    help="Detects worker falls over 24-frame skeleton sequences (YOLO26s-Pose + Enhanced BiLSTM). Disabled skips Pose/BiLSTM completely.",
                )
                if new_fall_state != fall_enabled:
                    StateManager.set_fall_detection_enabled(new_fall_state)
                    st.rerun()

    # ---------------------------------------------------------
    # SECTION 2: CONFIDENCE SCORE (SLIDER + NUMBER FIELD)
    # ---------------------------------------------------------
    with st.container(border=True):
        render_section_header(
            icon_name="tune",
            title="2. YOLO Confidence Score Threshold",
            subtitle="Adjust the minimum confidence score required for object detections using either the slider or the number field.",
        )

        synced_slider_and_number(
            label="YOLO Confidence Score",
            key_prefix="conf",
            current_value=StateManager.get_confidence(),
            min_value=0.05,
            max_value=0.95,
            step=0.05,
            on_update=StateManager.set_confidence,
            help_text="Minimum probability threshold (0.05 - 0.95) for YOLO bounding box detections.",
        )

    # ---------------------------------------------------------
    # SECTION 3: PPE SEVERITY WEIGHTS (SLIDER + NUMBER FIELD)
    # ---------------------------------------------------------
    with st.container(border=True):
        render_section_header(
            icon_name="balance",
            title="3. Decision Layer PPE Severity Weights",
            subtitle="Adjust the penalty weight assigned when each PPE item is missing. Disabled classes are excluded from scoring.",
        )

        weights = StateManager.get_weights()
        enabled_classes = StateManager.get_enabled_classes()

        for key, rule in PPE_REGISTRY.items():
            is_enabled = enabled_classes.get(key, True)
            label_suffix = "" if is_enabled else " (Disabled)"
            synced_slider_and_number(
                label=f"{rule.label} Weight ({rule.violation_label}){label_suffix}",
                key_prefix=f"weight_{key}",
                current_value=weights.get(key, rule.default_weight),
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                on_update=lambda val, k=key: StateManager.set_weight(k, val),
                help_text=rule.description,
                disabled=not is_enabled,
            )

        fall_on = StateManager.is_fall_detection_enabled()
        fall_suffix = "" if fall_on else " (Disabled)"
        synced_slider_and_number(
            label=f"Fall Detection Weight (Worker Fall Detected){fall_suffix}",
            key_prefix="fall_weight",
            current_value=StateManager.get_fall_weight(),
            min_value=0.0,
            max_value=1.0,
            step=0.05,
            on_update=StateManager.set_fall_weight,
            help_text="Severity weight applied when a worker fall is confirmed (always escalates to HIGH ALERT).",
            disabled=not fall_on,
        )

        if fall_on:
            fc1, fc2 = st.columns(2)
            with fc1:
                synced_slider_and_number(
                    label="Fall Detection Probability Threshold",
                    key_prefix="fall_thresh",
                    current_value=StateManager.get_fall_threshold(),
                    min_value=0.40,
                    max_value=0.95,
                    step=0.05,
                    on_update=StateManager.set_fall_threshold,
                    help_text="BiLSTM fall probability required to flag a fall window (default 0.70).",
                )
            with fc2:
                def _on_fall_windows() -> None:
                    StateManager.set_fall_confirm_windows(st.session_state["fall_confirm_win"])

                st.slider(
                    "Fall Confirmation Windows",
                    min_value=1,
                    max_value=8,
                    value=StateManager.get_fall_confirm_windows(),
                    step=1,
                    key="fall_confirm_win",
                    on_change=_on_fall_windows,
                    help="Consecutive 24-frame sequence windows above threshold required to trigger an emergency fall alert.",
                )

        active_weight_sum = sum(
            weights.get(k, r.default_weight)
            for k, r in PPE_REGISTRY.items()
            if enabled_classes.get(k, True)
        )
        thresholds = StateManager.get_thresholds()
        st.info(
            f"**Total Active Weight Sum:** `{active_weight_sum:.2f}` — "
            f"Alert Thresholds: HIGH `≥ {thresholds['HIGH']:.2f}`, "
            f"MEDIUM `≥ {thresholds['MEDIUM']:.2f}`, "
            f"LOW `≥ {thresholds['LOW']:.2f}`",
            icon=":material/analytics:",
        )

        st.markdown("##### Alert Escalation Thresholds & False-Positive Suppression")

        def _on_high_thr() -> None:
            h = float(st.session_state["logic_thr_high"])
            StateManager.set_threshold("HIGH", h)
            if StateManager.get_thresholds()["MEDIUM"] > h:
                StateManager.set_threshold("MEDIUM", h)
            if StateManager.get_thresholds()["LOW"] > StateManager.get_thresholds()["MEDIUM"]:
                StateManager.set_threshold("LOW", StateManager.get_thresholds()["MEDIUM"])

        def _on_med_thr() -> None:
            m = min(float(st.session_state["logic_thr_med"]), StateManager.get_thresholds()["HIGH"])
            StateManager.set_threshold("MEDIUM", m)
            if StateManager.get_thresholds()["LOW"] > m:
                StateManager.set_threshold("LOW", m)

        def _on_low_thr() -> None:
            lo = min(float(st.session_state["logic_thr_low"]), StateManager.get_thresholds()["MEDIUM"])
            StateManager.set_threshold("LOW", lo)

        t1, t2, t3 = st.columns(3)
        with t1:
            st.number_input(
                "HIGH Alert Threshold",
                min_value=0.10,
                max_value=1.00,
                value=float(thresholds.get("HIGH", 0.60)),
                step=0.05,
                format="%.2f",
                key="logic_thr_high",
                on_change=_on_high_thr,
            )
        with t2:
            st.number_input(
                "MEDIUM Alert Threshold",
                min_value=0.05,
                max_value=1.00,
                value=float(thresholds.get("MEDIUM", 0.30)),
                step=0.05,
                format="%.2f",
                key="logic_thr_med",
                on_change=_on_med_thr,
            )
        with t3:
            st.number_input(
                "LOW Alert Threshold",
                min_value=0.01,
                max_value=1.00,
                value=float(thresholds.get("LOW", 0.10)),
                step=0.05,
                format="%.2f",
                key="logic_thr_low",
                on_change=_on_low_thr,
            )

        def _on_confirm_frames() -> None:
            StateManager.set_violation_confirm_frames(st.session_state["logic_confirm_frames"])

        def _on_min_height() -> None:
            StateManager.set_min_person_height_px(st.session_state["logic_min_height"])

        def _on_cooldown() -> None:
            StateManager.set_alert_cooldown_seconds(st.session_state["logic_cooldown"])

        def _on_filter_bg() -> None:
            StateManager.set_filter_unassociated_boxes(st.session_state["logic_filter_bg"])

        lc1, lc2, lc3 = st.columns(3)
        with lc1:
            st.slider(
                "Violation Confirmation (Frames)",
                min_value=1,
                max_value=10,
                value=StateManager.get_violation_confirm_frames(),
                step=1,
                key="logic_confirm_frames",
                on_change=_on_confirm_frames,
                help="Consecutive frames a PPE item must stay missing before raising an alert (eliminates 1-frame flickers).",
            )
        with lc2:
            st.slider(
                "Min Worker Height (px)",
                min_value=0,
                max_value=120,
                value=StateManager.get_min_person_height_px(),
                step=5,
                key="logic_min_height",
                on_change=_on_min_height,
                help="Ignore tiny background person false positives shorter than this height.",
            )
        with lc3:
            st.slider(
                "Incident Log Cooldown (sec)",
                min_value=0.0,
                max_value=30.0,
                value=StateManager.get_alert_cooldown_seconds(),
                step=1.0,
                key="logic_cooldown",
                on_change=_on_cooldown,
                help="Minimum seconds before logging the same worker's unchanged status again.",
            )

        st.toggle(
            "Filter floating background false positives & redundant head boxes",
            value=StateManager.get_filter_unassociated_boxes(),
            key="logic_filter_bg",
            on_change=_on_filter_bg,
            help="Drops PPE/body detections not inside a confirmed worker box and hides redundant 'head' labels when a helmet is worn.",
        )

    # ---------------------------------------------------------
    # SECTION 4: PERFORMANCE & HARDWARE ACCELERATION
    # ---------------------------------------------------------
    with st.container(border=True):
        render_section_header(
            icon_name="bolt",
            title="4. Performance & Hardware Acceleration",
            subtitle="Auto-uses GPU (CUDA / MPS) when available and gracefully falls back to tuned CPU & RAM defaults on general-use machines.",
        )

        hw = StateManager.get_hardware_profile()
        vram_note = f" • {hw.vram_gb:.1f} GB VRAM" if hw.vram_gb else ""
        mem_note = " (Low-RAM mode active)" if hw.low_memory_mode else ""
        st.info(
            f"**Active Compute Profile:** `{hw.runtime_label}`{vram_note} — "
            f"**Host RAM:** `{hw.ram_available_gb:.1f} GB` free / `{hw.ram_total_gb:.1f} GB` total{mem_note}",
            icon=":material/memory:",
        )

        def _on_device_change() -> None:
            StateManager.set_device_preference(st.session_state["perf_device_pref"])

        def _on_fp16_toggle() -> None:
            StateManager.set_use_fp16(st.session_state["perf_use_fp16"])

        def _on_imgsz_change() -> None:
            StateManager.set_inference_imgsz(st.session_state["perf_imgsz"])

        def _on_stride_change() -> None:
            StateManager.set_inference_stride(st.session_state["perf_stride"])

        def _on_display_width_change() -> None:
            StateManager.set_display_max_width(st.session_state["perf_display_width"])

        p1, p2 = st.columns(2)
        with p1:
            current_pref = StateManager.get_device_preference()
            st.selectbox(
                "Compute Device",
                options=DEVICE_PREFERENCES,
                index=DEVICE_PREFERENCES.index(current_pref),
                key="perf_device_pref",
                on_change=_on_device_change,
                help="Auto picks GPU (CUDA/MPS) if available, otherwise CPU with tuned threads.",
            )
            if current_pref == "GPU (CUDA)" and not hw.is_gpu:
                st.warning(
                    "No CUDA-enabled GPU was detected by PyTorch; falling back to CPU automatically.",
                    icon=":material/info:",
                )

            current_imgsz = StateManager.get_inference_imgsz()
            st.selectbox(
                "Inference Resolution (imgsz)",
                options=INFERENCE_IMAGE_SIZES,
                index=INFERENCE_IMAGE_SIZES.index(current_imgsz),
                format_func=lambda s: {
                    416: "416 px (Fastest — Low-RAM / CPU)",
                    512: "512 px (Balanced — CPU Recommended)",
                    640: "640 px (Full Accuracy — GPU Recommended)",
                }.get(s, f"{s} px"),
                key="perf_imgsz",
                on_change=_on_imgsz_change,
            )

        with p2:
            st.toggle(
                "FP16 Half-Precision (CUDA GPU only)",
                value=StateManager.get_use_fp16(),
                key="perf_use_fp16",
                on_change=_on_fp16_toggle,
                disabled=not hw.supports_fp16,
                help="Cuts GPU memory usage and increases throughput on CUDA GPUs. Automatically off on CPU.",
            )

            stride_options = [1, 2, 3, 4, 5]
            current_stride = StateManager.get_inference_stride()
            st.selectbox(
                "Inference Stride (Frame Skip)",
                options=stride_options,
                index=stride_options.index(current_stride),
                format_func=lambda n: (
                    "1 — Every frame (GPU / highest responsiveness)"
                    if n == 1
                    else f"{n} — Infer every {n} frames (reuse smooth overlays)"
                ),
                key="perf_stride",
                on_change=_on_stride_change,
            )

            current_disp = StateManager.get_display_max_width()
            st.selectbox(
                "Display Frame Max Width",
                options=DISPLAY_WIDTH_OPTIONS,
                index=DISPLAY_WIDTH_OPTIONS.index(current_disp),
                format_func=lambda w: "Original resolution" if w == 0 else f"{w} px (faster browser render)",
                key="perf_display_width",
                on_change=_on_display_width_change,
                help="Downscales frames only before browser JPEG encoding; YOLO still sees the configured inference resolution.",
            )

    # ---------------------------------------------------------
    # SECTION 5: AUDIT LOG PERSISTENCE (SAVE TOGGLE + BACKEND)
    # ---------------------------------------------------------
    with st.container(border=True):
        render_section_header(
            icon_name="save",
            title="5. Audit Log Storage",
            subtitle="Save every incident to disk so the Audit Log survives restarts. Choose CSV or SQL (SQLite).",
        )

        def _on_save_toggle() -> None:
            StateManager.set_audit_save_enabled(st.session_state["toggle_audit_save"])

        def _on_backend_change() -> None:
            StateManager.set_audit_backend(st.session_state["sel_audit_backend"])

        def _on_dir_change() -> None:
            StateManager.set_audit_dir(st.session_state["txt_audit_dir"])
            # Show the resolved absolute path back in the field
            st.session_state["txt_audit_dir"] = StateManager.get_audit_dir()

        st.toggle(
            "Save audit log",
            value=StateManager.is_audit_save_enabled(),
            key="toggle_audit_save",
            on_change=_on_save_toggle,
            help="When on, each detected incident is written to the selected storage.",
        )

        if StateManager.is_audit_save_enabled():
            backends = list(AUDIT_BACKENDS.keys())
            st.selectbox(
                "Storage format",
                options=backends,
                index=backends.index(StateManager.get_audit_backend()),
                key="sel_audit_backend",
                on_change=_on_backend_change,
            )
            st.text_input(
                "Save folder",
                value=StateManager.get_audit_dir(),
                key="txt_audit_dir",
                on_change=_on_dir_change,
                help="Full absolute path, e.g. D:\\AuditLogs. The folder is created if it "
                "doesn't exist. Press Enter to apply.",
            )
            dir_error = validate_audit_dir(StateManager.get_audit_dir())
            if dir_error:
                st.error(
                    f"Folder is not writable, incidents will not be saved: {dir_error}",
                    icon=":material/folder_off:",
                )
            store = StateManager.current_audit_store()
            st.caption(f"Saving to `{store.location}`")
            if StateManager.get_audit_error():
                st.error(
                    f"Could not save audit log: {StateManager.get_audit_error()}",
                    icon=":material/error:",
                )
        else:
            st.caption("Saving is off — the Audit Log only keeps this session's events in memory.")

    # ---------------------------------------------------------
    # SECTION 6: UI THEME COLORS
    # ---------------------------------------------------------
    with st.container(border=True):
        render_section_header(
            icon_name="palette",
            title="6. UI Theme & Color Customization",
            subtitle="Select a modern theme preset or customize individual surface, sidebar, and accent colors.",
        )

        preset_names = list(THEME_PRESETS.keys())
        current_preset = st.session_state.get("theme_preset", preset_names[0])
        preset_idx = (
            preset_names.index(current_preset) if current_preset in preset_names else 0
        )

        def _on_preset_change() -> None:
            chosen = st.session_state["theme_preset_selector"]
            st.session_state["theme_preset"] = chosen
            st.session_state["theme_colors"] = dict(THEME_PRESETS[chosen])

        st.selectbox(
            "Theme Color Preset",
            options=preset_names,
            index=preset_idx,
            key="theme_preset_selector",
            on_change=_on_preset_change,
        )

        theme_colors = StateManager.get_theme_colors()
        row1_c1, row1_c2, row1_c3 = st.columns(3)
        with row1_c1:
            new_primary = st.color_picker(
                "Primary Brand",
                value=theme_colors.get("primary_color", "#4F46E5"),
            )
        with row1_c2:
            new_sidebar = st.color_picker(
                "Sidebar BG",
                value=theme_colors.get("sidebar_bg_color", "#FFFFFF"),
            )
        with row1_c3:
            new_bg = st.color_picker(
                "Canvas BG",
                value=theme_colors.get("background_color", "#F8FAFC"),
            )

        row2_c1, row2_c2, row2_c3 = st.columns(3)
        with row2_c1:
            new_sec_bg = st.color_picker(
                "Card Surface",
                value=theme_colors.get("secondary_bg_color", "#FFFFFF"),
            )
        with row2_c2:
            new_text = st.color_picker(
                "Typography",
                value=theme_colors.get("text_color", "#0F172A"),
            )
        with row2_c3:
            new_accent = st.color_picker(
                "Metric Accent",
                value=theme_colors.get("accent_color", "#4F46E5"),
            )

        updated_colors = {
            "primary_color": new_primary,
            "sidebar_bg_color": new_sidebar,
            "background_color": new_bg,
            "secondary_bg_color": new_sec_bg,
            "text_color": new_text,
            "accent_color": new_accent,
        }

        if updated_colors != theme_colors:
            st.session_state["theme_colors"] = updated_colors
            st.rerun()
