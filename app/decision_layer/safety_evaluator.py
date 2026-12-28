"""
Decision Layer (Safety Evaluator & Weighted Severity Scoring)
Associates detected PPE items with each detected worker and computes weighted risk scores,
compliance percentages, and class counts using dynamic weights, enabled PPE classes, and alert thresholds.
"""

import time
from typing import Any, Dict, List, Optional, Tuple
from app.config.defaults import (
    ALERT_STYLES,
    DEFAULT_FALL_WEIGHT,
    DEFAULT_THRESHOLDS,
    FALL_VIOLATION_LABEL,
    PPE_REGISTRY,
    hex_to_bgr,
)


def is_inside_person(person_box: List[float], item_box: List[float]) -> bool:
    """
    Check if the center of a detected PPE/body item lies within a person's bounding box,
    allowing an 8% upward tolerance above `py1` so hardhats sitting at the top edge of
    a worker's box are properly credited.
    """
    px1, py1, px2, py2 = person_box
    top_pad = max(0.0, (py2 - py1) * 0.08)
    ix1, iy1, ix2, iy2 = item_box
    center_x = (ix1 + ix2) / 2
    center_y = (iy1 + iy2) / 2
    return (px1 <= center_x <= px2) and ((py1 - top_pad) <= center_y <= py2)


def _best_person_index(persons: List[Dict[str, Any]], item_box: List[float]) -> Optional[int]:
    """
    Pick the single person an item belongs to. The item's center must lie inside the
    person box; when several qualify, prefer the largest share of the item's area inside
    the person, then the smallest (tightest) person box.
    """
    ix1, iy1, ix2, iy2 = item_box
    item_area = max((ix2 - ix1) * (iy2 - iy1), 1e-6)
    best_idx: Optional[int] = None
    best_key = None
    for i, person in enumerate(persons):
        p_box = person["bbox"]
        if not is_inside_person(p_box, item_box):
            continue
        px1, py1, px2, py2 = p_box
        iw = max(0.0, min(ix2, px2) - max(ix1, px1))
        ih = max(0.0, min(iy2, py2) - max(iy1, py1))
        key = (-(iw * ih) / item_area, (px2 - px1) * (py2 - py1))
        if best_key is None or key < best_key:
            best_key, best_idx = key, i
    return best_idx


def evaluate_frame_safety(
    detections: List[Dict[str, Any]],
    weights: Optional[Dict[str, float]] = None,
    enabled_ppe: Optional[Dict[str, bool]] = None,
    thresholds: Optional[Dict[str, float]] = None,
    fall_result: Optional[Dict[str, Any]] = None,
    fall_weight: float = DEFAULT_FALL_WEIGHT,
) -> Dict[str, Any]:
    """
    Evaluate frame safety across all detected workers using extensible PPE rules
    and optional BiLSTM fall detection results.
    """
    active_weights = {
        key: (weights.get(key, rule.default_weight) if weights else rule.default_weight)
        for key, rule in PPE_REGISTRY.items()
    }
    active_enabled = {
        key: (enabled_ppe.get(key, rule.default_enabled) if enabled_ppe else rule.default_enabled)
        for key, rule in PPE_REGISTRY.items()
    }
    active_thresholds = thresholds if thresholds is not None else DEFAULT_THRESHOLDS

    # Tolerate missing keys and mis-ordered values (HIGH >= MEDIUM >= LOW).
    high = active_thresholds.get("HIGH", DEFAULT_THRESHOLDS["HIGH"])
    medium = min(active_thresholds.get("MEDIUM", DEFAULT_THRESHOLDS["MEDIUM"]), high)
    low = min(active_thresholds.get("LOW", DEFAULT_THRESHOLDS["LOW"]), medium)

    persons = [d for d in detections if d["class_id"] == 0]
    other_items = [d for d in detections if d["class_id"] != 0]

    # Assign every item to exactly one person so overlapping workers don't share PPE.
    items_by_person: Dict[int, List[Dict[str, Any]]] = {i: [] for i in range(len(persons))}
    for item in other_items:
        best = _best_person_index(persons, item["bbox"])
        if best is not None:
            items_by_person[best].append(item)

    # Count detected PPE instances by registry key for the BBox Filter bar
    ppe_counts: Dict[str, int] = {key: 0 for key in PPE_REGISTRY}
    for item in other_items:
        cid = item["class_id"]
        for key, rule in PPE_REGISTRY.items():
            if cid in rule.required_class_ids:
                ppe_counts[key] += 1

    worker_reports = []
    frame_max_score = 0.0
    total_violations: List[str] = []
    compliant_count = 0
    violating_count = 0

    for idx, person in enumerate(persons):
        p_box = person["bbox"]
        p_conf = person["conf"]

        # Keep the highest confidence per class
        detected_classes: Dict[int, float] = {}
        for item in items_by_person[idx]:
            cid = item["class_id"]
            if item["conf"] > detected_classes.get(cid, -1.0):
                detected_classes[cid] = item["conf"]

        worker_score = 0.0
        violations: List[str] = []
        violation_penalties: Dict[str, float] = {}

        # Evaluate each registered PPE rule dynamically
        for key, rule in PPE_REGISTRY.items():
            if not active_enabled.get(key, True):
                continue

            weight = active_weights.get(key, rule.default_weight)
            has_required_ppe = any(
                cls_id in detected_classes for cls_id in rule.required_class_ids
            )

            if not has_required_ppe:
                if rule.require_exposed_part:
                    if (
                        rule.exposed_body_class_id is not None
                        and rule.exposed_body_class_id in detected_classes
                    ):
                        conf = detected_classes[rule.exposed_body_class_id]
                        penalty = conf * weight
                        worker_score += penalty
                        violations.append(rule.violation_label)
                        violation_penalties[rule.violation_label] = penalty
                else:
                    if rule.exposed_body_class_id is not None:
                        conf = detected_classes.get(rule.exposed_body_class_id, p_conf)
                    else:
                        conf = p_conf
                    penalty = conf * weight
                    worker_score += penalty
                    violations.append(rule.violation_label)
                    violation_penalties[rule.violation_label] = penalty

        worker_score = round(worker_score, 3)
        frame_max_score = max(frame_max_score, worker_score)
        total_violations.extend(violations)

        if violations:
            violating_count += 1
        else:
            compliant_count += 1

        worker_reports.append(
            {
                # Stable tracker ID when available, else per-frame index
                "worker_id": person.get("track_id") or idx + 1,
                "bbox": p_box,
                "conf": round(p_conf, 2),
                "violations": violations,
                "violation_penalties": violation_penalties,
                "severity_score": worker_score,
            }
        )

    # Merge confirmed BiLSTM fall alerts into worker reports & frame severity
    fall_detected = bool(fall_result and fall_result.get("enabled") and fall_result.get("fall_detected"))
    if fall_detected and fall_result is not None:
        confirmed_falls = [pf for pf in fall_result.get("person_falls", []) if pf.get("is_fall")]
        for pf in confirmed_falls:
            f_prob = float(pf.get("fall_prob", fall_result.get("max_fall_prob", 0.90)))
            f_penalty = round(max(f_prob * float(fall_weight), high), 3)
            f_box = pf.get("bbox")

            # Match to the overlapping PPE person box if detected; otherwise create a fall report
            best_rep = None
            best_iou = 0.0
            if f_box and worker_reports:
                for rep in worker_reports:
                    rb = rep.get("bbox")
                    if not rb:
                        continue
                    ix1 = max(f_box[0], rb[0])
                    iy1 = max(f_box[1], rb[1])
                    ix2 = min(f_box[2], rb[2])
                    iy2 = min(f_box[3], rb[3])
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    if inter <= 0.0:
                        continue
                    a1 = max((f_box[2] - f_box[0]) * (f_box[3] - f_box[1]), 1e-6)
                    a2 = max((rb[2] - rb[0]) * (rb[3] - rb[1]), 1e-6)
                    iou = inter / (a1 + a2 - inter)
                    if iou > best_iou:
                        best_iou = iou
                        best_rep = rep

            if best_rep is not None and best_iou >= 0.15:
                was_compliant = len(best_rep["violations"]) == 0
                if FALL_VIOLATION_LABEL not in best_rep["violations"]:
                    best_rep["violations"].insert(0, FALL_VIOLATION_LABEL)
                    best_rep["violation_penalties"][FALL_VIOLATION_LABEL] = f_penalty
                    best_rep["severity_score"] = round(
                        min(1.0, best_rep["severity_score"] + f_penalty), 3
                    )
                    if was_compliant:
                        compliant_count = max(0, compliant_count - 1)
                        violating_count += 1
            else:
                worker_reports.append(
                    {
                        "worker_id": f"P{pf.get('pose_id', 1)}",
                        "bbox": f_box,
                        "conf": round(f_prob, 2),
                        "violations": [FALL_VIOLATION_LABEL],
                        "violation_penalties": {FALL_VIOLATION_LABEL: f_penalty},
                        "severity_score": min(1.0, f_penalty),
                    }
                )
                violating_count += 1

            frame_max_score = max(frame_max_score, min(1.0, f_penalty))
            total_violations.append(FALL_VIOLATION_LABEL)

    if frame_max_score >= high:
        level = "HIGH"
    elif frame_max_score >= medium:
        level = "MEDIUM"
    elif frame_max_score >= low:
        level = "LOW"
    else:
        level = "SAFE"
    alert_level = ALERT_STYLES[level]["label"]
    color = hex_to_bgr(ALERT_STYLES[level]["hex"])  # BGR for OpenCV drawing

    total_workers = len(worker_reports)
    compliance_pct = (
        round((compliant_count / total_workers) * 100.0, 1)
        if total_workers > 0
        else 100.0
    )

    return {
        "worker_count": total_workers,
        "compliant_count": compliant_count,
        "violating_count": violating_count,
        "compliance_pct": compliance_pct,
        "ppe_counts": ppe_counts,
        "max_severity_score": round(frame_max_score, 3),
        "alert_level": alert_level,
        "alert_color": color,
        "violations_summary": list(set(total_violations)),
        "worker_reports": worker_reports,
        "fall_detected": fall_detected,
        "fall_prob": float(fall_result.get("max_fall_prob", 0.0)) if fall_result else 0.0,
        "fall_status": str(fall_result.get("status", "OFF")) if fall_result else "OFF",
        "fall_buffer": int(fall_result.get("buffer_frames", 0)) if fall_result else 0,
        "fall_seq_length": int(fall_result.get("seq_length", 24)) if fall_result else 24,
    }


def aggregate_multi_camera_decisions(
    decisions_by_cam: Dict[str, Dict[str, Any]],
    thresholds: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Aggregate per-camera Decision Layer outputs into a single site-wide safety
    summary across all active CCTV cameras.
    """
    active_thresholds = thresholds if thresholds is not None else DEFAULT_THRESHOLDS
    high = active_thresholds.get("HIGH", DEFAULT_THRESHOLDS["HIGH"])
    medium = min(active_thresholds.get("MEDIUM", DEFAULT_THRESHOLDS["MEDIUM"]), high)
    low = min(active_thresholds.get("LOW", DEFAULT_THRESHOLDS["LOW"]), medium)

    total_workers = 0
    compliant_count = 0
    violating_count = 0
    ppe_counts: Dict[str, int] = {key: 0 for key in PPE_REGISTRY}
    max_score = 0.0
    highest_risk_cam: Optional[str] = None
    violations_set = set()
    fall_detected_any = False
    fall_cameras = 0

    for cam_id, dec in decisions_by_cam.items():
        total_workers += int(dec.get("worker_count", 0))
        compliant_count += int(dec.get("compliant_count", 0))
        violating_count += int(dec.get("violating_count", 0))
        if dec.get("fall_detected"):
            fall_detected_any = True
            fall_cameras += 1
        for key in PPE_REGISTRY:
            ppe_counts[key] += int(dec.get("ppe_counts", {}).get(key, 0))
        score = float(dec.get("max_severity_score", 0.0))
        if score > max_score or (highest_risk_cam is None and score >= max_score):
            max_score = score
            highest_risk_cam = cam_id
        violations_set.update(dec.get("violations_summary", []))

    if max_score >= high:
        level = "HIGH"
    elif max_score >= medium:
        level = "MEDIUM"
    elif max_score >= low:
        level = "LOW"
    else:
        level = "SAFE"

    compliance_pct = (
        round((compliant_count / total_workers) * 100.0, 1)
        if total_workers > 0
        else 100.0
    )

    return {
        "active_camera_count": len(decisions_by_cam),
        "worker_count": total_workers,
        "compliant_count": compliant_count,
        "violating_count": violating_count,
        "compliance_pct": compliance_pct,
        "ppe_counts": ppe_counts,
        "max_severity_score": round(max_score, 3),
        "highest_risk_camera": highest_risk_cam,
        "alert_level": ALERT_STYLES[level]["label"],
        "alert_color": hex_to_bgr(ALERT_STYLES[level]["hex"]),
        "violations_summary": sorted(violations_set),
        "fall_detected": fall_detected_any,
        "fall_camera_count": fall_cameras,
    }


class TemporalSafetyFilter:
    """
    Suppresses single-frame PPE false alarms by requiring each missing-PPE
    violation on a tracked worker to persist for `confirm_frames` consecutive
    inference frames before contributing to severity scores and alerts.
    """

    def __init__(self, confirm_frames: int = 3, stale_after: int = 30) -> None:
        self.confirm_frames = max(1, int(confirm_frames))
        self.stale_after = max(5, int(stale_after))
        self._frame_num = 0
        # worker_id -> {violation_label: consecutive_frame_count}
        self._streaks: Dict[Any, Dict[str, int]] = {}
        self._last_seen: Dict[Any, int] = {}

    def apply(
        self,
        decision: Dict[str, Any],
        thresholds: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Return a temporally confirmed decision dict (pass-through when confirm_frames <= 1)."""
        if self.confirm_frames <= 1:
            return decision

        self._frame_num += 1
        active_thresholds = thresholds if thresholds is not None else DEFAULT_THRESHOLDS
        high = active_thresholds.get("HIGH", DEFAULT_THRESHOLDS["HIGH"])
        medium = min(active_thresholds.get("MEDIUM", DEFAULT_THRESHOLDS["MEDIUM"]), high)
        low = min(active_thresholds.get("LOW", DEFAULT_THRESHOLDS["LOW"]), medium)

        confirmed_reports: List[Dict[str, Any]] = []
        total_violations: List[str] = []
        compliant_count = 0
        violating_count = 0
        frame_max_score = 0.0

        seen_now = set()
        for rep in decision.get("worker_reports", []):
            wid = rep["worker_id"]
            seen_now.add(wid)
            self._last_seen[wid] = self._frame_num

            raw_viols = set(rep.get("violations", []))
            penalties = rep.get("violation_penalties", {})
            worker_streaks = self._streaks.setdefault(wid, {})

            # Reset streaks for any PPE items now detected; increment for currently missing items
            for v_label in list(worker_streaks.keys()):
                if v_label not in raw_viols:
                    del worker_streaks[v_label]
            for v_label in raw_viols:
                worker_streaks[v_label] = worker_streaks.get(v_label, 0) + 1

            confirmed_viols = [
                v_label for v_label in rep.get("violations", [])
                if v_label == FALL_VIOLATION_LABEL
                or worker_streaks.get(v_label, 0) >= self.confirm_frames
            ]

            if confirmed_viols:
                if penalties:
                    score = min(1.0, sum(penalties.get(v, 0.0) for v in confirmed_viols))
                else:
                    # Fallback if penalties dict wasn't populated
                    ratio = len(confirmed_viols) / max(len(raw_viols), 1)
                    score = float(rep.get("severity_score", 0.0)) * ratio
                score = round(score, 3)
                violating_count += 1
            else:
                score = 0.0
                compliant_count += 1

            frame_max_score = max(frame_max_score, score)
            total_violations.extend(confirmed_viols)
            confirmed_reports.append(
                {
                    "worker_id": wid,
                    "conf": rep.get("conf", 0.0),
                    "violations": confirmed_viols,
                    "violation_penalties": penalties,
                    "severity_score": score,
                }
            )

        # Clean up stale worker tracks so memory never grows on long streams
        for wid in list(self._last_seen.keys()):
            if wid not in seen_now and (self._frame_num - self._last_seen[wid]) > self.stale_after:
                self._last_seen.pop(wid, None)
                self._streaks.pop(wid, None)

        if frame_max_score >= high:
            level = "HIGH"
        elif frame_max_score >= medium:
            level = "MEDIUM"
        elif frame_max_score >= low:
            level = "LOW"
        else:
            level = "SAFE"

        total_workers = len(confirmed_reports)
        compliance_pct = (
            round((compliant_count / total_workers) * 100.0, 1)
            if total_workers > 0
            else 100.0
        )

        out = dict(decision)
        out.update(
            {
                "worker_count": total_workers,
                "compliant_count": compliant_count,
                "violating_count": violating_count,
                "compliance_pct": compliance_pct,
                "max_severity_score": frame_max_score,
                "alert_level": ALERT_STYLES[level]["label"],
                "alert_color": hex_to_bgr(ALERT_STYLES[level]["hex"]),
                "violations_summary": list(set(total_violations)),
                "worker_reports": confirmed_reports,
            }
        )
        return out


class IncidentDeduplicator:
    """
    Prevents Audit Log spam by enforcing a per-(camera, worker) cooldown while
    still immediately logging whenever a worker's violation status changes.
    """

    def __init__(self, cooldown_seconds: float = 5.0) -> None:
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        # (camera_id, worker_id) -> (last_status_str, last_monotonic_time)
        self._history: Dict[Tuple[str, Any], Tuple[str, float]] = {}

    def should_log(
        self,
        camera_id: str,
        worker_id: Any,
        status: str,
        now: Optional[float] = None,
    ) -> bool:
        t_now = time.monotonic() if now is None else float(now)
        key = (str(camera_id), worker_id)
        prev = self._history.get(key)
        if prev is None:
            self._history[key] = (status, t_now)
            return True
        prev_status, prev_t = prev
        if status != prev_status or (t_now - prev_t) >= self.cooldown_seconds:
            self._history[key] = (status, t_now)
            return True
        return False
