"""Per-finger & per-joint error diagnosis and Turkish corrective feedback generator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from modules.angle_analysis import JOINT_NAMES_TR
from modules.hand_tracking import FINGER_NAMES_TR
from modules.similarity import SimilarityReport


@dataclass
class JointWarningDetail:
    """Detailed anatomical warning for a specific joint/orientation error."""

    finger: str
    finger_tr: str
    joint_index: int
    joint_name_tr: str
    ref_angle_deg: float
    user_angle_deg: float
    error_deg: float
    severity: str       # "error" | "warn"
    instruction_tr: str

    def format_warning_line(self) -> str:
        if self.finger == "wrist":
            return f"⚠ {self.joint_name_tr}: {self.instruction_tr}"
        return (
            f"⚠ {self.joint_name_tr} — Hedef: {self.ref_angle_deg:.0f}° | "
            f"Mevcut: {self.user_angle_deg:.0f}° (Fark: {self.error_deg:.0f}°) → {self.instruction_tr}"
        )


@dataclass
class FeedbackOutput:
    """Structured real-time visual and textual coaching feedback."""

    primary_message: str
    warnings: List[str] = field(default_factory=list)
    joint_warnings: List[JointWarningDetail] = field(default_factory=list)
    finger_statuses: Dict[str, str] = field(default_factory=dict)  # "ok" | "warn" | "error"
    finger_scores: Dict[str, float] = field(default_factory=dict)
    error_joints: List[int] = field(default_factory=list)
    is_acceptable: bool = False


class FeedbackGenerator:
    """Translates geometric errors into actionable Turkish joint-level coaching cues."""

    def __init__(
        self,
        angle_warn_deg: float = 16.0,
        angle_error_deg: float = 28.0,
        landmark_error_dist: float = 0.42,
        orientation_error_deg: float = 22.0,
        pass_score_threshold: float = 70.0,
    ) -> None:
        self.angle_warn_deg = angle_warn_deg
        self.angle_error_deg = angle_error_deg
        self.landmark_error_dist = landmark_error_dist
        self.orientation_error_deg = orientation_error_deg
        self.pass_score_threshold = pass_score_threshold

    def generate(self, report: SimilarityReport) -> FeedbackOutput:
        """Analyze a SimilarityReport and return prioritized joint-level corrective guidance."""
        warnings: List[str] = []
        joint_warnings: List[JointWarningDetail] = []
        finger_statuses: Dict[str, str] = {}
        error_joints: List[int] = []

        ang = report.angle_result

        # 1. Check palm facing direction first (critical orientation error)
        if not ang.palm_facing_match:
            msg = "El yönü ters — avuç içinizi referanstaki gibi çevirin."
            warnings.append(msg)
            joint_warnings.append(
                JointWarningDetail(
                    finger="wrist",
                    finger_tr="Bilek / Avuç",
                    joint_index=0,
                    joint_name_tr="Bilek ve Avuç Yönü (#0)",
                    ref_angle_deg=0.0,
                    user_angle_deg=180.0,
                    error_deg=180.0,
                    severity="error",
                    instruction_tr=msg,
                )
            )
            error_joints.append(0)

        # 2. Check overall in-plane wrist/hand roll angle
        if abs(ang.orientation_error_deg) >= self.orientation_error_deg:
            if ang.orientation_error_deg > 0:
                msg = f"Bileğinizi {abs(ang.orientation_error_deg):.0f}° saat yönünün tersine döndürün."
            else:
                msg = f"Bileğinizi {abs(ang.orientation_error_deg):.0f}° saat yönünde döndürün."
            warnings.append(msg)
            joint_warnings.append(
                JointWarningDetail(
                    finger="wrist",
                    finger_tr="Bilek",
                    joint_index=0,
                    joint_name_tr=JOINT_NAMES_TR[0],
                    ref_angle_deg=0.0,
                    user_angle_deg=ang.orientation_error_deg,
                    error_deg=abs(ang.orientation_error_deg),
                    severity="error",
                    instruction_tr=msg,
                )
            )
            if 0 not in error_joints:
                error_joints.append(0)

        # 3. Diagnose each finger & specific offending joint
        finger_issues: List[tuple[float, str, JointWarningDetail]] = []
        for fname in ("thumb", "index", "middle", "ring", "pinky"):
            abs_err = ang.finger_abs_errors.get(fname, 0.0)
            signed_err = ang.finger_signed_errors.get(fname, 0.0)
            lm_dist = report.per_finger_landmark_dist.get(fname, 0.0)
            worst_joint = ang.finger_worst_joint.get(fname, 0)
            worst_ref_a = ang.finger_worst_joint_ref_angle.get(fname, 180.0)
            worst_usr_a = ang.finger_worst_joint_user_angle.get(fname, 180.0)
            worst_err_a = ang.finger_worst_joint_error.get(fname, abs_err)
            joint_name = JOINT_NAMES_TR.get(worst_joint, f"Eklem #{worst_joint}")

            if abs_err >= self.angle_error_deg or lm_dist >= self.landmark_error_dist:
                finger_statuses[fname] = "error"
                if worst_joint not in error_joints:
                    error_joints.append(worst_joint)

                msg = _polish_turkish_finger_msg(fname, signed_err, abs_err >= self.angle_warn_deg)
                detail = JointWarningDetail(
                    finger=fname,
                    finger_tr=FINGER_NAMES_TR[fname],
                    joint_index=worst_joint,
                    joint_name_tr=joint_name,
                    ref_angle_deg=worst_ref_a,
                    user_angle_deg=worst_usr_a,
                    error_deg=worst_err_a,
                    severity="error",
                    instruction_tr=msg,
                )
                finger_issues.append((max(worst_err_a, abs_err, lm_dist * 80.0), msg, detail))

            elif abs_err >= self.angle_warn_deg or lm_dist >= (self.landmark_error_dist * 0.72):
                finger_statuses[fname] = "warn"
                msg = _polish_turkish_finger_msg(fname, signed_err, abs_err >= self.angle_warn_deg)
                detail = JointWarningDetail(
                    finger=fname,
                    finger_tr=FINGER_NAMES_TR[fname],
                    joint_index=worst_joint,
                    joint_name_tr=joint_name,
                    ref_angle_deg=worst_ref_a,
                    user_angle_deg=worst_usr_a,
                    error_deg=worst_err_a,
                    severity="warn",
                    instruction_tr=msg,
                )
                finger_issues.append((max(worst_err_a, abs_err, lm_dist * 60.0) * 0.6, msg, detail))
            else:
                finger_statuses[fname] = "ok"

        finger_issues.sort(key=lambda item: item[0], reverse=True)
        for _, msg, detail in finger_issues[:4]:
            warnings.append(msg)
            joint_warnings.append(detail)

        is_acceptable = (
            report.total_score >= self.pass_score_threshold
            and ang.palm_facing_match
            and not any(s == "error" for s in finger_statuses.values())
        )

        if warnings:
            primary = warnings[0]
        elif report.total_score >= 90.0:
            primary = "Mükemmel! Tüm eklemler referansla yüksek uyumda."
        elif report.total_score >= self.pass_score_threshold:
            primary = "Çok iyi! Küçük ince ayarlarla daha da netleştirebilirsiniz."
        else:
            primary = "Elinizi yarı saydam referans silüetle daha yakından eşleştirin."

        return FeedbackOutput(
            primary_message=primary,
            warnings=warnings,
            joint_warnings=joint_warnings,
            finger_statuses=finger_statuses,
            finger_scores=dict(report.per_finger_combined_scores),
            error_joints=error_joints,
            is_acceptable=is_acceptable,
        )

    @staticmethod
    def no_hand_feedback(reason: str = "El algılanmadı — elinizi kadraja alın.") -> FeedbackOutput:
        """Return neutral feedback when no reliable hand is detected (Section 3 & 12)."""
        return FeedbackOutput(
            primary_message=reason,
            warnings=[reason],
            joint_warnings=[],
            finger_statuses={f: "ok" for f in ("thumb", "index", "middle", "ring", "pinky")},
            finger_scores={f: 0.0 for f in ("thumb", "index", "middle", "ring", "pinky")},
            error_joints=[],
            is_acceptable=False,
        )


def _polish_turkish_finger_msg(finger: str, signed_err: float, is_angle_error: bool) -> str:
    """Return natural Turkish accusative phrasing for finger correction cues."""
    accusative = {
        "thumb": "Başparmağınızı",
        "index": "İşaret parmağınızı",
        "middle": "Orta parmağınızı",
        "ring": "Yüzük parmağınızı",
        "pinky": "Serçe parmağınızı",
    }[finger]

    if is_angle_error:
        if signed_err < 0:
            return f"{accusative} düzleştirin"
        return f"{accusative} biraz daha bükün"
    return f"{accusative} referans konumuna yaklaştırın"
