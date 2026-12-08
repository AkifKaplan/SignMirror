"""Ablation experiment and performance evaluation suite (Section 10)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from modules.contour_analysis import analyze_contours
from modules.image_registration import register_reference
from modules.preprocessing import preprocess_frame
from modules.reference_manager import (
    ReferenceManager,
    ReferenceSign,
    render_template_hand_image,
)
from modules.similarity import ScoreWeights, compute_similarity_report


ABLATION_CONFIGS: Dict[str, ScoreWeights] = {
    "Contour (Hu)": ScoreWeights(landmark=0.0, angle=0.0, iou=0.0, hu=1.0),
    "Landmark (L)": ScoreWeights(landmark=1.0, angle=0.0, iou=0.0, hu=0.0),
    "Landmark + Angle (L+A)": ScoreWeights(landmark=0.54, angle=0.46, iou=0.0, hu=0.0),
    "Landmark + Angle + IoU": ScoreWeights(landmark=0.39, angle=0.33, iou=0.28, hu=0.0),
    "Full Combined (L+A+I+H)": ScoreWeights(landmark=0.35, angle=0.30, iou=0.25, hu=0.10),
}


@dataclass
class EvalSample:
    sign_id: str
    split: str           # "val" or "test"
    is_correct: bool
    error_type: str
    landmarks_px: np.ndarray
    mask: np.ndarray
    contour: np.ndarray | None


def _load_real_samples(dataset_root: Path) -> List[EvalSample]:
    ann_path = dataset_root / "annotations.csv"
    if not ann_path.exists():
        return []

    df = pd.read_csv(ann_path)
    if df.empty:
        return []

    samples: List[EvalSample] = []
    for _, row in df.iterrows():
        img_rel = Path(str(row["image_path"]))
        img_path = dataset_root / img_rel
        lm_path = img_path.with_name(f"{img_path.stem}_landmarks.npy")
        mask_path = img_path.with_name(f"{img_path.stem}_mask.png")
        if not (img_path.exists() and lm_path.exists() and mask_path.exists()):
            continue

        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        lm = np.load(str(lm_path)).astype(np.float32)
        if img is None or mask is None or lm.shape[0] < 21:
            continue

        prep = preprocess_frame(img)
        cf = analyze_contours(prep.gray, mask)
        samples.append(
            EvalSample(
                sign_id=str(row["sign_id"]),
                split=str(row.get("split", "test")),
                is_correct=str(row["label"]).lower() == "correct",
                error_type=str(row.get("error_type", "none")),
                landmarks_px=lm,
                mask=(mask > 0).astype(np.uint8) * 255,
                contour=cf.contour,
            )
        )
    return samples


def _generate_synthetic_eval_samples(
    references: List[ReferenceSign],
    seed: int = 42,
) -> List[EvalSample]:
    """Generate a controlled synthetic validation/test set for pipeline verification.

    Produces scale/translation/minor-jitter positive samples and controlled-error negative
    samples (wrong finger bend, wrong orientation, palm flip) across all reference signs.
    """
    rng = np.random.default_rng(seed)
    samples: List[EvalSample] = []

    for ref in references:
        h, w = ref.image.shape[:2]
        for split, n_each in (("val", 2), ("test", 3)):
            # Positive (correct) samples with camera distance & position variations
            for _ in range(n_each):
                scale = float(rng.uniform(0.75, 1.20))
                rot_deg = float(rng.uniform(-10.0, 10.0))
                tx = float(rng.uniform(-35.0, 35.0))
                ty = float(rng.uniform(-25.0, 25.0))
                lm = _transform_pose(ref.landmarks_px, scale, rot_deg, tx, ty)
                lm += rng.normal(0.0, 2.2, size=lm.shape).astype(np.float32)
                img, mask = render_template_hand_image(lm, (w, h))
                cf = analyze_contours(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), mask)
                samples.append(EvalSample(ref.sign_id, split, True, "none", lm, mask, cf.contour))

            # Negative (incorrect) samples with controlled error types
            error_types = ("wrong_finger", "insufficient_bend", "wrong_orientation")
            for idx in range(n_each):
                etype = error_types[idx % len(error_types)]
                scale = float(rng.uniform(0.80, 1.15))
                tx = float(rng.uniform(-25.0, 25.0))
                ty = float(rng.uniform(-20.0, 20.0))

                if etype == "wrong_orientation":
                    rot_deg = float(rng.choice([-1.0, 1.0]) * rng.uniform(55.0, 85.0))
                    lm = _transform_pose(ref.landmarks_px, scale, rot_deg, tx, ty)
                elif etype == "wrong_finger":
                    lm = _transform_pose(ref.landmarks_px, scale, float(rng.uniform(-6.0, 6.0)), tx, ty)
                    # Perturb two fingers strongly
                    for mcp_idx in (5, 9):
                        mcp = lm[mcp_idx]
                        for offset, factor in ((1, 0.35), (2, 0.65), (3, 0.85)):
                            lm[mcp_idx + offset] = lm[mcp_idx + offset] * (1.0 - factor) + mcp * factor
                            lm[mcp_idx + offset, 0] += 26.0 * factor
                else:
                    lm = _transform_pose(ref.landmarks_px, scale, float(rng.uniform(-8.0, 8.0)), tx, ty)
                    # Partially collapse index + pinky fingers
                    for mcp_idx in (5, 17):
                        mcp = lm[mcp_idx]
                        for offset, factor in ((1, 0.25), (2, 0.50), (3, 0.72)):
                            lm[mcp_idx + offset] = lm[mcp_idx + offset] * (1.0 - factor) + mcp * factor
                            lm[mcp_idx + offset, 1] += 28.0 * factor

                img, mask = render_template_hand_image(lm, (w, h))
                cf = analyze_contours(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), mask)
                samples.append(EvalSample(ref.sign_id, split, False, etype, lm, mask, cf.contour))

    return samples


def _transform_pose(
    landmarks: np.ndarray,
    scale: float,
    rot_deg: float,
    tx: float,
    ty: float,
) -> np.ndarray:
    center = landmarks[0].copy()
    rad = np.radians(rot_deg)
    c, s = float(np.cos(rad)), float(np.sin(rad))
    rot = np.array([[c, -s], [s, c]], dtype=np.float32) * scale
    return ((landmarks - center) @ rot.T + center + np.array([tx, ty], dtype=np.float32)).astype(np.float32)


def _classification_metrics(y_true: List[bool], scores: List[float], threshold: float) -> Dict[str, float]:
    tp = fp = tn = fn = 0
    for truth, sc in zip(y_true, scores):
        pred = sc >= threshold
        if truth and pred:
            tp += 1
        elif not truth and pred:
            fp += 1
        elif not truth and not pred:
            tn += 1
        else:
            fn += 1

    total = max(tp + fp + tn + fn, 1)
    acc = (tp + tn) / total
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-9)
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
    }


def _select_best_threshold(y_val: List[bool], s_val: List[float]) -> float:
    best_thr = 70.0
    best_f1 = -1.0
    for thr in np.linspace(30.0, 95.0, 66):
        m = _classification_metrics(y_val, s_val, float(thr))
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_thr = float(thr)
    return best_thr


def run_ablation_benchmark(
    dataset_root: Path | str,
    results_dir: Path | str,
) -> pd.DataFrame:
    """Run Section 10 ablation comparison, save CSV and Matplotlib figures into results/."""
    dataset_root = Path(dataset_root)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    ref_mgr = ReferenceManager(dataset_root)
    references = ref_mgr.ensure_starter_references()
    ref_map = {r.sign_id: r for r in references}

    samples = _load_real_samples(dataset_root)
    data_source = "real_dataset"
    if not samples:
        samples = _generate_synthetic_eval_samples(references)
        data_source = "synthetic_verification"

    val_samples = [s for s in samples if s.split == "val"]
    test_samples = [s for s in samples if s.split == "test"]
    if not val_samples:
        val_samples = samples[: len(samples) // 2]
        test_samples = samples[len(samples) // 2 :]

    # Precompute base registration & metric values once per sample for fast, fair comparison
    def _evaluate_split(split_samples: List[EvalSample]) -> Tuple[List[Dict[str, float]], List[bool], List[float], List[float]]:
        per_sample_scores: List[Dict[str, float]] = []
        y_true: List[bool] = []
        latencies: List[float] = []
        angle_errors: List[float] = []

        for sample in split_samples:
            ref = ref_map.get(sample.sign_id)
            if ref is None:
                continue
            h, w = ref.image.shape[:2]
            t0 = time.perf_counter()
            reg = register_reference(ref.image, ref.mask, ref.landmarks_px, sample.landmarks_px, (w, h))
            if not reg.success or reg.aligned_landmarks is None:
                continue

            cfg_scores: Dict[str, float] = {}
            mean_ang_err = 0.0
            for cfg_name, weights in ABLATION_CONFIGS.items():
                rep = compute_similarity_report(
                    ref_landmarks=ref.landmarks_px,
                    aligned_ref_landmarks=reg.aligned_landmarks,
                    user_landmarks=sample.landmarks_px,
                    aligned_ref_mask=reg.aligned_mask,
                    user_mask=sample.mask,
                    ref_contour=ref.contour,
                    user_contour=sample.contour,
                    weights=weights,
                )
                cfg_scores[cfg_name] = rep.total_score
                mean_ang_err = rep.angle_result.mean_angle_error

            latencies.append((time.perf_counter() - t0) * 1000.0 / len(ABLATION_CONFIGS))
            angle_errors.append(mean_ang_err)
            per_sample_scores.append(cfg_scores)
            y_true.append(sample.is_correct)
        return per_sample_scores, y_true, latencies, angle_errors

    val_scores, y_val, _, _ = _evaluate_split(val_samples)
    test_scores, y_test, test_latencies, test_angle_errs = _evaluate_split(test_samples)

    rows: List[Dict[str, object]] = []
    best_cm: Tuple[int, int, int, int] = (0, 0, 0, 0)
    mean_latency = float(np.mean(test_latencies)) if test_latencies else 0.0
    effective_fps = 1000.0 / max(mean_latency, 1e-3)
    mean_ang_err = float(np.mean(test_angle_errs)) if test_angle_errs else 0.0

    for cfg_name in ABLATION_CONFIGS:
        s_val = [d[cfg_name] for d in val_scores]
        s_test = [d[cfg_name] for d in test_scores]
        thr = _select_best_threshold(y_val, s_val)
        m = _classification_metrics(y_test, s_test, thr)
        rows.append(
            {
                "method": cfg_name,
                "data_source": data_source,
                "val_threshold": round(thr, 1),
                "accuracy": round(m["accuracy"], 4),
                "precision": round(m["precision"], 4),
                "recall": round(m["recall"], 4),
                "f1": round(m["f1"], 4),
                "tp": int(m["tp"]),
                "fp": int(m["fp"]),
                "tn": int(m["tn"]),
                "fn": int(m["fn"]),
                "latency_ms": round(mean_latency, 2),
                "effective_fps": round(effective_fps, 1),
                "mean_angle_err_deg": round(mean_ang_err, 2),
            }
        )
        if cfg_name == "Full Combined (L+A+I+H)":
            best_cm = (int(m["tp"]), int(m["fp"]), int(m["tn"]), int(m["fn"]))

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(results_dir / "ablation_summary.csv", index=False)

    # Save Matplotlib comparison chart
    _plot_ablation_metrics(summary_df, results_dir / "ablation_metrics.png")
    _plot_confusion_matrix(best_cm, results_dir / "confusion_matrix.png")

    return summary_df


def _plot_ablation_metrics(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=130)
    x = np.arange(len(df))
    width = 0.20

    ax.bar(x - 1.5 * width, df["accuracy"], width, label="Accuracy", color="#2B7A78")
    ax.bar(x - 0.5 * width, df["precision"], width, label="Precision", color="#3AAFA9")
    ax.bar(x + 0.5 * width, df["recall"], width, label="Recall", color="#52B788")
    ax.bar(x + 1.5 * width, df["f1"], width, label="F1-Score", color="#17252A")

    ax.set_xticks(x)
    ax.set_xticklabels(df["method"], rotation=16, ha="right", fontsize=9)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Skor (0–1)")
    ax.set_title("SignMirror Ablasyon Karşılaştırması (Bölüm 10)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_confusion_matrix(cm: Tuple[int, int, int, int], out_path: Path) -> None:
    tp, fp, tn, fn = cm
    mat = np.array([[tn, fp], [fn, tp]], dtype=int)

    fig, ax = plt.subplots(figsize=(4.6, 4.2), dpi=130)
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Hatalı (Tahmin)", "Doğru (Tahmin)"])
    ax.set_yticklabels(["Hatalı (Gerçek)", "Doğru (Gerçek)"])
    ax.set_title("Confusion Matrix — Full Combined")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(mat[i, j]), ha="center", va="center", color="black", fontsize=14, fontweight="bold")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
