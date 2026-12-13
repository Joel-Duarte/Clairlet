"""Phase 11 observability threshold tuning, Platt calibration, and risk-coverage diagnostics.

All calibration parameters (temperature, absent/ambiguous thresholds, Platt slope/intercept)
must be fit exclusively on the dedicated `p11_calibration` partition and evaluated untouched
on `p11_fresh_confirmation` or historical regression splits.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from clairlet.preparation.system1_targets import ObservabilityClass


@dataclass(frozen=True)
class FieldCalibrationRecord:
    """Minimal sufficient statistics for one supported field to calibrate and evaluate observability."""

    doc_id: str
    field_name: str
    field_type: str
    source_dataset: str
    expected_obs: int  # 0=present, 1=absent, 2=ambiguous
    obs_logits: tuple[float, float, float]
    value_correct_if_present: bool
    value_prob_if_present: float


@dataclass(frozen=True)
class Phase11CalibrationParams:
    """Fitted post-hoc calibration parameters (fit on p11_calibration ONLY)."""

    obs_temperature: float = 1.0
    absent_threshold: float = 0.50
    ambiguous_threshold: float = 0.50
    platt_a: float = 1.0
    platt_b: float = 0.0
    fit_split: str = "p11_calibration"
    fit_n_fields: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Phase11CalibrationParams:
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


def _softmax3(logits: tuple[float, float, float], temperature: float = 1.0) -> tuple[float, float, float]:
    t = max(0.05, float(temperature))
    scaled = [x / t for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    s = sum(exps) or 1.0
    return (exps[0] / s, exps[1] / s, exps[2] / s)


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _logit(p: float) -> float:
    p_c = min(1.0 - 1e-6, max(1e-6, float(p)))
    return math.log(p_c / (1.0 - p_c))


def predict_obs_and_correct(
    rec: FieldCalibrationRecord,
    params: Phase11CalibrationParams,
) -> tuple[int, tuple[float, float, float], bool, float, float]:
    """Return (pred_obs, cal_obs_probs, is_correct, raw_p_correct, cal_p_correct)."""
    p_obs, p_abs, p_amb = _softmax3(rec.obs_logits, params.obs_temperature)
    if p_abs >= params.absent_threshold and p_abs >= p_amb:
        pred_obs = int(ObservabilityClass.ABSENT)
    elif p_amb >= params.ambiguous_threshold and p_amb > p_abs:
        pred_obs = int(ObservabilityClass.AMBIGUOUS)
    else:
        pred_obs = int(max(range(3), key=lambda i: (p_obs, p_abs, p_amb)[i]))

    if pred_obs == int(ObservabilityClass.ABSENT):
        # Shift logit by absent_threshold so threshold boundary maps cleanly to 0.50 (identity when th=0.50)
        raw_p = _sigmoid(_logit(p_abs) - _logit(params.absent_threshold))
        correct = rec.expected_obs == int(ObservabilityClass.ABSENT)
    elif pred_obs == int(ObservabilityClass.AMBIGUOUS):
        raw_p = _sigmoid(_logit(p_amb) - _logit(params.ambiguous_threshold))
        correct = rec.expected_obs == int(ObservabilityClass.AMBIGUOUS)
    else:
        raw_p = p_obs * max(0.0, min(1.0, rec.value_prob_if_present))
        correct = (rec.expected_obs == int(ObservabilityClass.OBSERVED)) and rec.value_correct_if_present

    cal_p = _sigmoid(params.platt_a * _logit(raw_p) + params.platt_b)
    return pred_obs, (p_obs, p_abs, p_amb), correct, raw_p, cal_p


def compute_auroc(labels: list[int], scores: list[float]) -> float | None:
    """Exact rank-based AUROC (handles ties via average rank)."""
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    paired = sorted(zip(scores, labels, strict=True), key=lambda x: x[0])
    rank_sum_pos = 0.0
    i = 0
    n = len(paired)
    while i < n:
        j = i
        while j + 1 < n and paired[j + 1][0] == paired[i][0]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0  # 1-indexed
        for k in range(i, j + 1):
            if paired[k][1] == 1:
                rank_sum_pos += avg_rank
        i = j + 1
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return round(u / (n_pos * n_neg), 6)


def compute_ece(labels: list[int], probs: list[float], n_bins: int = 10) -> float:
    if not labels:
        return 0.0
    n = len(labels)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        if not idxs:
            continue
        acc = sum(labels[i] for i in idxs) / len(idxs)
        conf = sum(probs[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(acc - conf)
    return round(ece, 6)


def compute_risk_coverage(
    correct_flags: list[int],
    confidences: list[float],
    coverages: tuple[float, ...] = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.00),
) -> dict[str, Any]:
    """Compute selective accuracy, selective risk, and Area Under Risk-Coverage curve (AURC)."""
    n = len(correct_flags)
    if n == 0:
        return {"aurc": 0.0, "points": []}
    order = sorted(range(n), key=lambda i: confidences[i], reverse=True)
    cum_correct = 0
    risks: list[float] = []
    for k, idx in enumerate(order, start=1):
        cum_correct += correct_flags[idx]
        risks.append(1.0 - (cum_correct / k))
    aurc = sum(risks) / n

    points: list[dict[str, float | int]] = []
    for cov in coverages:
        k = max(1, min(n, int(round(cov * n))))
        sel_acc = 1.0 - risks[k - 1]
        points.append(
            {
                "target_coverage": cov,
                "actual_coverage": round(k / n, 4),
                "n_covered": k,
                "selective_accuracy": round(sel_acc, 4),
                "selective_risk": round(risks[k - 1], 4),
            }
        )
    return {"aurc": round(aurc, 6), "points": points}


def fit_phase11_calibration(
    records: list[FieldCalibrationRecord],
    *,
    fit_split: str = "p11_calibration",
    miss_f1_weight: float = 0.30,
) -> Phase11CalibrationParams:
    """Fit temperature scaling, absent/ambiguous thresholds, and Platt calibration on p11_calibration."""
    if not records:
        return Phase11CalibrationParams(fit_split=fit_split, fit_n_fields=0)

    # 1. Fit observability temperature minimizing multiclass NLL
    best_t = 1.0
    best_nll = float("inf")
    for t_int in range(40, 305, 5):
        t = t_int / 100.0
        nll = 0.0
        for r in records:
            probs = _softmax3(r.obs_logits, t)
            nll -= math.log(max(1e-9, probs[r.expected_obs]))
        if nll < best_nll:
            best_nll = nll
            best_t = t

    # 2. Grid-search absent_threshold and ambiguous_threshold on temperature-scaled probs
    # Objective balances exact field accuracy AND missingness F1 without letting accuracy regress badly
    base_metrics = evaluate_calibrated(
        records,
        Phase11CalibrationParams(
            obs_temperature=best_t,
            absent_threshold=0.50,
            ambiguous_threshold=0.50,
            fit_split=fit_split,
            fit_n_fields=len(records),
        ),
    )
    best_score = -1.0
    best_abs_th = 0.50
    best_amb_th = 0.50
    base_acc = base_metrics["accuracy"]

    for abs_i in range(10, 86, 2):
        abs_th = abs_i / 100.0
        for amb_i in range(15, 86, 5):
            amb_th = amb_i / 100.0
            cand_p = Phase11CalibrationParams(
                obs_temperature=best_t,
                absent_threshold=abs_th,
                ambiguous_threshold=amb_th,
                fit_split=fit_split,
                fit_n_fields=len(records),
            )
            m = evaluate_calibrated(records, cand_p)
            # Do not allow overall accuracy to drop more than 0.5pp below unthresholded baseline
            if m["accuracy"] < base_acc - 0.005:
                continue
            score = m["accuracy"] + miss_f1_weight * m["missingness"]["f1"]
            if score > best_score:
                best_score = score
                best_abs_th = abs_th
                best_amb_th = amb_th

    # 3. Fit Platt scaling (a, b) on logit(raw_p_correct) -> y_correct via coordinate descent (L2 regularized)
    prelim = Phase11CalibrationParams(
        obs_temperature=best_t,
        absent_threshold=best_abs_th,
        ambiguous_threshold=best_amb_th,
        fit_split=fit_split,
        fit_n_fields=len(records),
    )
    xs: list[float] = []
    ys: list[int] = []
    for r in records:
        _, _, ok, raw_p, _ = predict_obs_and_correct(r, prelim)
        xs.append(_logit(raw_p))
        ys.append(1 if ok else 0)

    # 3. Fit Platt scaling (a, b) via damped 2D Newton-Raphson minimizing L2-regularized log-loss
    a, b = 1.0, 0.0
    reg = 1e-3
    n = float(max(1, len(xs)))
    for _ in range(40):
        g_a = g_b = 0.0
        h_aa = h_ab = h_bb = 0.0
        for x, y in zip(xs, ys, strict=True):
            p = _sigmoid(a * x + b)
            diff = p - y
            w = max(1e-6, p * (1.0 - p))
            g_a += diff * x
            g_b += diff
            h_aa += w * x * x
            h_ab += w * x
            h_bb += w
        g_a = g_a / n + reg * (a - 1.0)
        g_b = g_b / n + reg * b
        h_aa = h_aa / n + reg
        h_ab = h_ab / n
        h_bb = h_bb / n + reg
        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < 1e-12:
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (-h_ab * g_a + h_aa * g_b) / det
        a = max(0.05, min(5.0, a - da))
        b = max(-5.0, min(5.0, b - db))
        if abs(da) + abs(db) < 1e-6:
            break

    return Phase11CalibrationParams(
        obs_temperature=round(best_t, 4),
        absent_threshold=round(best_abs_th, 4),
        ambiguous_threshold=round(best_amb_th, 4),
        platt_a=round(a, 6),
        platt_b=round(b, 6),
        fit_split=fit_split,
        fit_n_fields=len(records),
    )


def evaluate_calibrated(
    records: list[FieldCalibrationRecord],
    params: Phase11CalibrationParams,
) -> dict[str, Any]:
    """Compute full accuracy, missingness/ambiguity F1, 3x3 confusion matrix, Brier, ECE, AUROC, and risk-coverage."""
    names = ["present", "absent", "ambiguous"]
    conf_mat: dict[str, dict[str, int]] = {g: {p: 0 for p in names} for g in names}

    n_total = len(records)
    n_correct = 0
    correct_flags: list[int] = []
    raw_probs: list[float] = []
    cal_probs: list[float] = []
    abs_labels: list[int] = []
    abs_scores: list[float] = []

    for r in records:
        pred_obs, (_, p_abs, _), ok, raw_p, cal_p = predict_obs_and_correct(r, params)
        conf_mat[names[r.expected_obs]][names[pred_obs]] += 1
        n_correct += int(ok)
        correct_flags.append(1 if ok else 0)
        raw_probs.append(raw_p)
        cal_probs.append(cal_p)
        abs_labels.append(1 if r.expected_obs == int(ObservabilityClass.ABSENT) else 0)
        abs_scores.append(p_abs)

    # Missingness metrics (absent = positive)
    tp = conf_mat["absent"]["absent"]
    fp = conf_mat["present"]["absent"] + conf_mat["ambiguous"]["absent"]
    fn = conf_mat["absent"]["present"] + conf_mat["absent"]["ambiguous"]
    tn = n_total - tp - fp - fn
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # Ambiguity metrics (ambiguous = positive)
    amb_tp = conf_mat["ambiguous"]["ambiguous"]
    amb_fp = conf_mat["present"]["ambiguous"] + conf_mat["absent"]["ambiguous"]
    amb_fn = conf_mat["ambiguous"]["present"] + conf_mat["ambiguous"]["absent"]
    amb_prec = amb_tp / max(1, amb_tp + amb_fp)
    amb_rec = amb_tp / max(1, amb_tp + amb_fn)
    amb_f1 = (2 * amb_prec * amb_rec / (amb_prec + amb_rec)) if (amb_prec + amb_rec) > 0 else 0.0

    raw_brier = sum((p - y) ** 2 for p, y in zip(raw_probs, correct_flags, strict=True)) / max(1, n_total)
    cal_brier = sum((p - y) ** 2 for p, y in zip(cal_probs, correct_flags, strict=True)) / max(1, n_total)

    return {
        "n_fields": n_total,
        "n_correct": n_correct,
        "accuracy": round(n_correct / max(1, n_total), 6),
        "confusion_matrix_3x3": conf_mat,
        "missingness": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
            "auroc": compute_auroc(abs_labels, abs_scores),
        },
        "ambiguity": {
            "tp": amb_tp,
            "fp": amb_fp,
            "fn": amb_fn,
            "precision": round(amb_prec, 6),
            "recall": round(amb_rec, 6),
            "f1": round(amb_f1, 6),
        },
        "calibration": {
            "raw_brier": round(raw_brier, 6),
            "calibrated_brier": round(cal_brier, 6),
            "raw_ece": compute_ece(correct_flags, raw_probs),
            "calibrated_ece": compute_ece(correct_flags, cal_probs),
            "correctness_auroc_raw": compute_auroc(correct_flags, raw_probs),
            "correctness_auroc_calibrated": compute_auroc(correct_flags, cal_probs),
        },
        "risk_coverage_raw": compute_risk_coverage(correct_flags, raw_probs),
        "risk_coverage_calibrated": compute_risk_coverage(correct_flags, cal_probs),
        "params": params.to_dict(),
    }
