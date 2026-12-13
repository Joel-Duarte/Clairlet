"""Phase 8 post-training probability calibration and selective coverage evaluation (pure NumPy/Python)."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from clairlet.evaluation.metrics import (
    compute_auroc,
    compute_brier_and_ece,
    compute_nll,
    constant_confidence_baseline,
    selective_accuracy_curve,
)

FEATURE_NAMES: tuple[str, ...] = (
    "logit_field_mean_prob",
    "logit_field_min_prob",
    "logit_doc_mean_prob",
    "is_null_or_missing",
    "strict_json_ok",
    "conf_matched",
)
TARGET_COVERAGES: tuple[float, ...] = (1.0, 0.95, 0.90, 0.85, 0.80, 0.70)


def _clip_prob(p: float, eps: float = 1e-6) -> float:
    return min(1.0 - eps, max(eps, float(p)))


def _logit(p: float, eps: float = 1e-6) -> float:
    c = _clip_prob(p, eps=eps)
    return math.log(c / (1.0 - c))


def _sigmoid_arr(z: np.ndarray) -> np.ndarray:
    clipped = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def extract_calibration_features(rows: Sequence[dict[str, Any]]) -> np.ndarray:
    """Build deterministic design matrix for per-field calibration rows."""
    feats = np.zeros((len(rows), len(FEATURE_NAMES)), dtype=np.float64)
    for i, r in enumerate(rows):
        pred_status = str(r.get("pred_status", "present")).lower()
        is_null = 1.0 if pred_status in {"explicit_null", "missing", "empty"} else 0.0
        feats[i, 0] = _logit(float(r.get("field_mean_prob", 0.5)))
        feats[i, 1] = _logit(float(r.get("field_min_prob", 0.5)))
        feats[i, 2] = _logit(float(r.get("doc_mean_prob", 0.5)))
        feats[i, 3] = is_null
        feats[i, 4] = 1.0 if bool(r.get("strict_json_ok", False)) else 0.0
        feats[i, 5] = 1.0 if bool(r.get("conf_matched", False)) else 0.0
    return feats


def _outcomes(rows: Sequence[dict[str, Any]]) -> list[int]:
    return [1 if bool(r.get("correct", False)) else 0 for r in rows]


def fit_temperature_scaling(probs: Sequence[float], labels: Sequence[int]) -> dict[str, Any]:
    """Optimize scalar temperature T > 0 on logit(p) / T minimizing NLL."""
    if not probs or len(probs) != len(labels):
        raise ValueError("probs and labels must be non-empty and aligned.")
    logits = np.array([_logit(p) for p in probs], dtype=np.float64)
    y = np.array([1.0 if int(v) else 0.0 for v in labels], dtype=np.float64)

    def _nll(temp: float) -> float:
        p_t = np.clip(_sigmoid_arr(logits / temp), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p_t) + (1.0 - y) * np.log(1.0 - p_t)))

    nll_before = _nll(1.0)
    grid = np.geomspace(0.1, 10.0, num=99)
    losses = [_nll(float(t)) for t in grid]
    best_idx = int(np.argmin(losses))
    lo = float(grid[max(0, best_idx - 1)])
    hi = float(grid[min(len(grid) - 1, best_idx + 1)])

    # Golden-section refinement over [lo, hi]
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - inv_phi * (hi - lo)
    d = lo + inv_phi * (hi - lo)
    fc, fd = _nll(c), _nll(d)
    for _ in range(32):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - inv_phi * (hi - lo)
            fc = _nll(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + inv_phi * (hi - lo)
            fd = _nll(d)

    best_t = 0.5 * (lo + hi)
    nll_after = _nll(best_t)
    if nll_before <= nll_after:
        best_t = 1.0
        nll_after = nll_before

    return {
        "temperature": round(float(best_t), 6),
        "nll_before": round(nll_before, 6),
        "nll_after": round(nll_after, 6),
    }


def apply_temperature_scaling(probs: Sequence[float], temperature: float) -> list[float]:
    t = max(1e-3, float(temperature))
    logits = np.array([_logit(p) for p in probs], dtype=np.float64)
    scaled = np.clip(_sigmoid_arr(logits / t), 1e-6, 1.0 - 1e-6)
    return [round(float(x), 6) for x in scaled]


def fit_platt_logistic_calibrator(
    rows: Sequence[dict[str, Any]],
    *,
    l2_reg: float = 1.0,
    max_iter: int = 35,
    tol: float = 1e-7,
) -> dict[str, Any]:
    """Fit L2-regularized Newton-Raphson logistic calibrator on per-field confidence features."""
    if not rows:
        raise ValueError("Cannot fit Platt calibrator on empty rows.")
    x_raw = extract_calibration_features(rows)
    y = np.array(_outcomes(rows), dtype=np.float64)
    n, d = x_raw.shape

    mean = x_raw.mean(axis=0)
    std = np.maximum(x_raw.std(axis=0), 1e-6)
    x_std = (x_raw - mean) / std
    design = np.concatenate([np.ones((n, 1), dtype=np.float64), x_std], axis=1)

    p0 = float(np.clip(y.mean(), 1e-5, 1.0 - 1e-5))
    w = np.zeros(d + 1, dtype=np.float64)
    w[0] = math.log(p0 / (1.0 - p0))

    reg_eye = np.eye(d + 1, dtype=np.float64) * float(l2_reg)
    reg_eye[0, 0] = 0.0  # never regularize intercept

    for _ in range(max_iter):
        probs = _sigmoid_arr(design @ w)
        grad = design.T @ (probs - y) + reg_eye @ w
        weights = np.maximum(probs * (1.0 - probs), 1e-7)
        hess = (design.T * weights) @ design + reg_eye + np.eye(d + 1, dtype=np.float64) * 1e-8
        step = np.linalg.solve(hess, grad)
        w_new = w - step
        if float(np.max(np.abs(step))) < tol:
            w = w_new
            break
        w = w_new

    return {
        "feature_names": list(FEATURE_NAMES),
        "l2_reg": float(l2_reg),
        "mean": [round(float(v), 8) for v in mean],
        "std": [round(float(v), 8) for v in std],
        "weights": [round(float(v), 8) for v in w],
    }


def apply_platt_logistic_calibrator(rows: Sequence[dict[str, Any]], model: dict[str, Any]) -> list[float]:
    if not rows:
        return []
    x_raw = extract_calibration_features(rows)
    mean = np.array(model["mean"], dtype=np.float64)
    std = np.maximum(np.array(model["std"], dtype=np.float64), 1e-6)
    w = np.array(model["weights"], dtype=np.float64)
    x_std = (x_raw - mean) / std
    design = np.concatenate([np.ones((len(rows), 1), dtype=np.float64), x_std], axis=1)
    probs = np.clip(_sigmoid_arr(design @ w), 1e-6, 1.0 - 1e-6)
    return [round(float(p), 6) for p in probs]


def doc_grouped_folds(rows: Sequence[dict[str, Any]], n_folds: int = 5) -> list[tuple[list[int], list[int]]]:
    """Create deterministic document-grouped CV folds (zero document_id leakage across folds)."""
    doc_ids = sorted({str(r.get("document_id") or r.get("record_id")) for r in rows})
    k_eff = max(2, min(int(n_folds), len(doc_ids)))
    doc_to_fold = {did: idx % k_eff for idx, did in enumerate(doc_ids)}
    folds: list[tuple[list[int], list[int]]] = []
    for f in range(k_eff):
        tr_idx = [i for i, r in enumerate(rows) if doc_to_fold[str(r.get("document_id") or r.get("record_id"))] != f]
        va_idx = [i for i, r in enumerate(rows) if doc_to_fold[str(r.get("document_id") or r.get("record_id"))] == f]
        if tr_idx and va_idx:
            folds.append((tr_idx, va_idx))
    return folds


def select_platt_l2_doc_cv(
    rows: Sequence[dict[str, Any]],
    *,
    candidates: Sequence[float] = (0.1, 1.0, 5.0, 20.0),
    n_folds: int = 5,
) -> dict[str, Any]:
    """Select Platt L2 regularization via document-grouped CV minimizing out-of-fold NLL."""
    folds = doc_grouped_folds(rows, n_folds=n_folds)
    cv_scores: dict[str, float | None] = {}
    best_l2 = float(candidates[0])
    best_nll = float("inf")

    for l2 in candidates:
        oof_probs: list[float] = []
        oof_y: list[int] = []
        for tr_idx, va_idx in folds:
            tr_rows = [rows[i] for i in tr_idx]
            va_rows = [rows[i] for i in va_idx]
            sub_model = fit_platt_logistic_calibrator(tr_rows, l2_reg=float(l2))
            oof_probs.extend(apply_platt_logistic_calibrator(va_rows, sub_model))
            oof_y.extend(_outcomes(va_rows))
        nll = compute_nll(oof_probs, oof_y)
        cv_scores[str(l2)] = nll
        if nll is not None and nll < best_nll:
            best_nll = nll
            best_l2 = float(l2)

    final_model = fit_platt_logistic_calibrator(rows, l2_reg=best_l2)
    final_model["cv_nll_by_l2"] = cv_scores
    final_model["best_cv_nll"] = best_nll if math.isfinite(best_nll) else None
    return final_model


def selective_coverage_curve(
    probs: Sequence[float],
    outcomes: Sequence[int],
    coverages: Sequence[float] = TARGET_COVERAGES,
) -> list[dict[str, float]]:
    """Compute selective accuracy at target coverage operating points sorted by descending confidence."""
    n = len(probs)
    if n == 0 or n != len(outcomes):
        return []
    ranked = sorted(zip(probs, outcomes, strict=True), key=lambda x: x[0], reverse=True)
    out: list[dict[str, float]] = []
    for cov in coverages:
        k = max(1, min(n, int(round(cov * n))))
        top_k = ranked[:k]
        acc = sum(y for _p, y in top_k) / k
        thresh = float(top_k[-1][0])
        out.append(
            {
                "target_coverage": round(float(cov), 2),
                "actual_coverage": round(k / n, 4),
                "threshold": round(thresh, 6),
                "count": float(k),
                "accuracy": round(acc, 4),
            }
        )
    return out


def _score_prob_vector(probs: list[float], outcomes: list[int]) -> dict[str, Any]:
    brier, ece = compute_brier_and_ece(probs, outcomes, n_bins=10)
    return {
        "nll": compute_nll(probs, outcomes),
        "brier": brier,
        "ece": ece,
        "auroc": compute_auroc(probs, outcomes),
        "selective_coverage": selective_coverage_curve(probs, outcomes),
        "selective_thresholds": selective_accuracy_curve(probs, outcomes),
    }


def evaluate_calibration_suite(
    cal_rows: Sequence[dict[str, Any]],
    eval_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Fit calibration strictly on cal_rows and score constant baseline, raw, temp-scaled, and Platt on eval_rows."""
    cal_y = _outcomes(cal_rows)
    eval_y = _outcomes(eval_rows)
    cal_raw = [float(r.get("field_mean_prob", 0.5)) for r in cal_rows]
    eval_raw = [float(r.get("field_mean_prob", 0.5)) for r in eval_rows]

    temp_fit = fit_temperature_scaling(cal_raw, cal_y)
    eval_temp = apply_temperature_scaling(eval_raw, temp_fit["temperature"])

    platt_model = select_platt_l2_doc_cv(cal_rows)
    eval_platt = apply_platt_logistic_calibrator(eval_rows, platt_model)

    const_base = constant_confidence_baseline(cal_y, eval_y)

    return {
        "counts": {
            "calibration_fields": len(cal_rows),
            "calibration_accuracy": round(sum(cal_y) / max(1, len(cal_y)), 4),
            "eval_fields": len(eval_rows),
            "eval_accuracy": round(sum(eval_y) / max(1, len(eval_y)), 4),
        },
        "temperature_fit": temp_fit,
        "platt_model": platt_model,
        "constant_confidence_baseline": const_base,
        "eval_methods": {
            "raw_field_prob": _score_prob_vector(eval_raw, eval_y),
            "temperature_scaled": _score_prob_vector(eval_temp, eval_y),
            "platt_logistic": _score_prob_vector(eval_platt, eval_y),
        },
    }
