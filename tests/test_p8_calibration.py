"""Unit tests for Phase 8 calibration and selective coverage evaluation."""

from __future__ import annotations

import random

from clairlet.research.p8_calibration import (
    doc_grouped_folds,
    evaluate_calibration_suite,
    fit_temperature_scaling,
)


def _make_synthetic_rows(n_docs: int, fields_per_doc: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    for d in range(n_docs):
        doc_acc_bias = rng.uniform(-0.8, 0.8)
        strict_ok = rng.random() > 0.1
        for f in range(fields_per_doc):
            signal = doc_acc_bias + rng.gauss(0.0, 0.9)
            if not strict_ok:
                signal -= 1.5
            # Overconfident raw probability intentionally stretched toward extremes
            raw_p = 1.0 / (1.0 + pow(2.718281828, -(signal * 2.5 + 0.8)))
            true_p = 1.0 / (1.0 + pow(2.718281828, -signal))
            correct = rng.random() < true_p
            rows.append(
                {
                    "record_id": f"rec_{d}",
                    "document_id": f"doc_{d}",
                    "field_name": f"f_{f}",
                    "pred_status": "explicit_null" if f == 0 and rng.random() < 0.2 else "present",
                    "correct": correct,
                    "strict_json_ok": strict_ok,
                    "conf_matched": strict_ok,
                    "field_mean_prob": raw_p,
                    "field_min_prob": max(1e-4, raw_p * rng.uniform(0.6, 0.98)),
                    "doc_mean_prob": min(0.999, max(1e-4, raw_p * rng.uniform(0.9, 1.05))),
                }
            )
    return rows


def test_temperature_scaling_reduces_nll():
    rows = _make_synthetic_rows(50, 4, seed=101)
    probs = [r["field_mean_prob"] for r in rows]
    labels = [1 if r["correct"] else 0 for r in rows]
    fit = fit_temperature_scaling(probs, labels)
    assert fit["temperature"] > 1.0
    assert fit["nll_after"] < fit["nll_before"]


def test_doc_grouped_folds_disjoint_and_platt_beats_constant_baseline():
    cal_rows = _make_synthetic_rows(60, 5, seed=202)
    eval_rows = _make_synthetic_rows(80, 5, seed=303)

    folds = doc_grouped_folds(cal_rows, n_folds=5)
    assert len(folds) == 5
    for tr_idx, va_idx in folds:
        tr_docs = {cal_rows[i]["document_id"] for i in tr_idx}
        va_docs = {cal_rows[i]["document_id"] for i in va_idx}
        assert not (tr_docs & va_docs)

    suite = evaluate_calibration_suite(cal_rows, eval_rows)
    const_base = suite["constant_confidence_baseline"]
    platt = suite["eval_methods"]["platt_logistic"]
    assert platt["auroc"] is not None and platt["auroc"] > 0.75
    assert platt["nll"] < const_base["nll"]
    assert platt["brier"] < const_base["brier"]

    # Selective accuracy should increase or stay higher at stricter coverage vs 100% coverage
    cov_map = {row["target_coverage"]: row["accuracy"] for row in platt["selective_coverage"]}
    assert cov_map[0.7] > cov_map[1.0]
