"""Unit tests for Phase 11 observability calibration and risk-coverage diagnostics."""

from __future__ import annotations

from clairlet.research.p11_calibration import (
    FieldCalibrationRecord,
    Phase11CalibrationParams,
    compute_auroc,
    evaluate_calibrated,
    fit_phase11_calibration,
)


def test_auroc_exact_and_ties() -> None:
    assert compute_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert compute_auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert compute_auroc([0, 1], [0.5, 0.5]) == 0.5
    assert compute_auroc([0, 0], [0.1, 0.2]) is None


def test_fit_phase11_calibration_improves_missingness_f1_and_brier() -> None:
    # Synthetic calibration set where model assigns modest p_abs (~0.32) to true absences
    # and very low p_abs (~0.04) to true present fields, and is overconfident in raw probs.
    records: list[FieldCalibrationRecord] = []
    for i in range(60):
        records.append(
            FieldCalibrationRecord(
                doc_id=f"d{i}",
                field_name="f_pres",
                field_type="text",
                source_dataset="forge",
                expected_obs=0,
                obs_logits=(3.0, -0.5, -2.0),
                value_correct_if_present=(i % 5 != 0),
                value_prob_if_present=0.95 if (i % 5 != 0) else 0.70,
            )
        )
    for i in range(20):
        records.append(
            FieldCalibrationRecord(
                doc_id=f"a{i}",
                field_name="f_abs",
                field_type="text",
                source_dataset="hard_neg",
                expected_obs=1,
                obs_logits=(1.1, 0.5, -2.5),  # argmax is present, but p_abs ~0.35
                value_correct_if_present=False,
                value_prob_if_present=0.35,
            )
        )
    for i in range(6):
        records.append(
            FieldCalibrationRecord(
                doc_id=f"m{i}",
                field_name="f_amb",
                field_type="date",
                source_dataset="hard_neg",
                expected_obs=2,
                obs_logits=(0.9, -1.5, 0.6),
                value_correct_if_present=False,
                value_prob_if_present=0.40,
            )
        )

    raw_eval = evaluate_calibrated(records, Phase11CalibrationParams())
    params = fit_phase11_calibration(records)
    cal_eval = evaluate_calibrated(records, params)

    assert raw_eval["missingness"]["f1"] == 0.0
    assert cal_eval["missingness"]["f1"] >= 0.90
    assert cal_eval["accuracy"] > raw_eval["accuracy"]
    assert cal_eval["calibration"]["calibrated_brier"] <= raw_eval["calibration"]["raw_brier"]
    # Risk-coverage selective accuracy at 50% coverage should beat or equal 100% coverage
    pts = {p["target_coverage"]: p["selective_accuracy"] for p in cal_eval["risk_coverage_calibrated"]["points"]}
    assert pts[0.5] >= pts[1.0]
