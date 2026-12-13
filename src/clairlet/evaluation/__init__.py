"""Evaluation suite for extraction accuracy, calibration, grounding, and resource profiling."""

from clairlet.evaluation.metrics import (
    EvaluationReport,
    compute_brier_and_ece,
    evaluate_teacher_runs,
    selective_accuracy_curve,
)

__all__ = [
    "EvaluationReport",
    "compute_brier_and_ece",
    "evaluate_teacher_runs",
    "selective_accuracy_curve",
]
