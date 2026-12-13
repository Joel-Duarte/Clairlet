"""Tests for deduplication, group-aware splitting, SFT/field-level formatters, and evaluation metrics."""

from clairlet.evaluation import compute_brier_and_ece, evaluate_teacher_runs
from clairlet.generators import generate_batch
from clairlet.preparation import (
    analyze_duplicates,
    assign_splits,
    to_distillation,
    to_field_level,
    to_head_targets,
    to_sft,
)
from clairlet.schemas import SplitName
from clairlet.teachers import MockTeacher


def test_dedup_and_zero_leakage_group_splitting() -> None:
    base = generate_batch(count=20, seed=42)
    # Inject exact duplicate of record 0
    dup = base[0].model_copy(deep=True)
    dup.record_id = "dup_0"
    records = base + [dup]

    report = analyze_duplicates(records)
    assert report.exact_duplicate_records == 1
    assert report.unique_documents == 20

    counts = assign_splits(records)
    assert sum(counts.values()) == len(records)
    # Exact duplicate and original share split_group_id, so they must land in the same split
    assert records[0].split == records[-1].split
    assert all(r.split != SplitName.UNASSIGNED for r in records)


def test_formatters_and_evaluation_metrics() -> None:
    records = generate_batch(count=15, seed=99)
    assign_splits(records)
    teacher = MockTeacher(seed=99, error_rate=0.2)
    for rec in records:
        rec.append_teacher_run(teacher.predict(rec))

    sft_rows = to_sft(records)
    fld_rows = to_field_level(records)
    head_rows = to_head_targets(records)
    dist_rows = to_distillation(records)

    assert len(sft_rows) == 15
    assert len(fld_rows) > 15
    assert len(head_rows) == 15
    assert len(dist_rows) == 15
    assert "<|im_start|>assistant\n<think>\n\n</think>\n" in sft_rows[0]["prompt"]
    assert "teacher_hidden_states" in head_rows[0]["field_targets"][0]["missing_supervision"]

    eval_rep = evaluate_teacher_runs(records, teacher_name="mock")
    assert eval_rep.records_evaluated == 15
    assert 0.0 <= eval_rep.normalized_accuracy <= 1.0
    assert eval_rep.brier_score is not None
    assert eval_rep.expected_calibration_error is not None
    brier, ece = compute_brier_and_ece([0.9, 0.1], [1, 0])
    assert brier is not None and brier < 0.05 and ece is not None
