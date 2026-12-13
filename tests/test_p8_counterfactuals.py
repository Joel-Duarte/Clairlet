"""Unit tests for Phase 8 controlled minimal-pair counterfactuals."""

from __future__ import annotations

import pytest

from clairlet.research.p8_counterfactuals import (
    P8_FAMILIES,
    P8_VARIANTS,
    assert_disjoint_pools,
    evaluate_counterfactual_metrics,
    generate_p8_counterfactual_suite,
)
from clairlet.schemas.canonical import ValueStatus
from clairlet.verification.verifiers import verify_record


def _perfect_predictions(records) -> dict[str, dict[str, dict]]:
    preds: dict[str, dict[str, dict]] = {}
    for rec in records:
        lbls = rec.effective_labels()
        preds[rec.record_id] = {
            fname: {"value": lbl.value, "status": lbl.status.value}
            for fname, lbl in lbls.items()
        }
    return preds


def test_p8_counterfactuals_deterministic_verified_and_invariant_schemas():
    train_a = generate_p8_counterfactual_suite(pool="train", num_groups=16, base_seed=71001)
    train_b = generate_p8_counterfactual_suite(pool="train", num_groups=16, base_seed=71001)
    eval_suite = generate_p8_counterfactual_suite(pool="eval", num_groups=10, base_seed=88001)

    assert len(train_a) == 64
    assert len(eval_suite) == 40
    assert [r.model_dump() for r in train_a] == [r.model_dump() for r in train_b]

    seen_variants_by_group: dict[str, set[str]] = {}
    schemas_by_group: dict[str, list[dict]] = {}
    seen_families: set[str] = set()
    for rec in train_a + eval_suite:
        rep = verify_record(rec)
        assert rep.is_valid, f"{rec.record_id}: {rep.field_errors}"
        prov = rec.provenance
        gid = prov["cf_group_id"]
        seen_variants_by_group.setdefault(gid, set()).add(prov["cf_variant"])
        schemas_by_group.setdefault(gid, []).append({k: sp.model_dump() for k, sp in rec.fields.items()})
        seen_families.add(prov["cf_family"])

    assert seen_families == set(P8_FAMILIES)
    for gid, variants in seen_variants_by_group.items():
        assert variants == set(P8_VARIANTS), f"Missing variants in {gid}"
        base_schema = schemas_by_group[gid][0]
        assert all(s == base_schema for s in schemas_by_group[gid]), f"Schema/instruction drift inside group {gid}"


def test_p8_counterfactual_disjoint_pools_and_leak_detection():
    train_suite = generate_p8_counterfactual_suite(pool="train", num_groups=12, base_seed=71001)
    eval_suite = generate_p8_counterfactual_suite(pool="eval", num_groups=10, base_seed=88001)
    assert_disjoint_pools(train_suite, eval_suite)

    leaked_template = eval_suite[0].model_copy(
        update={
            "provenance": {**eval_suite[0].provenance, "cf_template_id": train_suite[0].provenance["cf_template_id"]},
        }
    )
    with pytest.raises(ValueError, match="cf_template_id"):
        assert_disjoint_pools(train_suite, [leaked_template, *eval_suite[1:]])

    leaked_entity = eval_suite[0].model_copy(
        update={
            "provenance": {**eval_suite[0].provenance, "cf_entities": train_suite[0].provenance["cf_entities"]},
        }
    )
    with pytest.raises(ValueError, match="entities"):
        assert_disjoint_pools(train_suite, [leaked_entity, *eval_suite[1:]])


def test_p8_counterfactual_metrics_distinguish_flip_stability_and_omission():
    eval_suite = generate_p8_counterfactual_suite(pool="eval", num_groups=4, base_seed=88001)
    perfect = _perfect_predictions(eval_suite)
    res_perf = evaluate_counterfactual_metrics(eval_suite, perfect)
    assert res_perf["overall_field_accuracy"] == 1.0
    assert res_perf["group_consistency_rate"] == 1.0
    assert res_perf["changed_field_flip_accuracy"] == 1.0
    assert res_perf["unchanged_field_stability"] == 1.0
    assert res_perf["null_omission_f1"] == 1.0

    # Stale copy-base behavior: non-base variants copy the base variant labels
    by_group = {}
    for rec in eval_suite:
        gid = rec.provenance["cf_group_id"]
        by_group.setdefault(gid, {})[rec.provenance["cf_variant"]] = rec
    stale = {}
    for gid, variants in by_group.items():
        base_rec = variants["base"]
        base_pred = perfect[base_rec.record_id]
        for rec in variants.values():
            stale[rec.record_id] = base_pred
    res_stale = evaluate_counterfactual_metrics(eval_suite, stale)
    assert res_stale["changed_field_flip_accuracy"] == 0.0
    assert res_stale["unchanged_field_stability"] == 1.0
    assert res_stale["group_consistency_rate"] == 0.0
    assert res_stale["null_omission_f1"] == 0.0

    # Over-flipping behavior: changed fields match, but one unchanged field flips to wrong value
    overflip = _perfect_predictions(eval_suite)
    for rec in eval_suite:
        if rec.provenance["cf_variant"] == "value_update":
            unchanged = rec.provenance["unchanged_fields"][0]
            overflip[rec.record_id][unchanged] = {"value": "__WRONG__", "status": ValueStatus.PRESENT.value}
    res_over = evaluate_counterfactual_metrics(eval_suite, overflip)
    assert res_over["changed_field_flip_accuracy"] == 1.0
    assert res_over["unchanged_field_stability"] < 1.0
    assert res_over["group_consistency_rate"] == 0.0
