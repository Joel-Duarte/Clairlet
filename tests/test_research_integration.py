"""Tests for selectively integrated Clairlet-Surgery research utilities."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from clairlet.evaluation.metrics import compute_auroc, compute_nll, constant_confidence_baseline
from clairlet.research.counterfactuals import (
    counterfactual_rows_to_canonical_records,
    generate_counterfactual_group,
    generate_p7d_counterfactual_suite,
    solve_counterfactual_text,
)
from clairlet.research.gpu_ledger import Phase7GpuLedger, Phase8GpuLedger, read_gpu_ledger_summary
from clairlet.research.oracle import (
    evaluate_oracle_combinations,
    load_aligned_predictions,
    paired_document_bootstrap_ci,
    save_aligned_predictions,
)
from clairlet.research.progress import format_progress_line, progress_iter
from clairlet.research.stitching import (
    StreamingLinearStats,
    apply_numpy_linear_bridge,
    compress_residual_svd,
    fit_all_linear_bridges,
    fit_procrustes_bridge,
    fit_ridge_bridge,
    load_bridge_bundle,
    save_bridge_bundle,
)
from clairlet.schemas.canonical import (
    CanonicalRecord,
    FieldLabel,
    FieldSpec,
    FieldType,
    TeacherFieldPrediction,
    TeacherRun,
    ValueStatus,
)


def test_streaming_stats_and_linear_bridge_recovery(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    dim = 16
    q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    true_w = np.eye(dim) + 0.1 * q
    true_b = rng.normal(scale=0.05, size=dim)

    x = rng.normal(size=(200, dim))
    y = x @ true_w + true_b

    s1 = StreamingLinearStats(dim)
    s2 = StreamingLinearStats(dim)
    s1.update("all", x[:90], y[:90])
    s2.update("all", x[90:], y[90:])
    s1.update("date", x[:40], y[:40])
    s2.update("date", x[40:], y[40:])
    s1.merge(s2)

    w_ridge, b_ridge = fit_ridge_bridge(s1.stats_for("all"), lam=1e-4)
    y_hat = x @ w_ridge + b_ridge
    assert np.allclose(y_hat, y, atol=1e-3)

    # Procrustes exact recovery for pure orthogonal map
    y_orth = x @ q + true_b
    so = StreamingLinearStats(dim)
    so.update("all", x, y_orth)
    w_proc, b_proc = fit_procrustes_bridge(so.stats_for("all"))
    assert np.allclose(x @ w_proc + b_proc, y_orth, atol=1e-4)

    # Low-rank residual compression exact at rank=dim
    u, v = compress_residual_svd(w_ridge, rank=dim)
    assert np.allclose(np.eye(dim) + u @ v, w_ridge, atol=1e-4)

    # Full bundle save/load round-trip
    bundle = fit_all_linear_bridges(s1, lam=1e-3, rank=8)
    npz_path = save_bridge_bundle(tmp_path / "bridges.npz", bundle)
    loaded = load_bridge_bundle(npz_path)
    assert set(loaded) == set(bundle)
    pred_route = apply_numpy_linear_bridge(x[:5], loaded, variant="route", route="date")
    assert np.allclose(pred_route, y[:5], atol=1e-3)


def test_aligned_predictions_and_oracle_combinations(tmp_path: Path) -> None:
    recs = []
    runs_a: dict[str, TeacherRun] = {}
    runs_c: dict[str, TeacherRun] = {}
    for i in range(6):
        rid = f"r_{i}"
        rec = CanonicalRecord(
            record_id=rid,
            document_id=f"doc_{i // 2}",
            source_dataset="unit_test",
            source_record_id=rid,
            source_revision="1",
            source_license="MIT",
            document_text=f"Date 2026-01-0{i + 1} Value {i}",
            fields={
                "d": FieldSpec(name="d", type=FieldType.DATE),
                "n": FieldSpec(name="n", type=FieldType.NUMBER),
            },
            original_labels={
                "d": FieldLabel(value=f"2026-01-0{i + 1}", status=ValueStatus.PRESENT),
                "n": FieldLabel(value=i, status=ValueStatus.PRESENT),
            },
        )
        recs.append(rec)
        # Model A gets n right everywhere and half the dates; Model C gets all dates right and half the numbers
        runs_a[rid] = TeacherRun(
            run_id=f"a::{rid}",
            teacher_name="a",
            teacher_model_id="a",
            teacher_revision="1",
            backend="unit",
            request_hash=rid,
            predictions={
                "d": TeacherFieldPrediction(
                    value=f"2026-01-0{i + 1}" if i < 3 else "1999-01-01",
                    status=ValueStatus.PRESENT,
                ),
                "n": TeacherFieldPrediction(value=i, status=ValueStatus.PRESENT),
            },
        )
        runs_c[rid] = TeacherRun(
            run_id=f"c::{rid}",
            teacher_name="c",
            teacher_model_id="c",
            teacher_revision="1",
            backend="unit",
            request_hash=rid,
            predictions={
                "d": TeacherFieldPrediction(value=f"2026-01-0{i + 1}", status=ValueStatus.PRESENT),
                "n": TeacherFieldPrediction(value=i if i >= 3 else 999, status=ValueStatus.PRESENT),
            },
        )

    out_json = save_aligned_predictions(tmp_path / "preds.json", recs, {"a": runs_a, "c": runs_c})
    rids, dids, loaded = load_aligned_predictions(out_json)
    assert rids == [r.record_id for r in recs]
    assert dids["r_0"] == "doc_0"
    assert set(loaded) == {"a", "c"}

    report = evaluate_oracle_combinations(recs, loaded, reference_model="a", repeats=200, seed=7)
    assert report["total_fields"] == 12
    assert report["combinations"]["a"]["hits"] == 9
    assert report["combinations"]["c"]["hits"] == 9
    assert report["combinations"]["a+c"]["hits"] == 12
    assert report["unique_wins"] == {"a": 3, "c": 3}
    assert report["shared_failures"] == 0

    ci = paired_document_bootstrap_ci(
        ["d0", "d0", "d1", "d1", "d2", "d2"],
        [1, 1, 1, 1, 1, 1],
        [1, 0, 1, 0, 1, 1],
        repeats=200,
    )
    assert ci["delta"] > 0 and ci["gain95"][0] >= 0.0


def test_counterfactual_solvers_and_p7d_suite() -> None:
    rows = generate_counterfactual_group(0)
    assert len(rows) == 8
    by_kind = {r["kind"]: r for r in rows}
    assert by_kind["absence"]["answers"]["quantity"] == (None, None)
    assert by_kind["correction"]["answers"]["quantity"][0] == by_kind["original"]["answers"]["quantity"][0] + 2
    assert solve_counterfactual_text(by_kind["query"]["text"], "Beta")["date"] == (None, None)

    cf_recs = counterfactual_rows_to_canonical_records(rows)
    assert len(cf_recs) == 8
    assert cf_recs[0].effective_labels()["is_approved"].value is True

    p7d_recs = generate_p7d_counterfactual_suite(num_groups=3, seed_offset=100)
    assert len(p7d_recs) == 24
    cats = {r.generation_config["category"] for r in p7d_recs}
    assert {"list_enumeration", "list_exclusion", "conditional_selection", "superseded_information", "nested_objects", "multilingual"} <= cats


def test_gpu_ledger_budget_and_tracking(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.json"
    with Phase7GpuLedger("test_job", ledger_path=ledger_path, budget_gpu_hours=6.0).track() as meta:
        meta["extra"] = {"ok": True}
    summary = read_gpu_ledger_summary(ledger_path)
    assert summary["job_count"] == 1
    assert summary["remaining_gpu_hours"] <= 6.0

    # Exceeding budget raises cleanly
    ledger_path.write_text(
        json.dumps({"budget_gpu_hours": 1.0, "total_wall_s": 3600.0, "total_gpu_hours": 1.0, "jobs": []}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="budget reached"):
        with Phase7GpuLedger("blocked_job", ledger_path=ledger_path, budget_gpu_hours=1.0).track():
            pass


def test_torch_bridges_and_lora_drift_optional(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    from clairlet.research.checkpoint_checks import compare_lora_adapters
    from clairlet.research.stitching import (
        AffineBridge,
        LowRankResidualBridge,
        ResidualMLPBridge,
        RouteSpecificBridge,
    )

    x = torch.randn(4, 16)
    for bridge in (
        AffineBridge(16),
        LowRankResidualBridge(16, rank=4),
        RouteSpecificBridge(("text", "date"), hidden_size=16, rank=4),
        ResidualMLPBridge(16, bottleneck=8),
    ):
        y = bridge(x, route="date") if isinstance(bridge, RouteSpecificBridge) else bridge(x)
        assert y.shape == (4, 16)
        loss = y.square().mean()
        loss.backward()

    # Synthetic LoRA adapter comparison
    for name, scale in [("a", 1.0), ("b", 2.0)]:
        d = tmp_path / name
        d.mkdir()
        (d / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 4, "bias": "none"}))
        save_file(
            {
                "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.ones(2, 8) * scale,
                "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones(8, 2),
            },
            str(d / "adapter_model.safetensors"),
        )
    diff = compare_lora_adapters(tmp_path / "a", tmp_path / "b")
    assert diff["module_count"] == 1
    assert abs(diff["median_cosine"] - 1.0) < 1e-6
    assert diff["difference_total_norm"] > 0.0


def test_progress_bar_formatting_and_iteration(capsys: pytest.CaptureFixture[str]) -> None:
    line = format_progress_line(5, 10, 2.0, desc="probe", bar_width=10)
    assert "[probe]" in line
    assert "5/10" in line
    assert "50.0%" in line
    collected = list(progress_iter([1, 2, 3, 4], desc="unit", min_interval_s=0.0, every=1, bar_width=8))
    assert collected == [1, 2, 3, 4]
    out = capsys.readouterr().out
    assert "4/4 (100.0%)" in out


def test_oracle_never_credits_unsupported_and_calibration_baselines() -> None:
    rec = CanonicalRecord(
        record_id="u_0",
        document_id="doc_u0",
        source_dataset="unit",
        source_record_id="u_0",
        source_revision="1",
        source_license="Apache-2.0",
        document_text="Missing deadline and confirmed flag.",
        fields={
            "deadline": FieldSpec(name="deadline", type=FieldType.DATE),
            "flag": FieldSpec(name="flag", type=FieldType.BOOLEAN),
        },
        original_labels={
            "deadline": FieldLabel(value=None, status=ValueStatus.MISSING),
            "flag": FieldLabel(value=None, status=ValueStatus.MISSING),
        },
    )
    run_gen = TeacherRun(
        run_id="g::u_0",
        teacher_name="gen",
        teacher_model_id="gen",
        teacher_revision="1",
        backend="unit",
        request_hash="u_0",
        predictions={
            "deadline": TeacherFieldPrediction(value=None, status=ValueStatus.EXPLICIT_NULL),
            "flag": TeacherFieldPrediction(value=None, status=ValueStatus.EXPLICIT_NULL),
        },
    )
    run_spec = TeacherRun(
        run_id="s::u_0",
        teacher_name="spec",
        teacher_model_id="spec",
        teacher_revision="1",
        backend="unit",
        request_hash="u_0",
        predictions={
            "deadline": TeacherFieldPrediction(value=None, status=ValueStatus.EXPLICIT_NULL),
            # Specialist does not support boolean: MUST stay 0 credit even when truth is MISSING
            "flag": TeacherFieldPrediction(value=None, status=ValueStatus.UNSUPPORTED),
        },
    )
    rep = evaluate_oracle_combinations([rec], {"gen": {"u_0": run_gen}, "spec": {"u_0": run_spec}}, reference_model="gen", repeats=100)
    assert rep["combinations"]["spec"]["hits"] == 1
    assert rep["emitted_coverage"] == {"gen": 1.0, "spec": 0.5}

    auroc = compute_auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])
    assert auroc == 1.0
    nll = compute_nll([0.9, 0.1], [1, 0])
    assert nll is not None and nll < 0.15
    const = constant_confidence_baseline([1, 1, 1, 0], [1, 1, 0, 1])
    assert const["constant_prob"] == 0.75
    assert const["auroc"] == 0.5


def test_phase8_gpu_ledger_defaults(tmp_path: Path) -> None:
    p8 = Phase8GpuLedger("p8_unit", ledger_path=tmp_path / "p8.json")
    assert p8.budget_gpu_hours == 8.0
