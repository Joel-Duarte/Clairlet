"""Aligned prediction serialization, multi-model oracle evaluation, and paired document CIs.

Selectively integrated from Clairlet-Surgery (`docs/research/patches/phase6-save-aligned-predictions.patch`,
`research/surgery/oracle/analyze.py`, and `research/surgery/phase2/oracle.py`, commit `0a44005`).
"""

from __future__ import annotations

import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from clairlet.schemas.canonical import CanonicalRecord, FieldType, TeacherRun, ValueStatus
from clairlet.verification.verifiers import values_match

MISSING_STATUSES = {ValueStatus.EXPLICIT_NULL, ValueStatus.MISSING, ValueStatus.AMBIGUOUS}


def save_aligned_predictions(
    out_path: Path,
    records: list[CanonicalRecord],
    models_runs: dict[str, dict[str, TeacherRun]],
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Persist complete aligned per-record, per-field TeacherRun predictions cleanly."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "record_ids": [r.record_id for r in records],
        "document_ids": {r.record_id: r.document_id for r in records},
        "metadata": metadata or {},
        "models": {
            model: {record_id: run.model_dump(mode="json") for record_id, run in runs.items()}
            for model, runs in models_runs.items()
        },
    }
    tmp = out_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out_path)
    return out_path


def load_aligned_predictions(path: Path) -> tuple[list[str], dict[str, str], dict[str, dict[str, TeacherRun]]]:
    """Load aligned per-model TeacherRuns serialized by `save_aligned_predictions`."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    models = {
        model: {rid: TeacherRun(**run_dict) for rid, run_dict in runs.items()}
        for model, runs in payload["models"].items()
    }
    return list(payload["record_ids"]), dict(payload["document_ids"]), models


def paired_document_bootstrap_ci(
    doc_ids: list[str],
    hits_a: list[bool | int],
    hits_b: list[bool | int],
    *,
    repeats: int = 5000,
    seed: int = 6158,
) -> dict[str, Any]:
    """Compute document-clustered bootstrap 95% CIs for micro accuracy(A) and delta(A - B)."""
    if not (len(doc_ids) == len(hits_a) == len(hits_b)):
        raise ValueError("Aligned length mismatch in paired_document_bootstrap_ci")
    if not doc_ids:
        return {"fields": 0, "documents": 0, "acc_a": 0.0, "acc_b": 0.0, "delta": 0.0, "acc95": [0.0, 0.0], "gain95": [0.0, 0.0]}

    grouped: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(3, dtype=np.float64))
    for did, a, b in zip(doc_ids, hits_a, hits_b, strict=True):
        grouped[did] += np.array([float(bool(a)), float(bool(b)), 1.0], dtype=np.float64)

    totals = np.stack(list(grouped.values()))
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(totals), size=(repeats, len(totals)))
    sim = totals[idx].sum(axis=1)
    sa, sb, sn = sim.T
    acc_a = float(totals[:, 0].sum() / totals[:, 2].sum())
    acc_b = float(totals[:, 1].sum() / totals[:, 2].sum())
    return {
        "fields": int(totals[:, 2].sum()),
        "documents": len(totals),
        "acc_a": round(acc_a, 4),
        "acc_b": round(acc_b, 4),
        "delta": round(acc_a - acc_b, 4),
        "acc95": [round(float(x), 4) for x in np.quantile(sa / sn, [0.025, 0.975])],
        "gain95": [round(float(x), 4) for x in np.quantile((sa - sb) / sn, [0.025, 0.975])],
    }


def evaluate_oracle_combinations(
    records: list[CanonicalRecord],
    models_runs: dict[str, dict[str, TeacherRun]],
    *,
    reference_model: str,
    repeats: int = 5000,
    seed: int = 6158,
) -> dict[str, Any]:
    """Compute aligned per-field correctness, unique wins, shared failures, and multi-model oracle ceilings."""
    model_names = list(models_runs.keys())
    if reference_model not in models_runs:
        raise KeyError(f"Reference model {reference_model!r} missing from models_runs")

    field_rows: list[dict[str, Any]] = []
    for rec in records:
        labels = rec.effective_labels()
        for fname, spec in rec.fields.items():
            if spec.type in {FieldType.ESTIMATE, FieldType.FORECAST}:
                continue
            lbl = labels.get(fname)
            if lbl is None:
                continue
            hits: dict[str, bool] = {}
            emitted: dict[str, bool] = {}
            for m in model_names:
                run = models_runs[m].get(rec.record_id)
                pred = run.predictions.get(fname) if run else None
                # Never credit unsupported or unemitted specialist outputs via placeholder missing matches
                if pred is None or pred.status == ValueStatus.UNSUPPORTED:
                    hits[m] = False
                    emitted[m] = False
                else:
                    emitted[m] = pred.status != ValueStatus.FAILED_EXTRACTION
                    hits[m] = bool(
                        values_match(
                            spec,
                            lbl,
                            pred.value,
                            pred.status,
                            reference_date=rec.reference_date,
                        )
                    )
            field_rows.append(
                {
                    "record_id": rec.record_id,
                    "document_id": rec.document_id,
                    "field": fname,
                    "type": spec.type.value,
                    "source": rec.source_dataset,
                    "presence": "missing" if (lbl.status in MISSING_STATUSES or lbl.value is None) else "present",
                    "hits": hits,
                    "emitted": emitted,
                }
            )

    doc_ids = [r["document_id"] for r in field_rows]
    ref_hits = [r["hits"][reference_model] for r in field_rows]

    def _score_subset(subset: list[str], rows: list[dict[str, Any]]) -> dict[str, Any]:
        sub_docs = [r["document_id"] for r in rows]
        sub_ref = [r["hits"][reference_model] for r in rows]
        combo_hits = [any(r["hits"][m] for m in subset) for r in rows]
        by_doc: dict[str, list[bool]] = defaultdict(list)
        for r, h in zip(rows, combo_hits, strict=True):
            by_doc[r["document_id"]].append(h)
        stats = paired_document_bootstrap_ci(sub_docs, combo_hits, sub_ref, repeats=repeats, seed=seed)
        stats["hits"] = sum(combo_hits)
        stats["perfect_documents"] = sum(1 for hs in by_doc.values() if all(hs))
        return stats

    combos: dict[str, Any] = {}
    for m in model_names:
        combos[m] = _score_subset([m], field_rows)
    for k in range(2, min(len(model_names), 4) + 1):
        for grp in combinations(model_names, k):
            if reference_model in grp or len(model_names) <= 4:
                combos["+".join(grp)] = _score_subset(list(grp), field_rows)
    if len(model_names) > 4:
        combos["+".join(model_names)] = _score_subset(model_names, field_rows)

    unique_wins = {
        m: sum(1 for r in field_rows if r["hits"][m] and not any(r["hits"][o] for o in model_names if o != m))
        for m in model_names
    }
    shared_failures = sum(1 for r in field_rows if not any(r["hits"][m] for m in model_names))

    by_type: dict[str, Any] = {}
    grouped_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in field_rows:
        grouped_type[r["type"]].append(r)
    for ftype, t_rows in sorted(grouped_type.items()):
        by_type[ftype] = {
            **{m: _score_subset([m], t_rows) for m in model_names},
            "all_oracle": _score_subset(model_names, t_rows),
            "shared_failures": sum(1 for r in t_rows if not any(r["hits"][m] for m in model_names)),
        }

    emitted_coverage = {
        m: round(sum(1 for r in field_rows if r["emitted"][m]) / max(1, len(field_rows)), 4)
        for m in model_names
    }
    return {
        "reference_model": reference_model,
        "models": model_names,
        "total_fields": len(field_rows),
        "total_documents": len(set(doc_ids)),
        "ref_hits": sum(ref_hits),
        "emitted_coverage": emitted_coverage,
        "combinations": combos,
        "unique_wins": unique_wins,
        "shared_failures": shared_failures,
        "by_type": by_type,
    }
