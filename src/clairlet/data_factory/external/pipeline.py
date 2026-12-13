"""End-to-end Phase 19 external dataset acquisition, conversion, verification, and reporting pipeline."""

from __future__ import annotations

import datetime as dt
import json
from collections import Counter
from pathlib import Path
from typing import Any

from clairlet.data_factory.contracts import (
    FlashContractChecker,
    sha256_file,
    validate_slot_semantics,
    write_jsonl_streaming,
    write_parquet_from_jsonl,
)
from clairlet.data_factory.external.boolq import convert_boolq_records, fetch_boolq_train_rows
from clairlet.data_factory.external.common import ExternalSourceResult, HistoricalEvalScreen
from clairlet.data_factory.external.cord_v2 import (
    convert_cord_v2_records,
    fetch_cord_v2_train_ground_truth,
)
from clairlet.data_factory.external.drop import convert_drop_records, fetch_drop_train_rows
from clairlet.data_factory.external.extract0_guidex import (
    convert_extract0_records,
    convert_guidex_records,
    fetch_extract0_bounded_sample,
    fetch_guidex_bounded_sample,
)
from clairlet.data_factory.external.specialized import (
    build_preserved_quarantine_results,
    convert_multispanqa_records,
    convert_qasper_records,
    convert_squad_v2_local,
    convert_timeqa_records,
    convert_tydiqa_local,
    fetch_multispanqa_train_rows,
    fetch_qasper_train_rows,
    fetch_timeqa_bounded_sample,
)

ALL_EXTERNAL_SOURCES: tuple[str, ...] = (
    "cord_v2",
    "boolq",
    "drop",
    "extract0",
    "guidex",
    "qasper",
    "multispanqa",
    "timeqa",
    "squad_v2",
    "tydiqa",
)


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_type = Counter(str(r.get("field_type", "")) for r in rows)
    by_obs = Counter(str(r.get("observability_state", "")) for r in rows)
    by_skill = Counter(str(r.get("semantic_skill", "")) for r in rows)
    by_lang = Counter(str(r.get("language", "")) for r in rows)
    by_tier = Counter(str(r.get("admission_tier", "")) for r in rows)
    by_res = Counter(str(r.get("reservoir_category", "")) for r in rows)
    unique_docs = len({str(r.get("document_id", "")) for r in rows})
    unique_fams = len({str(r.get("family_key", "")) for r in rows})
    return {
        "rows": len(rows),
        "unique_documents": unique_docs,
        "unique_families": unique_fams,
        "by_field_type": dict(sorted(by_type.items())),
        "by_observability_state": dict(sorted(by_obs.items())),
        "by_semantic_skill": dict(sorted(by_skill.items())),
        "by_language": dict(sorted(by_lang.items())),
        "by_admission_tier": dict(sorted(by_tier.items())),
        "by_reservoir_category": dict(sorted(by_res.items())),
    }


def apply_contract_verification(
    result: ExternalSourceResult,
    *,
    flash_checker: FlashContractChecker | None = None,
    check_grammar: bool = True,
    seen_record_ids: set[str] | None = None,
) -> ExternalSourceResult:
    """Validate and optionally Flash-materialize all admitted rows, moving any failures to rejected."""
    verified_admitted: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = list(result.rejected)

    for row in result.admitted:
        rid = str(row.get("record_id", ""))
        if seen_record_ids is not None:
            if rid in seen_record_ids:
                result.stats.note_reject("duplicate_record_id")
                rej = dict(row)
                rej["partition_role"] = "rejected"
                rej["rejection_reason"] = "duplicate_record_id"
                rejected_rows.append(rej)
                continue
            seen_record_ids.add(rid)

        if flash_checker is not None:
            mat_row, errs = flash_checker.check_and_materialize(row, check_grammar=check_grammar)
            if errs:
                reason = f"flash_contract_failed:{errs[0]}"
                result.stats.note_reject(reason)
                rej = dict(mat_row)
                rej["partition_role"] = "rejected"
                rej["rejection_reason"] = ";".join(errs)
                rejected_rows.append(rej)
                continue
            verified_admitted.append(mat_row)
        else:
            errs = validate_slot_semantics(row)
            if errs:
                reason = f"semantic_validation_failed:{errs[0]}"
                result.stats.note_reject(reason)
                rej = dict(row)
                rej["partition_role"] = "rejected"
                rej["rejection_reason"] = ";".join(errs)
                rejected_rows.append(rej)
                continue
            verified_admitted.append(row)

    result.admitted = verified_admitted
    result.rejected = rejected_rows
    result.stats.admitted = len(verified_admitted)
    return result


def acquire_and_convert_source(
    source_key: str,
    *,
    repo_root: Path,
    raw_cache_dir: Path,
    eval_screen: HistoricalEvalScreen,
    seed: int = 1900,
) -> ExternalSourceResult:
    """Acquire (with local raw cache) and convert one named external dataset source."""
    if source_key == "cord_v2":
        raw = fetch_cord_v2_train_ground_truth(raw_cache_dir / "cord_v2_train_ground_truth.jsonl")
        return convert_cord_v2_records(raw)

    if source_key == "boolq":
        raw = fetch_boolq_train_rows(raw_cache_dir / "boolq_train.parquet")
        return convert_boolq_records(raw, eval_screen=eval_screen, seed=seed + 2)

    if source_key == "drop":
        raw = fetch_drop_train_rows(raw_cache_dir / "drop_train.parquet")
        return convert_drop_records(raw, eval_screen=eval_screen, seed=seed + 3)

    if source_key == "extract0":
        docs, raw = fetch_extract0_bounded_sample(
            raw_cache_dir / "extract0_documents.csv",
            raw_cache_dir / "extract0_train_sample.jsonl",
            max_raw_rows=14000,
        )
        return convert_extract0_records(docs, raw, eval_screen=eval_screen, seed=seed + 4)

    if source_key == "guidex":
        raw = fetch_guidex_bounded_sample(raw_cache_dir / "guidex_train_sample.jsonl", max_raw_docs=1400)
        return convert_guidex_records(raw, eval_screen=eval_screen, seed=seed + 5)

    if source_key == "qasper":
        raw = fetch_qasper_train_rows(raw_cache_dir / "qasper_train.parquet")
        return convert_qasper_records(raw, seed=seed + 6)

    if source_key == "multispanqa":
        raw = fetch_multispanqa_train_rows(raw_cache_dir / "multispanqa_train.json")
        return convert_multispanqa_records(raw, eval_screen=eval_screen, seed=seed + 7)

    if source_key == "timeqa":
        raw = fetch_timeqa_bounded_sample(raw_cache_dir / "timeqa_train_sample.jsonl", max_raw_rows=3000)
        return convert_timeqa_records(raw, eval_screen=eval_screen, seed=seed + 8)

    if source_key == "squad_v2":
        return convert_squad_v2_local(
            repo_root / "data/phase16/raw/squad-v2-train.json",
            eval_screen=eval_screen,
            seed=seed + 9,
        )

    if source_key == "tydiqa":
        return convert_tydiqa_local(
            repo_root / "data/phase16/raw/tydiqa-secondary-train.parquet",
            eval_screen=eval_screen,
            seed=seed + 10,
        )

    raise ValueError(f"Unknown external source_key: {source_key!r}")


def run_external_pipeline(
    *,
    repo_root: Path,
    sources: list[str] | None = None,
    output_root: Path | None = None,
    report_path: Path | None = None,
    verify_flash: bool = True,
    check_grammar: bool = True,
    seed: int = 1900,
) -> dict[str, Any]:
    """Run the full Phase 19 external dataset acquisition, conversion, and verification pipeline."""
    selected = list(sources) if sources else list(ALL_EXTERNAL_SOURCES)
    out_root = output_root or (repo_root / "data/phase19/external")
    raw_dir = out_root / "raw"
    conv_dir = out_root / "converted"
    quar_dir = out_root / "quarantined"
    rej_dir = out_root / "rejected"
    rep_path = report_path or (repo_root / "artifacts/phase19_cache/external_acquisition_report.json")

    eval_screen = HistoricalEvalScreen.from_repo(repo_root)
    flash_checker = FlashContractChecker() if verify_flash else None
    seen_ids: set[str] = set()

    source_reports: dict[str, Any] = {}
    all_admitted: list[dict[str, Any]] = []
    totals = Counter[str]()

    for src_key in selected:
        res = acquire_and_convert_source(
            src_key,
            repo_root=repo_root,
            raw_cache_dir=raw_dir,
            eval_screen=eval_screen,
            seed=seed,
        )
        res = apply_contract_verification(
            res,
            flash_checker=flash_checker,
            check_grammar=check_grammar,
            seen_record_ids=seen_ids,
        )

        # Write admitted canonical JSONL + Parquet
        admitted_jsonl = conv_dir / f"{src_key}.jsonl"
        admitted_parquet = conv_dir / f"{src_key}.parquet"
        write_jsonl_streaming(admitted_jsonl, res.admitted)
        write_parquet_from_jsonl(admitted_jsonl, admitted_parquet)

        artifacts_info: dict[str, Any] = {
            "admitted_jsonl": str(admitted_jsonl.relative_to(repo_root)) if admitted_jsonl.is_relative_to(repo_root) else str(admitted_jsonl),
            "admitted_jsonl_sha256": sha256_file(admitted_jsonl),
            "admitted_parquet": str(admitted_parquet.relative_to(repo_root)) if admitted_parquet.is_relative_to(repo_root) else str(admitted_parquet),
            "admitted_parquet_sha256": sha256_file(admitted_parquet),
        }

        if res.quarantined:
            q_jsonl = quar_dir / f"{src_key}.jsonl"
            write_jsonl_streaming(q_jsonl, res.quarantined)
            artifacts_info["quarantined_jsonl"] = str(q_jsonl.relative_to(repo_root)) if q_jsonl.is_relative_to(repo_root) else str(q_jsonl)
            artifacts_info["quarantined_jsonl_sha256"] = sha256_file(q_jsonl)
            artifacts_info["quarantined_sample_written"] = len(res.quarantined)

        if res.rejected:
            r_jsonl = rej_dir / f"{src_key}.jsonl"
            write_jsonl_streaming(r_jsonl, res.rejected[:500])
            artifacts_info["rejected_jsonl"] = str(r_jsonl.relative_to(repo_root)) if r_jsonl.is_relative_to(repo_root) else str(r_jsonl)
            artifacts_info["rejected_jsonl_sha256"] = sha256_file(r_jsonl)
            artifacts_info["rejected_sample_written"] = min(len(res.rejected), 500)

        s_dict = res.stats.to_dict()
        s_dict["admitted_breakdown"] = _summarize_rows(res.admitted)
        s_dict["artifacts"] = artifacts_info
        source_reports[src_key] = s_dict

        all_admitted.extend(res.admitted)
        totals["downloaded"] += res.stats.downloaded
        totals["candidate"] += res.stats.candidate
        totals["admitted"] += res.stats.admitted
        totals["quarantined"] += res.stats.quarantined
        totals["rejected"] += res.stats.rejected
        totals["eval_screened_out"] += res.stats.eval_screened_out

    # Preserved license/rights quarantines (ContractNLI, CUAD)
    for pq_res in build_preserved_quarantine_results():
        s_dict = pq_res.stats.to_dict()
        s_dict["admitted_breakdown"] = _summarize_rows([])
        s_dict["artifacts"] = {}
        source_reports[pq_res.stats.source_key] = s_dict
        totals["quarantined"] += pq_res.stats.quarantined

    report: dict[str, Any] = {
        "schema_version": "phase19-external-acquisition-v1",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "sealed_test_accessed": False,
        "paid_api_used": False,
        "flash_contract_verified": verify_flash,
        "xgrammar_verified": verify_flash and check_grammar,
        "historical_eval_screen": {
            "audited_sources": eval_screen.audited_files,
            "indexed_record_ids": len(eval_screen.eval_record_ids),
            "indexed_document_ids": len(eval_screen.eval_document_ids),
            "indexed_normalized_texts": len(eval_screen.eval_normalized_texts),
            "indexed_title_keys": len(eval_screen.eval_title_keys),
        },
        "totals": dict(sorted(totals.items())),
        "overall_admitted_breakdown": _summarize_rows(all_admitted),
        "sources": source_reports,
    }

    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report
