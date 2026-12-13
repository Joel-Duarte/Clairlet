"""Phase 20 large-reservoir Flash training primitives, quarantine builder, LR schedule, and metrics.

Pure-Python module importable without PyTorch so CPU/default unit tests run cleanly.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from clairlet.data_factory.contracts import iter_jsonl_streaming, sha256_file
from clairlet.data_factory.qa.verifier import verify_record
from clairlet.research.manifest_audit import normalize_doc_text
from clairlet.research.phase17_training import lr_multiplier

PHASE20_BLOCK_TOKENS = 12_000
PHASE20_UPDATES_PER_BLOCK = 150
PHASE20_BLOCKS = 8
PHASE20_TOTAL_TOKENS = PHASE20_BLOCK_TOKENS * PHASE20_BLOCKS  # 96,000
PHASE20_TOTAL_UPDATES = PHASE20_UPDATES_PER_BLOCK * PHASE20_BLOCKS  # 1,200
PHASE20_WARMUP_UPDATES = 48
PHASE20_GPU_HOUR_BUDGET = 10.0
PHASE20_LEDGER_PATH = Path("artifacts/phase20_gpu_ledger.json")
PHASE20_DECISION_LEDGER_PATH = Path("artifacts/phase20_decision_ledger.json")
PHASE20_LOCK_PATH = Path("artifacts/phase20_eval_protocol_lock.json")
PHASE20_SELECTION_LOCK_PATH = Path("artifacts/phase20_selection_lock.json")
PHASE20_QUARANTINE_PATH = Path("artifacts/phase20_data_assurance_manifest.json")

# Families in counterfactual_robustness_fresh that must never be drawn from Category E mining
PHASE20_MINING_EXCLUDED_FAMILIES: frozenset[str] = frozenset(
    {
        "unit_conversion_competing_numbers__incident_report",
        "unit_conversion_competing_numbers__meeting_notes",
    }
)

# Frozen Phase 20 composite selection rule (agent-visible adaptive_dev only!)
PHASE20_SELECTION_WEIGHTS: dict[str, float] = {
    "natural_adaptive_dev_fast": 0.45,
    "synthetic_unseen_adaptive_dev_fast": 0.35,
    "hist_phase13_search": 0.20,
}

PHASE20_FULL_DEV_WEIGHTS: dict[str, float] = {
    "natural_adaptive_dev": 0.45,
    "synthetic_unseen_dev": 0.35,
    "hist_phase13_search": 0.20,
}

_NUM_PRICE_RE = re.compile(r"\b\d{1,3}(?:[.,]\d{3})+\b|\b\d{4,}\b")


def phase20_selection_digest(selection: dict[str, Any]) -> str:
    payload = {key: value for key, value in selection.items() if key != "selection_lock_sha256"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def verify_phase20_selection_lock(path: Path, protocol_path: Path) -> dict[str, Any]:
    selection = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(selection, dict)
        or selection.get("schema_version") != "phase20-selection-lock-v1"
        or selection.get("selection_frozen") is not True
        or selection.get("canonical_test_accessed") is not False
        or selection.get("selection_lock_sha256") != phase20_selection_digest(selection)
        or selection.get("protocol_lock_sha256") != sha256_file(protocol_path)
    ):
        raise ValueError(f"Invalid Phase 20 selection lock: {path}")
    return selection


def compute_phase20_step_lr(
    global_step: int,
    *,
    base_lr: float = 6e-5,
    lr_override: float | None = None,
    block_step: int = 0,
    block_steps: int = PHASE20_UPDATES_PER_BLOCK,
    warmup_steps: int = PHASE20_WARMUP_UPDATES,
    total_steps: int = PHASE20_TOTAL_UPDATES,
) -> float:
    """Compute exact step LR across 8 blocks (1,200 updates) or bounded block-level override.

    Fixes Phase 18 BUG-03 where total_steps was hardcoded to 600.
    """
    if lr_override is None:
        return base_lr * lr_multiplier(global_step, warmup_steps=warmup_steps, total_steps=total_steps)
    progress = block_step / max(1, block_steps)
    factor = 0.85 + 0.15 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return max(1e-5, min(1e-4, lr_override * factor))


def _norm_doc_sha(text: str) -> str:
    return hashlib.sha256(normalize_doc_text(text).encode("utf-8")).hexdigest()


def _parse_int_price(token: str) -> int | None:
    cleaned = token.replace(".", "").replace(",", "")
    if cleaned.isdigit():
        return int(cleaned)
    return None


def _is_cord_row_shift_corrupted(row: dict[str, Any]) -> bool:
    """Detect CORD-v2 OCR row-shift corruptions where a conflicting price >= 500 sits on the item line."""
    if row.get("source_dataset") != "naver-clova-ix/cord-v2":
        return False
    if row.get("field_name") != "item_extended_price":
        return False
    val = row.get("expected_value")
    if not isinstance(val, (int, float)) or val < 500:
        return False
    gold_int = int(round(float(val)))
    instr = str(row.get("field_instructions", ""))
    # Extract item name from field_instructions ("... for '<item>' ..." or '"<item>"')
    m = re.search(r"['\"]([^'\"]{3,60})['\"]", instr)
    if not m:
        return False
    item_name = m.group(1).strip().lower()
    doc = str(row.get("document_text", ""))
    for line in doc.splitlines():
        if item_name in line.lower():
            prices = [p for tok in _NUM_PRICE_RE.findall(line) if (p := _parse_int_price(tok)) is not None and p >= 500]
            if prices and gold_int not in prices:
                return True
    return False


def _is_tydi_offset_or_paren_corrupted(row: dict[str, Any]) -> bool:
    """Identify the 22 TyDi QA rows with coincidental UTF-8 byte slicing, negative shift, or broken parens."""
    if row.get("source_dataset") != "google-research-datasets/tydiqa":
        return False
    prov = row.get("provenance") or {}
    mode = str(prov.get("offset_repair_method", ""))
    if mode == "utf8_byte_exact":
        return True
    raw_start = prov.get("raw_answer_start")
    rep_start = prov.get("repaired_answer_start")
    if isinstance(raw_start, int) and isinstance(rep_start, int) and raw_start < rep_start:
        return True
    val = row.get("expected_value")
    if isinstance(val, str):
        s = val.strip()
        if s.startswith(("(", ")", ",", ";", ":")) and s.count("(") != s.count(")"):
            return True
    return False


def build_phase20_semantic_quarantine(
    root: Path,
    *,
    reservoir_files: tuple[str, ...] = (
        "data/phase19/reservoir/A_historical_admitted.jsonl",
        "data/phase19/reservoir/B_forge_v2_synthetic.jsonl",
        "data/phase19/reservoir/C_natural_upstream_human.jsonl",
        "data/phase19/reservoir/D_natural_verified_generated.jsonl",
    ),
    eval_file: str = "data/phase19/eval/fresh_natural_eval.jsonl",
) -> dict[str, Any]:
    """Compute semantic-only Phase 20 quarantines across Phase 19 reservoir & eval files.

    Educational-research policy: does NOT block clean datasets solely on license paperwork
    (GuideX and clean TyDi QA are preserved!), while strictly removing genuine semantic defects,
    fabricated missingness, spurious numeric collisions, OCR row-shift corruptions, and
    cross-category A<->C SQuAD duplicates.
    """
    quarantined_slot_keys: dict[str, list[list[str]]] = defaultdict(list)
    quarantined_record_ids: set[str] = set()
    quarantined_doc_ids: set[str] = set()
    reason_counts: Counter[str] = Counter()

    # Pass 1: Collect normalized (doc_sha, field_instructions) from C_natural_upstream_human SQuAD rows
    # so we deduplicate overlapping A_historical_admitted SQuAD passages cleanly without losing C copies.
    c_squad_doc_hashes: set[str] = set()
    c_path = root / "data/phase19/reservoir/C_natural_upstream_human.jsonl"
    if c_path.exists():
        for row in iter_jsonl_streaming(c_path):
            if row.get("source_dataset") == "rajpurkar/squad_v2":
                c_squad_doc_hashes.add(_norm_doc_sha(str(row.get("document_text", ""))))

    # Pass 2: Scan reservoir + fresh_natural_eval for semantic defects
    cord_bad_doc_ids: set[str] = set()
    scan_paths = [root / rel for rel in reservoir_files]
    eval_path = root / eval_file
    if eval_path.exists():
        scan_paths.append(eval_path)

    # First identify CORD row-shift parent documents so all slots on corrupted receipts are quarantined together
    for path in scan_paths:
        if not path.exists():
            continue
        for row in iter_jsonl_streaming(path):
            if _is_cord_row_shift_corrupted(row):
                cord_bad_doc_ids.add(str(row["document_id"]))

    seen_keys: set[tuple[str, str]] = set()
    for path in scan_paths:
        if not path.exists():
            continue
        is_hist_a = path.name == "A_historical_admitted.jsonl"
        for row in iter_jsonl_streaming(path):
            rec_id = str(row["record_id"])
            fname = str(row["field_name"])
            key = (rec_id, fname)
            if key in seen_keys:
                continue
            src = str(row.get("source_dataset", ""))
            ftype = str(row.get("field_type", ""))
            obs = str(row.get("observability_state", ""))
            prov = row.get("provenance") or {}
            reason: str | None = None

            # 1. BoolQ fabricated zero-overlap missing rows (432 rows)
            if src == "google/boolq" and obs == "missing":
                reason = "boolq_fabricated_missing"
            # 2. BoolQ false without explicit negation cue (~666 rows)
            elif src == "google/boolq" and obs == "false":
                res = verify_record(row)
                if "boolean_false_without_explicit_negation_cue" in res.warnings:
                    reason = "boolq_false_without_negation_cue"
            # 3. DROP spurious/computed numeric rows (1,300 rows)
            elif src == "ucinlp/drop" and ftype == "number":
                reason = "drop_spurious_or_arithmetic_numeric"
            # 4. TyDi QA coincidental UTF-8 byte-slice / negative-shift / unmatched-paren rows (22 rows)
            elif _is_tydi_offset_or_paren_corrupted(row):
                reason = "tydi_offset_or_paren_defect"
            # 5. CORD-v2 OCR row-shift corrupted receipts
            elif src == "naver-clova-ix/cord-v2" and str(row.get("document_id", "")) in cord_bad_doc_ids:
                reason = "cord_ocr_row_shift_receipt"
            # 6. MultiSpanQA Redundant synonym-list rows (49 rows)
            elif src == "nc33/MultiSpanQA" and str(prov.get("structure", "")) == "Redundant":
                reason = "multispanqa_redundant_synonym_list"
            # 7. Historical A_historical_admitted SQuAD passages overlapping C_natural_upstream_human
            elif is_hist_a and src == "rajpurkar/squad_v2":
                if _norm_doc_sha(str(row.get("document_text", ""))) in c_squad_doc_hashes:
                    reason = "squad_a_vs_c_duplicate_passage"

            if reason is not None:
                seen_keys.add(key)
                quarantined_slot_keys[reason].append([rec_id, fname])
                reason_counts[reason] += 1
                if reason in {
                    "boolq_fabricated_missing",
                    "boolq_false_without_negation_cue",
                    "drop_spurious_or_arithmetic_numeric",
                    "tydi_offset_or_paren_defect",
                    "multispanqa_redundant_synonym_list",
                }:
                    quarantined_record_ids.add(rec_id)
                elif reason == "cord_ocr_row_shift_receipt":
                    quarantined_doc_ids.add(str(row["document_id"]))

    all_slot_pairs = [pair for pairs in quarantined_slot_keys.values() for pair in pairs]
    return {
        "schema_version": "phase20-data-assurance-quarantine-v1",
        "policy": "semantic_quality_and_leakage_only_educational_research",
        "license_blocks_applied": False,
        "preserved_sources_note": (
            "GuideX, clean TyDi QA, QASPER, MultiSpanQA (non-Redundant), CORD-v2 (clean receipts), "
            "DROP (date/list/text), BoolQ (clean true + negation-cued false), SQuAD v2, TimeQA, "
            "extract-0, and 100% of Forge v2 are retained for educational research."
        ),
        "reason_counts": dict(sorted(reason_counts.items())),
        "total_quarantined_slots": len(all_slot_pairs),
        "quarantined_cord_doc_ids_count": len(cord_bad_doc_ids),
        "source_datasets": [],
        "family_keys": [],
        "document_ids": sorted(quarantined_doc_ids),
        "record_ids": sorted(quarantined_record_ids),
        "slot_keys": all_slot_pairs,
        "slot_keys_by_reason": dict(sorted(quarantined_slot_keys.items())),
        "mining_excluded_families": sorted(PHASE20_MINING_EXCLUDED_FAMILIES),
    }


def load_quarantined_slot_keys(manifest_path: Path) -> frozenset[tuple[str, str]]:
    """Load `(record_id, field_name)` tuples to exclude from Phase 20 training schedules."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return frozenset((str(pair[0]), str(pair[1])) for pair in data.get("slot_keys", []))


def compute_ece(scored_rows: list[dict[str, Any]], *, n_bins: int = 10) -> float | None:
    """Compute Expected Calibration Error (ECE) over rows with valid numeric confidence."""
    pts = [
        (float(r["confidence"]), 1.0 if r.get("correct") else 0.0)
        for r in scored_rows
        if r.get("confidence") is not None
    ]
    if not pts:
        return None
    ece = 0.0
    n = len(pts)
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        bucket = [p for p in pts if (lo <= p[0] <= hi if b == n_bins - 1 else lo <= p[0] < hi)]
        if not bucket:
            continue
        avg_conf = sum(p[0] for p in bucket) / len(bucket)
        avg_acc = sum(p[1] for p in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_acc - avg_conf)
    return round(ece, 6)


def summarize_phase20_extended_metrics(scored_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Phase 20 Section 6 extended breakdowns: per-language, per-skill, list completeness,
    nested object association, boolean polarity, joint value/evidence, and calibration ECE."""
    by_lang: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0})
    by_skill: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0})
    by_source: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0})

    list_exact = 0
    list_total = 0
    list_f1_sum = 0.0
    list_recall_sum = 0.0
    list_prec_sum = 0.0

    obj_total = 0
    obj_exact = 0
    obj_key_match_sum = 0.0
    obj_key_total = 0

    bool_true_t = bool_true_c = 0
    bool_false_t = bool_false_c = 0
    bool_miss_t = bool_miss_c = 0

    for r in scored_rows:
        ok = bool(r.get("correct"))
        lang = str(r.get("language", "en"))
        skill = str(r.get("semantic_skill", "general_extraction"))
        src = str(r.get("source", "unknown"))

        by_lang[lang]["total"] += 1
        by_lang[lang]["correct"] += int(ok)
        by_skill[skill]["total"] += 1
        by_skill[skill]["correct"] += int(ok)
        by_source[src]["total"] += 1
        by_source[src]["correct"] += int(ok)

        ftype = str(r.get("type", ""))
        gval = r.get("gold_value")
        pval = r.get("pred_value")
        gstat = str(r.get("gold_status", ""))

        if ftype == "boolean":
            if gstat in {"missing", "explicit_null"} or gval is None:
                bool_miss_t += 1
                bool_miss_c += int(ok)
            elif gval is True:
                bool_true_t += 1
                bool_true_c += int(ok)
            elif gval is False:
                bool_false_t += 1
                bool_false_c += int(ok)

        if ftype == "list" and isinstance(gval, list) and len(gval) > 0:
            list_total += 1
            if ok:
                list_exact += 1
            g_set = Counter(json.dumps(x, sort_keys=True, ensure_ascii=False).casefold() for x in gval)
            p_set = (
                Counter(json.dumps(x, sort_keys=True, ensure_ascii=False).casefold() for x in pval)
                if isinstance(pval, list)
                else Counter()
            )
            overlap = sum((g_set & p_set).values())
            g_n = sum(g_set.values())
            p_n = sum(p_set.values())
            rec = overlap / g_n if g_n else 0.0
            prec = overlap / p_n if p_n else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            list_recall_sum += rec
            list_prec_sum += prec
            list_f1_sum += f1

        if ftype == "object" and isinstance(gval, dict) and len(gval) > 0:
            obj_total += 1
            if ok:
                obj_exact += 1
            pdict = pval if isinstance(pval, dict) else {}
            for k, v in gval.items():
                obj_key_total += 1
                if k in pdict and json.dumps(pdict[k], sort_keys=True) == json.dumps(v, sort_keys=True):
                    obj_key_match_sum += 1.0

    def _fmt(d: dict[str, dict[str, int]]) -> dict[str, dict[str, Any]]:
        return {
            k: {
                "total": v["total"],
                "correct": v["correct"],
                "accuracy": round(v["correct"] / v["total"], 4) if v["total"] else None,
            }
            for k, v in sorted(d.items())
        }

    return {
        "by_language": _fmt(by_lang),
        "by_semantic_skill": _fmt(by_skill),
        "by_source": _fmt(by_source),
        "boolean_polarity": {
            "true": {
                "total": bool_true_t,
                "correct": bool_true_c,
                "accuracy": round(bool_true_c / bool_true_t, 4) if bool_true_t else None,
            },
            "false": {
                "total": bool_false_t,
                "correct": bool_false_c,
                "accuracy": round(bool_false_c / bool_false_t, 4) if bool_false_t else None,
            },
            "missing": {
                "total": bool_miss_t,
                "correct": bool_miss_c,
                "accuracy": round(bool_miss_c / bool_miss_t, 4) if bool_miss_t else None,
            },
        },
        "list_completeness": {
            "non_empty_lists": list_total,
            "exact_match_rate": round(list_exact / list_total, 4) if list_total else None,
            "mean_item_recall": round(list_recall_sum / list_total, 4) if list_total else None,
            "mean_item_precision": round(list_prec_sum / list_total, 4) if list_total else None,
            "mean_item_f1": round(list_f1_sum / list_total, 4) if list_total else None,
        },
        "nested_object_association": {
            "non_empty_objects": obj_total,
            "exact_match_rate": round(obj_exact / obj_total, 4) if obj_total else None,
            "subkey_exact_accuracy": round(obj_key_match_sum / obj_key_total, 4) if obj_key_total else None,
            "subkeys_total": obj_key_total,
        },
        "ece_10bin": compute_ece(scored_rows, n_bins=10),
    }


def verify_phase19_reservoir_hashes(root: Path) -> dict[str, Any]:
    """Verify frozen Phase 19 reservoir file SHA-256 digests against artifacts/phase19_reservoir_manifest.json."""
    manifest = json.loads((root / "artifacts/phase19_reservoir_manifest.json").read_text(encoding="utf-8"))
    results: dict[str, Any] = {}
    mismatches = 0
    for cat, info in manifest["categories"].items():
        jpath = root / info["jsonl"]
        actual = sha256_file(jpath)
        ok = actual == info["jsonl_sha256"]
        if not ok:
            mismatches += 1
        results[cat] = {"jsonl": info["jsonl"], "expected": info["jsonl_sha256"], "actual": actual, "ok": ok}
    return {"hash_mismatches": mismatches, "categories": results}
