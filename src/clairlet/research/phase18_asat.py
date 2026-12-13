"""Phase 18 ASAT telemetry, failure taxonomy, allowlist validator, decision ledger, and Arm R policy.

All components are pure Python (zero PyTorch dependency) so they are fully unit-tested on CPU
and strictly enforce bounded adaptive interventions at checkpoint boundaries.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from clairlet.research.phase17_schedules import PHASE17_TYPES, row_key, type_status
from clairlet.research.phase18_data import PHASE18_PROTOCOL_POLICY

FAILURE_CATEGORIES: tuple[str, ...] = (
    "incorrect_field_interpretation",
    "false_missingness",
    "false_presence",
    "wrong_competing_candidate",
    "superseded_value",
    "incorrect_boolean_negation",
    "incorrect_numerical_scale",
    "date_format_or_normalization_error",
    "missing_list_member",
    "merged_list_members",
    "incorrect_object_association",
    "unsupported_reference_label",
    "duration_or_time_format_error",
    "schema_or_truncation_error",
)

ALLOWED_ACTIONS: tuple[str, ...] = ("continue", "early_stop", "rollback_and_continue")
ALLOWED_CURRICULUM_ORDERINGS: tuple[str, ...] = ("interleaved", "easy_to_hard", "hard_first")
FORBIDDEN_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "backbone",
        "model_id",
        "model_revision",
        "lora_r",
        "lora_alpha",
        "lora_dropout",
        "target_modules",
        "date_route",
        "duration_route",
        "enable_deterministic_lists",
        "boolean_prompt_mode",
        "list_cap_policy",
        "output_schema",
        "eval_metrics",
        "release_criteria",
        "inference_architecture",
    }
)

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _digits_only(value: Any) -> str:
    return "".join(ch for ch in str(value) if ch.isdigit())


def _is_valid_calendar_iso_date(val: Any) -> bool:
    if not isinstance(val, str) or not _ISO_DATE_RE.match(val):
        return False
    y, m, d = int(val[:4]), int(val[5:7]), int(val[8:10])
    return 1900 <= y <= 2100 and 1 <= m <= 12 and 1 <= d <= 31


def classify_slot_failure(
    *,
    field_type: str,
    gold_status: str,
    gold_value: Any,
    pred_status: str,
    pred_value: Any,
    valid: bool,
    finish: str | None = None,
    source_dataset: str = "",
) -> str:
    """Deterministic Section 7 taxonomy classifier for failed extraction slots."""
    if not valid or finish == "cap":
        return "schema_or_truncation_error"
    gold_absent = gold_status in {"missing", "explicit_null"} or gold_value is None
    pred_absent = pred_status in {"missing", "explicit_null", "null"} or pred_value is None
    if (not gold_absent) and pred_absent:
        return "false_missingness"
    if gold_absent and (not pred_absent):
        return "false_presence"

    if field_type == "boolean":
        return "incorrect_boolean_negation"
    if field_type == "date":
        if not _is_valid_calendar_iso_date(pred_value):
            return "date_format_or_normalization_error"
        if sorted(_digits_only(pred_value)) == sorted(_digits_only(gold_value)):
            return "date_format_or_normalization_error"
        return "wrong_competing_candidate"
    if field_type in {"duration", "time"}:
        return "duration_or_time_format_error"
    if field_type == "number":
        try:
            g = float(gold_value)
            p = float(pred_value)
            if g != 0 and p != 0:
                ratio = abs(p / g)
                if any(abs(ratio - f) < 1e-3 for f in (10.0, 100.0, 1000.0, 0.1, 0.01, 0.001)):
                    return "incorrect_numerical_scale"
        except (TypeError, ValueError):
            pass
        if "counterfactual" in source_dataset or "supersed" in source_dataset:
            return "superseded_value"
        return "wrong_competing_candidate"
    if field_type == "list":
        if isinstance(gold_value, list) and isinstance(pred_value, list):
            if len(pred_value) < len(gold_value):
                # Check if predicted single item contains multiple gold items concatenated
                joined_pred = " ".join(str(x).casefold() for x in pred_value)
                contained = sum(1 for item in gold_value if str(item).casefold() in joined_pred)
                if contained >= 2 and len(pred_value) == 1:
                    return "merged_list_members"
                return "missing_list_member"
            return "incorrect_field_interpretation"
        return "merged_list_members"
    if field_type == "object":
        return "incorrect_object_association"
    if "counterfactual" in source_dataset or "supersed" in source_dataset:
        return "superseded_value"
    return "incorrect_field_interpretation"


def compute_date_and_list_diagnostics(scored_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute specialized Section 5 date-normalization and list-completeness diagnostics."""
    date_rows = [r for r in scored_rows if r["type"] == "date"]
    date_errors = [r for r in date_rows if not r["correct"]]
    date_format_reordered = 0
    date_wrong_candidate = 0
    date_false_missing = 0
    for r in date_errors:
        cat = classify_slot_failure(
            field_type="date",
            gold_status=str(r["gold_status"]),
            gold_value=r["gold_value"],
            pred_status=str(r["pred_status"]),
            pred_value=r["pred_value"],
            valid=bool(r["valid"]),
            finish=r.get("finish"),
        )
        if cat == "date_format_or_normalization_error":
            date_format_reordered += 1
        elif cat == "false_missingness":
            date_false_missing += 1
        else:
            date_wrong_candidate += 1

    list_rows = [r for r in scored_rows if r["type"] == "list"]
    list_errors = [r for r in list_rows if not r["correct"]]
    list_merged = 0
    list_missing_member = 0
    list_other = 0
    member_recalls: list[float] = []
    member_precisions: list[float] = []
    for r in list_rows:
        g = r["gold_value"]
        p = r["pred_value"]
        if isinstance(g, list) and g:
            g_set = {" ".join(str(x).split()).casefold() for x in g}
            p_set = (
                {" ".join(str(x).split()).casefold() for x in p}
                if isinstance(p, list)
                else set()
            )
            hits = len(g_set & p_set)
            member_recalls.append(hits / len(g_set))
            member_precisions.append(hits / len(p_set) if p_set else 0.0)
    for r in list_errors:
        cat = classify_slot_failure(
            field_type="list",
            gold_status=str(r["gold_status"]),
            gold_value=r["gold_value"],
            pred_status=str(r["pred_status"]),
            pred_value=r["pred_value"],
            valid=bool(r["valid"]),
            finish=r.get("finish"),
        )
        if cat == "merged_list_members":
            list_merged += 1
        elif cat == "missing_list_member":
            list_missing_member += 1
        else:
            list_other += 1

    return {
        "date": {
            "total": len(date_rows),
            "correct": len(date_rows) - len(date_errors),
            "accuracy": (len(date_rows) - len(date_errors)) / len(date_rows) if date_rows else None,
            "errors_total": len(date_errors),
            "format_or_reordered_digit_errors": date_format_reordered,
            "wrong_candidate_errors": date_wrong_candidate,
            "false_missing_errors": date_false_missing,
        },
        "list": {
            "total": len(list_rows),
            "correct": len(list_rows) - len(list_errors),
            "accuracy": (len(list_rows) - len(list_errors)) / len(list_rows) if list_rows else None,
            "errors_total": len(list_errors),
            "merged_member_errors": list_merged,
            "missing_member_errors": list_missing_member,
            "other_errors": list_other,
            "mean_member_recall": (
                round(sum(member_recalls) / len(member_recalls), 4) if member_recalls else None
            ),
            "mean_member_precision": (
                round(sum(member_precisions) / len(member_precisions), 4) if member_precisions else None
            ),
        },
    }


def compute_confidence_auroc(scored_rows: list[dict[str, Any]]) -> float | None:
    """Compute Mann-Whitney AUROC of `confidence` for distinguishing correct vs incorrect slots."""
    pairs = [
        (float(r["confidence"]), 1 if r["correct"] else 0)
        for r in scored_rows
        if r.get("confidence") is not None
    ]
    pos = [c for c, y in pairs if y == 1]
    neg = [c for c, y in pairs if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for cp in pos:
        for cn in neg:
            if cp > cn:
                wins += 1.0
            elif cp == cn:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def validate_intervention_proposal(
    proposal: dict[str, Any],
    *,
    valid_mining_rows: dict[tuple[str, str], dict[str, Any]],
    valid_train_rows: dict[tuple[str, str], dict[str, Any]],
    forbidden_eval_families: set[str],
    prior_slot_usage: Counter[tuple[str, str]],
    available_rollback_checkpoints: list[str],
    policy: dict[str, Any] = PHASE18_PROTOCOL_POLICY,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Strictly validate a structured Section 9 intervention proposal against the allowlist.

    Returns `(accepted, errors, sanitized_config_changes)`.
    """
    errors: list[str] = []
    required_top = (
        "checkpoint_id",
        "observed_problem",
        "supporting_metrics",
        "representative_failure_ids",
        "hypothesis",
        "proposed_action",
        "config_changes",
        "expected_benefit",
        "potential_regressions",
        "verification_requirements",
        "rollback_conditions",
        "estimated_resource_cost",
    )
    for field in required_top:
        if field not in proposal or proposal[field] in (None, ""):
            if field == "representative_failure_ids" and isinstance(proposal.get(field), list):
                continue
            errors.append(f"Missing required proposal field: {field}")

    action = str(proposal.get("proposed_action", ""))
    if action not in ALLOWED_ACTIONS:
        errors.append(f"Disallowed proposed_action={action!r}; allowed={ALLOWED_ACTIONS}")

    if action == "rollback_and_continue":
        rb_target = proposal.get("rollback_checkpoint_id")
        if not rb_target or str(rb_target) not in set(available_rollback_checkpoints):
            errors.append(
                f"Invalid rollback_checkpoint_id={rb_target!r}; available={available_rollback_checkpoints}"
            )

    raw_cfg = proposal.get("config_changes")
    if not isinstance(raw_cfg, dict):
        errors.append("config_changes must be a dict")
        return False, errors, {}

    # Reject any forbidden architectural/contract/eval changes
    forbidden_hits = sorted(set(raw_cfg.keys()) & FORBIDDEN_CONFIG_KEYS)
    if forbidden_hits:
        errors.append(f"Forbidden config_changes keys attempted: {forbidden_hits}")

    allowed_cfg_keys = {
        "natural_fraction",
        "learning_rate",
        "type_multipliers",
        "missing_target_fraction",
        "curriculum_ordering",
        "admitted_mining_ids",
        "admit_skills",
        "targeted_replay_ids",
        "primary_intervention",
        "notes",
    }
    unknown_keys = sorted(set(raw_cfg.keys()) - allowed_cfg_keys - FORBIDDEN_CONFIG_KEYS)
    if unknown_keys:
        errors.append(f"Unknown config_changes keys outside allowlist: {unknown_keys}")

    sanitized: dict[str, Any] = {}

    # 1. natural_fraction ∈ [0.075, 0.50] (ensuring protected typed core >= 50%)
    nat_lo, nat_hi = policy["allowed_natural_fraction_range"]
    nat_frac = float(raw_cfg.get("natural_fraction", 0.25))
    if not (nat_lo - 1e-9 <= nat_frac <= nat_hi + 1e-9):
        errors.append(f"natural_fraction={nat_frac} outside [{nat_lo}, {nat_hi}]")
    if 1.0 - nat_frac < float(policy["protected_typed_core_min_fraction"]) - 1e-9:
        errors.append("natural_fraction breaches protected_typed_core_min_fraction")
    sanitized["natural_fraction"] = round(nat_frac, 4)

    # 2. learning_rate ∈ [1e-5, 1e-4]
    lr_lo, lr_hi = policy["allowed_lr_range"]
    if "learning_rate" in raw_cfg and raw_cfg["learning_rate"] is not None:
        lr = float(raw_cfg["learning_rate"])
        if not (lr_lo - 1e-12 <= lr <= lr_hi + 1e-12):
            errors.append(f"learning_rate={lr} outside [{lr_lo}, {lr_hi}]")
        sanitized["learning_rate"] = lr
    else:
        sanitized["learning_rate"] = None

    # 3. type_multipliers ∈ [0.5, 3.0]
    tm_lo, tm_hi = policy["allowed_type_multiplier_range"]
    tm_raw = raw_cfg.get("type_multipliers") or {}
    if not isinstance(tm_raw, dict):
        errors.append("type_multipliers must be a dict")
        tm_clean: dict[str, float] = {}
    else:
        tm_clean = {}
        for k, v in tm_raw.items():
            if k not in PHASE17_TYPES:
                errors.append(f"Unknown field type in type_multipliers: {k!r}")
                continue
            fv = float(v)
            if not (tm_lo - 1e-9 <= fv <= tm_hi + 1e-9):
                errors.append(f"type_multiplier[{k}]={fv} outside [{tm_lo}, {tm_hi}]")
                continue
            tm_clean[k] = round(fv, 3)
    sanitized["type_multipliers"] = tm_clean

    # 4. missing_target_fraction ∈ [0.02, 0.15]
    ms_lo, ms_hi = policy["allowed_missing_fraction_range"]
    if "missing_target_fraction" in raw_cfg and raw_cfg["missing_target_fraction"] is not None:
        ms = float(raw_cfg["missing_target_fraction"])
        if not (ms_lo - 1e-9 <= ms <= ms_hi + 1e-9):
            errors.append(f"missing_target_fraction={ms} outside [{ms_lo}, {ms_hi}]")
        sanitized["missing_target_fraction"] = round(ms, 4)
    else:
        sanitized["missing_target_fraction"] = None

    # 5. curriculum_ordering
    ordering = str(raw_cfg.get("curriculum_ordering", "interleaved"))
    if ordering not in ALLOWED_CURRICULUM_ORDERINGS:
        errors.append(f"curriculum_ordering={ordering!r} not in {ALLOWED_CURRICULUM_ORDERINGS}")
    sanitized["curriculum_ordering"] = ordering

    # 6. admitted_mining_ids & targeted_replay_ids verification
    max_repeats = int(policy["max_slot_repeats_across_blocks"])
    max_admit_tok = int(policy["max_admitted_mining_tokens_per_block"])
    max_replay_tok = int(policy["max_targeted_replay_tokens_per_block"])

    def _parse_slot_id(item: Any) -> tuple[str, str] | None:
        if isinstance(item, str) and "::" in item:
            a, b = item.split("::", 1)
            return a, b
        if isinstance(item, (list, tuple)) and len(item) == 2:
            return str(item[0]), str(item[1])
        return None

    admitted_ids: list[str] = []
    admitted_toks = 0
    for item in raw_cfg.get("admitted_mining_ids") or []:
        key = _parse_slot_id(item)
        if key is None or key not in valid_mining_rows:
            errors.append(f"admitted_mining_id not in verified mining pool: {item!r}")
            continue
        row = valid_mining_rows[key]
        if str(row["family_key"]) in forbidden_eval_families:
            errors.append(f"admitted_mining_id leaks forbidden eval family: {item!r}")
            continue
        if prior_slot_usage[key] >= max_repeats:
            errors.append(f"admitted_mining_id exceeds max_slot_repeats ({max_repeats}): {item!r}")
            continue
        admitted_toks += int(row["supervised_tokens"])
        admitted_ids.append(f"{key[0]}::{key[1]}")
    if admitted_toks > max_admit_tok:
        errors.append(f"admitted_mining_ids total tokens {admitted_toks} > cap {max_admit_tok}")
    sanitized["admitted_mining_ids"] = admitted_ids

    # Skill-based verified mining admission requests
    admit_skills_clean: list[dict[str, Any]] = []
    skill_tok_budget = admitted_toks
    for req in raw_cfg.get("admit_skills") or []:
        if not isinstance(req, dict):
            errors.append("Each admit_skills entry must be a dict")
            continue
        ftype = str(req.get("field_type", ""))
        if ftype not in PHASE17_TYPES:
            errors.append(f"Invalid admit_skills.field_type: {ftype!r}")
            continue
        status = req.get("expected_status")
        if status is not None and str(status) not in {"present", "missing", "true", "false"}:
            errors.append(f"Invalid admit_skills.expected_status: {status!r}")
            continue
        src_pref = str(req.get("source_preference", "any"))
        if src_pref not in {"any", "synthetic", "natural", "publisher"}:
            errors.append(f"Invalid admit_skills.source_preference: {src_pref!r}")
            continue
        mtok = int(req.get("max_tokens", 0))
        if mtok <= 0 or mtok > max_admit_tok:
            errors.append(f"Invalid admit_skills.max_tokens: {mtok}")
            continue
        skill_tok_budget += mtok
        admit_skills_clean.append(
            {
                "field_type": ftype,
                "expected_status": str(status) if status is not None else None,
                "source_preference": src_pref,
                "max_tokens": mtok,
            }
        )
    if skill_tok_budget > max_admit_tok:
        errors.append(
            f"Combined mining admission token request ({skill_tok_budget}) exceeds cap ({max_admit_tok})"
        )
    sanitized["admit_skills"] = admit_skills_clean

    replay_ids: list[str] = []
    replay_toks = 0
    for item in raw_cfg.get("targeted_replay_ids") or []:
        key = _parse_slot_id(item)
        if key is None or key not in valid_train_rows:
            errors.append(f"targeted_replay_id not in verified training pool: {item!r}")
            continue
        row = valid_train_rows[key]
        if str(row["family_key"]) in forbidden_eval_families:
            errors.append(f"targeted_replay_id leaks forbidden eval family: {item!r}")
            continue
        if prior_slot_usage[key] >= max_repeats:
            errors.append(f"targeted_replay_id exceeds max_slot_repeats ({max_repeats}): {item!r}")
            continue
        replay_toks += int(row["supervised_tokens"])
        replay_ids.append(f"{key[0]}::{key[1]}")
    if replay_toks > max_replay_tok:
        errors.append(f"targeted_replay_ids total tokens {replay_toks} > cap {max_replay_tok}")
    sanitized["targeted_replay_ids"] = replay_ids
    sanitized["primary_intervention"] = str(raw_cfg.get("primary_intervention", "unspecified"))
    if "notes" in raw_cfg:
        sanitized["notes"] = str(raw_cfg["notes"])

    return len(errors) == 0, errors, sanitized


class DecisionLedger:
    """Append-only, SHA-256 hash-chained JSON ledger for all Phase 18 adaptive decisions."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def _load(self) -> dict[str, Any]:
        if self.path.exists():
            return json.loads(self.path.read_text(encoding="utf-8"))
        return {
            "phase": 18,
            "extension": "ASAT",
            "schema_version": "decision-ledger-1.0",
            "entries": [],
        }

    def append(self, record: dict[str, Any]) -> dict[str, Any]:
        data = self._load()
        entries: list[dict[str, Any]] = data["entries"]
        prev_hash = entries[-1]["entry_sha256"] if entries else "0" * 64
        entry_body = {
            "entry_id": len(entries) + 1,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "prev_entry_sha256": prev_hash,
            **record,
        }
        canonical = json.dumps(entry_body, sort_keys=True, ensure_ascii=False).encode("utf-8")
        entry_body["entry_sha256"] = hashlib.sha256(canonical).hexdigest()
        entries.append(entry_body)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return entry_body

    def verify_chain(self) -> bool:
        data = self._load()
        prev_hash = "0" * 64
        for idx, entry in enumerate(data["entries"], 1):
            if entry["entry_id"] != idx or entry["prev_entry_sha256"] != prev_hash:
                return False
            claimed = entry["entry_sha256"]
            body = {k: v for k, v in entry.items() if k != "entry_sha256"}
            recomputed = hashlib.sha256(
                json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            if claimed != recomputed:
                return False
            prev_hash = claimed
        return True


def propose_rule_based_intervention(
    *,
    checkpoint_id: str,
    completed_block: int,
    next_block: int,
    current_natural_fraction: float,
    current_lr: float,
    dev_metrics: dict[str, Any],
    prev_dev_metrics: dict[str, Any] | None,
    mining_summary: dict[str, Any],
) -> dict[str, Any]:
    """Deterministic rule-based adaptive policy (Arm R) with ZERO frontier LLM calls.

    Provides an apples-to-apples non-LLM baseline under the exact same allowlist validator:
    - Increases `type_multipliers` for the bottom 2–3 underperforming extraction types on
      `adaptive_dev` (below 0.85 accuracy).
    - Adjusts `natural_fraction` within `[0.15, 0.40]` based on SQuAD search accuracy vs
      Phase 13 typed stability.
    - Reduces LR by 0.75x if held-out dev loss rose relative to the previous block.
    - Admits up to 1,200 tokens of unseen `mining_reserve` slots matching the weakest types.
    """
    p13_by_type = dev_metrics.get("phase13_search", {}).get("by_type", {})
    squad_acc = float(dev_metrics.get("squad_search", {}).get("accuracy") or 0.0)
    p13_acc = float(dev_metrics.get("phase13_search", {}).get("accuracy") or 0.0)
    hotpot_acc = float(dev_metrics.get("phase14_hotpot_search", {}).get("accuracy") or 0.0)
    cur_dev_loss = dev_metrics.get("held_out_dev_loss")
    prev_dev_loss = prev_dev_metrics.get("held_out_dev_loss") if prev_dev_metrics else None

    # Rank underperforming types on adaptive dev
    type_accs: list[tuple[float, str]] = []
    for ftype, stats in p13_by_type.items():
        if ftype in PHASE17_TYPES and stats.get("total", 0) > 0 and stats.get("accuracy") is not None:
            type_accs.append((float(stats["accuracy"]), ftype))
    type_accs.sort()

    multipliers: dict[str, float] = {}
    admit_skills: list[dict[str, Any]] = []
    weak_types: list[str] = []
    for acc, ftype in type_accs[:3]:
        if acc < 0.85:
            weak_types.append(ftype)
            boost = min(2.5, round(1.0 + 2.0 * (0.85 - acc), 2))
            multipliers[ftype] = max(1.25, boost)
            admit_skills.append(
                {
                    "field_type": ftype,
                    "expected_status": "present",
                    "source_preference": "any",
                    "max_tokens": 400,
                }
            )

    # Adjust natural fraction deterministically
    prev_p13 = float(prev_dev_metrics.get("phase13_search", {}).get("accuracy") or p13_acc) if prev_dev_metrics else p13_acc
    next_nat = current_natural_fraction
    if p13_acc < prev_p13 - 0.02:
        next_nat = max(0.15, round(current_natural_fraction - 0.075, 4))
    elif squad_acc < 0.70 and p13_acc >= prev_p13 - 0.01:
        next_nat = min(0.40, round(current_natural_fraction + 0.05, 4))

    # Optional natural mining admission if SQuAD is lagging
    if squad_acc < 0.70 and len(admit_skills) < 3:
        admit_skills.append(
            {
                "field_type": "text",
                "expected_status": "present",
                "source_preference": "natural",
                "max_tokens": 400,
            }
        )

    # LR adjustment only if dev loss increased
    next_lr: float | None = None
    if cur_dev_loss is not None and prev_dev_loss is not None and float(cur_dev_loss) > float(prev_dev_loss) + 0.005:
        next_lr = max(1e-5, round(current_lr * 0.75, 8))

    rep_ids = [
        f"{f['record_id']}::{f['field_name']}"
        for f in mining_summary.get("representative_failures", [])[:8]
    ]
    return {
        "checkpoint_id": checkpoint_id,
        "proposer": "rule_based_R",
        "completed_block": completed_block,
        "next_block": next_block,
        "observed_problem": (
            f"Rule-R heuristic detected underperforming adaptive_dev types={weak_types} "
            f"(squad_search={squad_acc:.4f}, hotpot_search={hotpot_acc:.4f}, p13_search={p13_acc:.4f})."
        ),
        "supporting_metrics": {
            "squad_search_acc": round(squad_acc, 4),
            "phase14_hotpot_search_acc": round(hotpot_acc, 4),
            "phase13_search_acc": round(p13_acc, 4),
            "held_out_dev_loss": cur_dev_loss,
            "weak_types": {t: round(a, 4) for a, t in type_accs[:4]},
        },
        "representative_failure_ids": rep_ids,
        "hypothesis": (
            "Mechanically upsampling the lowest-accuracy types and admitting unseen mining slots "
            "for those types improves weak-type recall without requiring LLM reasoning."
        ),
        "proposed_action": "continue",
        "rollback_checkpoint_id": None,
        "config_changes": {
            "primary_intervention": "deterministic_type_resampling",
            "natural_fraction": next_nat,
            "learning_rate": next_lr,
            "type_multipliers": multipliers,
            "missing_target_fraction": None,
            "curriculum_ordering": "interleaved",
            "admitted_mining_ids": [],
            "admit_skills": admit_skills,
            "targeted_replay_ids": [],
        },
        "expected_benefit": f"Lift bottom adaptive-dev types ({weak_types}) while maintaining natural text progress.",
        "potential_regressions": "Mechanical upsampling may over-allocate tokens to noisy types or slightly slow natural text convergence.",
        "verification_requirements": "Verify exact 12,000-token block manifest, zero eval overlap, and adaptive_dev composite after next block.",
        "rollback_conditions": "Rollback if held-out dev loss increases > 0.05 or adaptive_dev composite drops > 3.0 pp.",
        "estimated_resource_cost": "0.113 GPU-h train + 0.065 GPU-h dev eval + 0 frontier LLM calls.",
    }


def summarize_candidate_pool_availability(
    mining_reserve: list[dict[str, Any]],
    mining_probe: list[dict[str, Any]],
    prior_slot_usage: Counter[tuple[str, str]],
    *,
    max_repeats: int = 2,
) -> dict[str, Any]:
    """Build compact summary of remaining verified candidate slots for Sub-agent T."""
    reserve_avail: dict[str, dict[str, int]] = defaultdict(lambda: {"rows": 0, "tokens": 0})
    probe_avail: dict[str, dict[str, int]] = defaultdict(lambda: {"rows": 0, "tokens": 0})
    for row in mining_reserve:
        if prior_slot_usage[row_key(row)] >= max_repeats:
            continue
        kind, st = type_status(row)
        origin = row.get("pool_origin", "unknown")
        bucket = f"{origin}/{kind}/{st}"
        reserve_avail[bucket]["rows"] += 1
        reserve_avail[bucket]["tokens"] += int(row["supervised_tokens"])
    for row in mining_probe:
        if prior_slot_usage[row_key(row)] >= max_repeats:
            continue
        kind, st = type_status(row)
        origin = row.get("pool_origin", "unknown")
        bucket = f"{origin}/{kind}/{st}"
        probe_avail[bucket]["rows"] += 1
        probe_avail[bucket]["tokens"] += int(row["supervised_tokens"])
    return {
        "mining_reserve_available": {k: dict(v) for k, v in sorted(reserve_avail.items())},
        "mining_probe_available": {k: dict(v) for k, v in sorted(probe_avail.items())},
    }
