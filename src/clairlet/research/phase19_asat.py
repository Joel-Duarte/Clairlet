"""Phase 19 ASAT v2: Skill-level adaptive training policy, allowlist validator, and replay.

Directly integrates all Phase 17/18 independent audit findings:
1. Source-aware missingness quotas: separates `synthetic_missing_fraction` from
   `natural_missing_fraction` so tuning natural unanswerables never inflates synthetic
   missing tokens or degrades typed regression false-missingness.
2. Protected typed supervision: enforces a >= 45% non-text typed floor across
   synthetic + natural typed sources and protects boolean polarity balance.
3. Automated early-stopping / dev-loss-nadir rollback trigger: detects consecutive
   `held_out_dev_loss` degradation or `adaptive_dev_composite` regression and emits
   explicit rollback/early-stop recommendations.
4. Skill-level error analysis: aggregates mining failures by `(semantic_skill,
   field_type, failure_category, source_dataset)` so Teacher T & Optimizer O select
   corrective data by underlying semantic skill rather than merely dataset name.
5. Repeat & diversity tracking + hash-chained immutable decision ledger + zero-agent-cost
   frozen curriculum replay across new seeds.
6. Teacher-generated frontier targets remain strictly prohibited unless separately
   authorized and qualified (`teacher_generated_targets_permitted = False`).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from clairlet.data_factory.schema import SEMANTIC_SKILLS, SUPPORTED_FIELD_TYPES
from clairlet.research.phase18_asat import (
    ALLOWED_ACTIONS,
    ALLOWED_CURRICULUM_ORDERINGS,
    FORBIDDEN_CONFIG_KEYS,
    classify_slot_failure,
)

PHASE19_ASAT_POLICY: dict[str, Any] = {
    "version": "phase19-asat-2.0.0",
    "teacher_generated_targets_permitted": False,
    "teacher_mode": "skill_diagnosis_selection_and_supervision_review_only",
    "protected_typed_min_fraction": 0.45,
    "max_text_token_share": 0.45,
    "allowed_reservoir_synthetic_range": [0.25, 0.65],
    "allowed_reservoir_natural_upstream_range": [0.20, 0.60],
    "allowed_reservoir_natural_generated_range": [0.00, 0.30],
    "allowed_synthetic_missing_range": [0.02, 0.08],
    "allowed_natural_missing_range": [0.02, 0.15],
    "allowed_lr_range": [1e-5, 1e-4],
    "allowed_type_multiplier_range": [0.5, 3.0],
    "allowed_skill_multiplier_range": [0.5, 3.0],
    "max_slot_repeats_across_blocks": 2,
    "early_stop_consecutive_dev_loss_rises": 2,
    "early_stop_min_dev_loss_delta": 0.002,
}


def analyze_skill_level_errors(
    scored_rows: list[dict[str, Any]],
    *,
    max_examples_per_skill: int = 3,
) -> dict[str, Any]:
    """Aggregate student errors by semantic skill, field type, and failure category.

    Produces a compact structured summary for Sub-agent T & O without dumping raw datasets.
    """
    by_skill: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "total": 0,
            "correct": 0,
            "errors": 0,
            "failure_categories": Counter(),
            "field_types": Counter(),
            "sources": Counter(),
            "representative_errors": [],
        }
    )
    by_type_source: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0})
    overall_categories: Counter[str] = Counter()

    for row in scored_rows:
        skill = str(row.get("semantic_skill", "general_extraction"))
        ftype = str(row.get("field_type", "text"))
        src = str(row.get("source_dataset", "unknown"))
        is_correct = bool(row.get("correct", False))

        st = by_skill[skill]
        st["total"] += 1
        st["field_types"][ftype] += 1
        st["sources"][src] += 1
        ts_key = f"{ftype}::{src}"
        by_type_source[ts_key]["total"] += 1

        if is_correct:
            st["correct"] += 1
            by_type_source[ts_key]["correct"] += 1
        else:
            st["errors"] += 1
            cat = classify_slot_failure(
                field_type=ftype,
                gold_status=str(row.get("gold_status", "present")),
                gold_value=row.get("gold_value"),
                pred_status=str(row.get("pred_status", "missing")),
                pred_value=row.get("pred_value"),
                valid=bool(row.get("valid", True)),
                finish=row.get("finish"),
                source_dataset=src,
            )
            st["failure_categories"][cat] += 1
            overall_categories[cat] += 1
            if len(st["representative_errors"]) < max_examples_per_skill:
                st["representative_errors"].append(
                    {
                        "record_id": str(row.get("record_id", "")),
                        "field_name": str(row.get("field_name", "")),
                        "field_type": ftype,
                        "source_dataset": src,
                        "failure_category": cat,
                        "gold_status": row.get("gold_status"),
                        "gold_value": row.get("gold_value"),
                        "pred_status": row.get("pred_status"),
                        "pred_value": row.get("pred_value"),
                    }
                )

    ranked_skills: list[dict[str, Any]] = []
    for skill, st in by_skill.items():
        acc = st["correct"] / st["total"] if st["total"] else 0.0
        ranked_skills.append(
            {
                "semantic_skill": skill,
                "total": st["total"],
                "correct": st["correct"],
                "errors": st["errors"],
                "accuracy": round(acc, 4),
                "failure_categories": dict(st["failure_categories"]),
                "field_types": dict(st["field_types"]),
                "sources": dict(st["sources"]),
                "representative_errors": st["representative_errors"],
            }
        )
    ranked_skills.sort(key=lambda item: (item["accuracy"], -item["errors"]))

    return {
        "total_evaluated": len(scored_rows),
        "total_errors": sum(overall_categories.values()),
        "failure_categories": dict(overall_categories),
        "skills_ranked_worst_first": ranked_skills,
        "by_type_and_source": {
            k: {**v, "accuracy": round(v["correct"] / v["total"], 4) if v["total"] else 0.0}
            for k, v in sorted(by_type_source.items())
        },
    }


def evaluate_early_stopping_signal(
    block_history: list[dict[str, Any]],
    *,
    policy: dict[str, Any] = PHASE19_ASAT_POLICY,
) -> dict[str, Any]:
    """Deterministic dev-loss-nadir & overfitting detector across completed blocks.

    Each item in `block_history` contains:
      `{"block": int, "held_out_dev_loss": float, "adaptive_dev_composite": float}`.
    """
    if not block_history:
        return {"recommended_action": "continue", "best_block": 0, "reason": "no_history"}

    best_loss_entry = min(block_history, key=lambda b: float(b["held_out_dev_loss"]))
    best_comp_entry = max(block_history, key=lambda b: float(b["adaptive_dev_composite"]))
    latest = block_history[-1]

    min_delta = float(policy["early_stop_min_dev_loss_delta"])
    consec_rises = 0
    for idx in range(1, len(block_history)):
        prev_loss = float(block_history[idx - 1]["held_out_dev_loss"])
        cur_loss = float(block_history[idx]["held_out_dev_loss"])
        if cur_loss - prev_loss >= min_delta:
            consec_rises += 1
        else:
            consec_rises = 0

    comp_regressed = float(latest["adaptive_dev_composite"]) < float(
        best_comp_entry["adaptive_dev_composite"]
    ) - 0.002
    loss_above_nadir = (
        float(latest["held_out_dev_loss"]) - float(best_loss_entry["held_out_dev_loss"])
        >= min_delta
    )

    if consec_rises >= int(policy["early_stop_consecutive_dev_loss_rises"]) and comp_regressed:
        return {
            "recommended_action": "early_stop",
            "best_block": int(best_comp_entry["block"]),
            "dev_loss_nadir_block": int(best_loss_entry["block"]),
            "consecutive_dev_loss_rises": consec_rises,
            "reason": (
                f"held_out_dev_loss rose for {consec_rises} consecutive blocks "
                f"while adaptive_dev_composite regressed below block {best_comp_entry['block']}"
            ),
        }
    if comp_regressed and loss_above_nadir and len(block_history) >= 3:
        return {
            "recommended_action": "rollback_and_continue",
            "best_block": int(best_comp_entry["block"]),
            "dev_loss_nadir_block": int(best_loss_entry["block"]),
            "consecutive_dev_loss_rises": consec_rises,
            "reason": (
                f"latest block {latest['block']} regressed on both dev_loss and composite "
                f"relative to block {best_comp_entry['block']}"
            ),
        }
    return {
        "recommended_action": "continue",
        "best_block": int(best_comp_entry["block"]),
        "dev_loss_nadir_block": int(best_loss_entry["block"]),
        "consecutive_dev_loss_rises": consec_rises,
        "reason": "dev metrics within healthy improvement band",
    }


def validate_phase19_intervention(
    proposal: dict[str, Any],
    *,
    policy: dict[str, Any] = PHASE19_ASAT_POLICY,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Strict Section 5/9 allowlist validator for ASAT v2 block interventions."""
    violations: list[str] = []
    if not isinstance(proposal, dict):
        return False, ["proposal_not_a_dict"], {}

    for forbidden in FORBIDDEN_CONFIG_KEYS:
        if forbidden in proposal:
            violations.append(f"forbidden_key:{forbidden}")
    if proposal.get("teacher_generated_targets") or proposal.get("use_frontier_targets"):
        violations.append("forbidden_teacher_generated_targets")

    action = str(proposal.get("action", "continue"))
    if action not in ALLOWED_ACTIONS:
        violations.append(f"invalid_action:{action}")

    ordering = str(proposal.get("curriculum_ordering", "interleaved"))
    if ordering not in ALLOWED_CURRICULUM_ORDERINGS:
        violations.append(f"invalid_curriculum_ordering:{ordering}")

    # Source-aware missingness bounds
    syn_miss = float(proposal.get("synthetic_missing_fraction", 0.05))
    nat_miss = float(proposal.get("natural_missing_fraction", 0.05))
    lo_sm, hi_sm = policy["allowed_synthetic_missing_range"]
    lo_nm, hi_nm = policy["allowed_natural_missing_range"]
    if not (lo_sm <= syn_miss <= hi_sm):
        violations.append(f"synthetic_missing_out_of_bounds:{syn_miss}")
    if not (lo_nm <= nat_miss <= hi_nm):
        violations.append(f"natural_missing_out_of_bounds:{nat_miss}")

    # Reservoir proportion bounds
    props = dict(
        proposal.get(
            "reservoir_proportions",
            {"synthetic": 0.40, "natural_upstream": 0.40, "natural_generated": 0.20},
        )
    )
    prop_sum = sum(float(v) for v in props.values())
    if abs(prop_sum - 1.0) > 1e-3:
        violations.append(f"reservoir_proportions_must_sum_to_1:{prop_sum:.4f}")
    for key, bound_key in (
        ("synthetic", "allowed_reservoir_synthetic_range"),
        ("natural_upstream", "allowed_reservoir_natural_upstream_range"),
        ("natural_generated", "allowed_reservoir_natural_generated_range"),
    ):
        val = float(props.get(key, 0.0))
        lo, hi = policy[bound_key]
        if not (lo <= val <= hi):
            violations.append(f"reservoir_{key}_out_of_bounds:{val}")

    lr_override = proposal.get("lr_override")
    if lr_override is not None:
        lr_f = float(lr_override)
        lo_lr, hi_lr = policy["allowed_lr_range"]
        if not (lo_lr <= lr_f <= hi_lr):
            violations.append(f"lr_out_of_bounds:{lr_f}")

    # Type & skill multipliers
    lo_tm, hi_tm = policy["allowed_type_multiplier_range"]
    type_mults: dict[str, float] = {}
    for k, v in dict(proposal.get("type_multipliers", {})).items():
        if k not in SUPPORTED_FIELD_TYPES:
            violations.append(f"unknown_field_type:{k}")
        fv = float(v)
        if not (lo_tm <= fv <= hi_tm):
            violations.append(f"type_multiplier_out_of_bounds:{k}={fv}")
        type_mults[k] = fv

    lo_smult, hi_smult = policy["allowed_skill_multiplier_range"]
    skill_mults: dict[str, float] = {}
    for k, v in dict(proposal.get("skill_multipliers", {})).items():
        if k not in SEMANTIC_SKILLS:
            violations.append(f"unknown_semantic_skill:{k}")
        fv = float(v)
        if not (lo_smult <= fv <= hi_smult):
            violations.append(f"skill_multiplier_out_of_bounds:{k}={fv}")
        skill_mults[k] = fv

    sanitized = {
        "action": action,
        "curriculum_ordering": ordering,
        "reservoir_proportions": props,
        "synthetic_missing_fraction": syn_miss,
        "natural_missing_fraction": nat_miss,
        "lr_override": float(lr_override) if lr_override is not None else None,
        "type_multipliers": type_mults,
        "skill_multipliers": skill_mults,
        "rollback_to_block": proposal.get("rollback_to_block"),
        "rationale": str(proposal.get("rationale", "")),
    }
    return len(violations) == 0, violations, sanitized


def compute_exposure_diversity_metrics(
    block_audits: list[dict[str, Any]],
) -> dict[str, Any]:
    """Track cumulative unique-slot exposure, repeat rate, and effective family diversity."""
    total_rows = sum(int(b.get("rows", 0)) for b in block_audits)
    total_repeats = sum(int(b.get("repeat_slots_from_prior", 0)) for b in block_audits)
    total_tokens = sum(int(b.get("supervised_tokens", 0)) for b in block_audits)
    skill_toks: Counter[str] = Counter()
    type_toks: Counter[str] = Counter()
    for b in block_audits:
        for k, v in b.get("tokens_by_semantic_skill", {}).items():
            skill_toks[k] += int(v)
        for k, v in b.get("tokens_by_field_type", {}).items():
            type_toks[k] += int(v)

    def _eff_diversity(counts: Counter[str]) -> float:
        tot = sum(counts.values())
        if tot <= 0:
            return 0.0
        h = -sum((c / tot) * math.log(c / tot) for c in counts.values() if c > 0)
        return round(math.exp(h), 2)

    return {
        "blocks_completed": len(block_audits),
        "total_rows_exposed": total_rows,
        "total_supervised_tokens": total_tokens,
        "repeat_rows_from_prior": total_repeats,
        "repeat_rate": round(total_repeats / total_rows, 4) if total_rows else 0.0,
        "effective_skill_diversity": _eff_diversity(skill_toks),
        "effective_type_diversity": _eff_diversity(type_toks),
        "tokens_by_field_type": dict(type_toks),
        "tokens_by_semantic_skill": dict(skill_toks),
    }


class Phase19DecisionLedger:
    """Append-only SHA-256 hash-chained decision ledger supporting frozen curriculum replay."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            self.data = {
                "schema_version": "phase19-decision-ledger-v1",
                "policy_version": PHASE19_ASAT_POLICY["version"],
                "entries": [],
            }

    def _compute_hash(self, entry_without_hash: dict[str, Any]) -> str:
        canonical = json.dumps(entry_without_hash, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def append(self, payload: dict[str, Any]) -> dict[str, Any]:
        entries = self.data["entries"]
        prev_hash = entries[-1]["entry_sha256"] if entries else "0" * 64
        entry = {
            "index": len(entries) + 1,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "prev_sha256": prev_hash,
            "payload": payload,
        }
        entry["entry_sha256"] = self._compute_hash(entry)
        entries.append(entry)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return entry

    def verify_chain(self) -> bool:
        expected_prev = "0" * 64
        for idx, entry in enumerate(self.data.get("entries", []), 1):
            if int(entry.get("index", -1)) != idx:
                return False
            if entry.get("prev_sha256") != expected_prev:
                return False
            recorded = entry.get("entry_sha256")
            copy_no_hash = {k: v for k, v in entry.items() if k != "entry_sha256"}
            if self._compute_hash(copy_no_hash) != recorded:
                return False
            expected_prev = str(recorded)
        return True

    def export_frozen_replay_plan(self, arm: str) -> list[dict[str, Any]]:
        """Extract approved block-level curriculum interventions for zero-agent multi-seed replay."""
        plan: list[dict[str, Any]] = []
        for entry in self.data.get("entries", []):
            p = entry.get("payload", {})
            if p.get("arm") == arm and p.get("approved") is True and "sanitized_intervention" in p:
                plan.append(
                    {
                        "target_block": int(p["target_block"]),
                        "intervention": dict(p["sanitized_intervention"]),
                        "source_entry_sha256": str(entry["entry_sha256"]),
                    }
                )
        plan.sort(key=lambda item: item["target_block"])
        return plan
