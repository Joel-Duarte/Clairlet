"""Balanced source-aware, type-aware, language-aware, and skill-aware exact-token sampler.

Key guarantees:
1. Prevents large text-QA datasets AND long object/list completions from overwhelming
   typed supervision via explicit protected floors for booleans (true/false/missing),
   natural present text, natural missingness, numbers, dates, durations, times, enums,
   genuine multi-item lists (`len >= 2`), and objects, plus per-type token caps.
2. Implements configurable reservoir proportions (synthetic / natural_upstream /
   natural_generated) targeting the FULL block token budget (accounting for protected
   and missingness pre-allocations), and strictly excludes zero-weight reservoir buckets
   (so synthetic-only controls never leak natural tokens).
3. Supports ASAT skill-level selection (`skill_multipliers`, `type_multipliers`,
   `language_weights`) via true exponential-race weighted sampling (`-log(u) / weight`),
   plus separate source-aware missingness quotas (`synthetic_missing_fraction`,
   `natural_missing_fraction`).
4. Tracks unique-example exposure, family caps, cross-block repetition limits, and
   explicit quarantine exclusions without loading full document text into RAM.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from clairlet.data_factory.registry import UnifiedDatasetRegistry
from clairlet.research.phase17_schedules import interleave, update_boundaries

DEFAULT_RESERVOIR_PROPORTIONS: dict[str, float] = {
    "synthetic": 0.40,  # Forge v2 + historical solver-verified synthetic
    "natural_upstream": 0.40,  # Qualified upstream human annotations (CORD, BoolQ, DROP, SQuAD, QASPER, etc.)
    "natural_generated": 0.20,  # Source-verified generated natural annotations (extract-0 / GuideX)
}

NATURAL_UPSTREAM_CATEGORIES: frozenset[str] = frozenset({"C_natural_upstream_human"})
NATURAL_GENERATED_CATEGORIES: frozenset[str] = frozenset({"D_natural_verified_generated"})


def reservoir_bucket(meta: dict[str, Any]) -> str:
    """Map a slot metadata record to one of the 3 high-level sampling strata."""
    cat = str(meta.get("reservoir_category", ""))
    tier = str(meta.get("admission_tier", ""))
    if cat == "D_natural_verified_generated" or tier == "source_verified_generated":
        return "natural_generated"
    if cat == "C_natural_upstream_human" or (
        cat == "A_historical_admitted" and tier != "solver_verified_synthetic"
    ):
        return "natural_upstream"
    return "synthetic"


@dataclass(frozen=True)
class BalancedSamplingConfig:
    """Configuration for exact-token balanced block construction."""

    block_tokens: int = 12000
    updates_per_block: int = 150
    seed: int = 19019
    reservoir_proportions: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_RESERVOIR_PROPORTIONS)
    )
    max_text_token_share: float = 0.45
    min_typed_non_text_share: float = 0.45
    max_object_token_share: float = 0.20
    max_list_token_share: float = 0.20
    natural_text_target_share: float = 0.30
    synthetic_missing_fraction: float = 0.05
    natural_missing_fraction: float = 0.05
    max_slot_repeats: int = 2
    max_slots_per_family_per_block: int = 24
    # Reserve a small token share for complete counterfactual groups. Groups are
    # indivisible here; if no whole group fits the remaining allowance, none is
    # sampled and the audit records the shortfall.
    counterfactual_group_fraction: float = 0.0
    type_multipliers: dict[str, float] = field(default_factory=dict)
    skill_multipliers: dict[str, float] = field(default_factory=dict)
    language_weights: dict[str, float] = field(default_factory=dict)
    curriculum_ordering: str = "interleaved"
    excluded_slot_keys: frozenset[tuple[str, str]] = frozenset()
    excluded_sources: frozenset[str] = frozenset()
    excluded_families: frozenset[str] = frozenset()
    slot_multipliers: dict[tuple[str, str], float] = field(default_factory=dict)


def _meta_key(meta: dict[str, Any]) -> tuple[str, str]:
    return str(meta["record_id"]), str(meta["field_name"])


def _counterfactual_group_deltas(
    full_rows: list[dict[str, Any]],
) -> Counter[str]:
    """Count verified changed/invariant target slots in one complete CF group.

    Forge rows may carry an explicit expected delta. Historical rows often carry
    only paired base/perturbed documents, so derive the delta by comparing each
    shared field's gold status and value across group documents.
    """
    result: Counter[str] = Counter()
    explicit_by_field: dict[str, str] = {}
    by_document: dict[str, dict[str, tuple[str, str]]] = defaultdict(dict)
    for row in full_rows:
        explicit = str(row.get("counterfactual_expected_delta") or "")
        if explicit in {"changed", "invariant"}:
            explicit_by_field[str(row["field_name"])] = explicit
        value = row.get("expected_value")
        normalized = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        by_document[str(row.get("document_id", row.get("record_id")))][str(row["field_name"])] = (
            str(row.get("expected_status", "")), normalized
        )

    if explicit_by_field:
        for row in full_rows:
            delta = explicit_by_field.get(str(row["field_name"]))
            if delta:
                result[delta] += 1
        return result

    documents = list(by_document.values())
    if len(documents) < 2:
        return result
    shared = set.intersection(*(set(document) for document in documents))
    for field_name in shared:
        golds = {document[field_name] for document in documents}
        delta = "invariant" if len(golds) == 1 else "changed"
        result[delta] += sum(field_name in document for document in documents)
    return result


def _exact_subset_tokens(
    candidates: list[dict[str, Any]],
    target_tokens: int,
    *,
    spent_keys: set[tuple[str, str]],
    family_counts: Counter[str],
    max_per_family: int,
) -> list[dict[str, Any]]:
    """Select an exact sum of `supervised_tokens` from already-prioritized metadata candidates."""
    if target_tokens <= 0:
        return []
    eligible: list[dict[str, Any]] = []
    local_fam: Counter[str] = Counter(family_counts)
    for row in candidates:
        key = _meta_key(row)
        if key in spent_keys:
            continue
        fam = str(row["family_key"])
        if local_fam[fam] >= max_per_family:
            continue
        wt = int(row["supervised_tokens"])
        if wt <= 0 or wt > target_tokens:
            continue
        eligible.append(row)
        local_fam[fam] += 1

    # Fast greedy prefix up to (target - 96), then exact bitset DP for the tail!
    prefix: list[dict[str, Any]] = []
    prefix_tokens = 0
    tail_start = 0
    margin = min(target_tokens, 96)
    for idx, row in enumerate(eligible):
        wt = int(row["supervised_tokens"])
        if prefix_tokens + wt <= target_tokens - margin:
            prefix.append(row)
            prefix_tokens += wt
            tail_start = idx + 1
        else:
            break

    rem_target = target_tokens - prefix_tokens
    if rem_target == 0:
        chosen = prefix
    else:
        tail_pool = eligible[tail_start:]
        chosen_tail = _bitset_subset_sum(tail_pool, rem_target)
        if chosen_tail is None:
            chosen_full = _bitset_subset_sum(eligible[: min(len(eligible), 4000)], target_tokens)
            if chosen_full is None:
                raise ValueError(
                    f"Could not match exact {target_tokens} supervised tokens "
                    f"(eligible={len(eligible)}, sum={sum(int(r['supervised_tokens']) for r in eligible)})"
                )
            chosen = chosen_full
        else:
            chosen = prefix + chosen_tail

    for row in chosen:
        spent_keys.add(_meta_key(row))
        family_counts[str(row["family_key"])] += 1
    return chosen


def _bitset_subset_sum(
    pool: list[dict[str, Any]],
    target: int,
) -> list[dict[str, Any]] | None:
    if target == 0:
        return []
    possible = 1
    mask = (1 << (target + 1)) - 1
    previous: dict[int, tuple[int, dict[str, Any]]] = {}
    for row in pool:
        wt = int(row["supervised_tokens"])
        if wt <= 0 or wt > target:
            continue
        added = ((possible << wt) & mask) & ~possible
        possible |= added
        while added:
            bit = added & -added
            total = bit.bit_length() - 1
            previous[total] = (total - wt, row)
            added ^= bit
        if target in previous:
            break
    if target not in previous:
        return None
    chosen: list[dict[str, Any]] = []
    cur = target
    while cur:
        cur, row = previous[cur]
        chosen.append(row)
    return chosen


def _priority_sort_key(
    row: dict[str, Any],
    *,
    prior_usage: Counter[tuple[str, str]],
    config: BalancedSamplingConfig,
    rng: random.Random,
) -> tuple[int, float]:
    """Rank fresher slots and ASAT-boosted skills/types/languages higher (smaller key = higher priority).

    Uses an exponential race `-ln(u) / weight` (equivalent to A-Res weighted sampling without
    replacement): higher `weight` yields strictly smaller expected keys and higher selection priority.
    """
    usage = prior_usage[_meta_key(row)]
    t_mult = float(config.type_multipliers.get(str(row["field_type"]), 1.0))
    s_mult = float(config.skill_multipliers.get(str(row["semantic_skill"]), 1.0))
    l_mult = float(config.language_weights.get(str(row["language"]), 1.0))
    # Prioritize genuine multi-item lists (`len >= 2`) over singleton lists
    list_bonus = 1.25 if (row.get("list_item_count") or 0) >= 2 else 1.0
    slot_multiplier = config.slot_multipliers.get(_meta_key(row), 1.0)
    weight = max(0.05, t_mult * s_mult * l_mult * list_bonus * slot_multiplier)
    u = max(1e-12, rng.random())
    return (usage, -math.log(u) / weight)


def build_balanced_token_block(
    registry: UnifiedDatasetRegistry,
    config: BalancedSamplingConfig,
    *,
    prior_usage: Counter[tuple[str, str]] | None = None,
    allowed_tiers: tuple[str, ...] = (
        "solver_verified_synthetic",
        "qualified_upstream_human",
        "source_verified_generated",
        "independently_ai_reviewed",
        "independently_human_adjudicated",
    ),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build one exact-token balanced block from the streaming registry.

    Returns `(full_slot_rows, block_audit_summary)` with exact `block_tokens`
    supervised tokens and `updates_per_block` nonempty optimizer update boundaries.
    """
    rng = random.Random(config.seed)
    usage = prior_usage or Counter()

    allowed_buckets = {
        b for b, w in config.reservoir_proportions.items() if float(w) > 0.0
    }
    if not allowed_buckets:
        raise ValueError("reservoir_proportions must have at least one positive-weight bucket")

    # Load lightweight metadata only (no document/prompt strings)
    expected_cf_group_counts: Counter[str] = Counter()
    all_meta = []
    for meta in registry.iter_metadata(
        partition_role="train",
        training_compatible_only=True,
        admission_tiers=allowed_tiers,
    ):
        if meta.get("counterfactual_group"):
            expected_cf_group_counts[str(meta["counterfactual_group"])] += 1
        if (
            usage[_meta_key(meta)] < config.max_slot_repeats
            and reservoir_bucket(meta) in allowed_buckets
            and _meta_key(meta) not in config.excluded_slot_keys
            and str(meta.get("source_dataset", "")) not in config.excluded_sources
            and str(meta.get("family_key", "")) not in config.excluded_families
        ):
            all_meta.append(meta)
    if not all_meta:
        raise RuntimeError("No eligible training-compatible slots available in registry")

    spent_keys: set[tuple[str, str]] = set()
    family_counts: Counter[str] = Counter()
    chosen_meta: list[dict[str, Any]] = []
    reason_by_uid: dict[int, str] = {}

    if not 0.0 <= config.counterfactual_group_fraction <= 1.0:
        raise ValueError("counterfactual_group_fraction must be between 0 and 1")

    # Reserve complete changed/invariant counterfactual groups before slot-level
    # quotas can split them. Metadata is already filtered by all train-only,
    # repeat, source, family, and quarantine rules above; a group is eligible
    # only when every currently eligible member can be taken together.
    cf_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in all_meta:
        group_id = row.get("counterfactual_group")
        if group_id:
            cf_groups[str(group_id)].append(row)
    cf_group_target = int(round(config.block_tokens * config.counterfactual_group_fraction))
    cf_group_selected: list[str] = []
    cf_group_tokens = 0
    verified_cf_group_deltas: dict[str, Counter[str]] = {}
    if cf_group_target > 0:
        candidate_groups: dict[str, list[dict[str, Any]]] = {}
        for group_id, rows in cf_groups.items():
            if (
                len(rows) < 2
                or len({str(row["record_id"]) for row in rows}) < 2
                or len(rows) != expected_cf_group_counts[group_id]
            ):
                continue
            full_group = registry.fetch_slots_by_uids([int(row["slot_uid"]) for row in rows])
            deltas = _counterfactual_group_deltas(full_group)
            if deltas["changed"] and deltas["invariant"]:
                candidate_groups[group_id] = rows
                verified_cf_group_deltas[group_id] = deltas
        ordered_groups = sorted(
            candidate_groups.values(),
            key=lambda rows: min(
                _priority_sort_key(row, prior_usage=usage, config=config, rng=rng)
                for row in rows
            ),
        )
        for rows in ordered_groups:
            group_tokens = sum(int(row["supervised_tokens"]) for row in rows)
            if cf_group_tokens and cf_group_tokens + group_tokens > cf_group_target:
                continue
            if group_tokens > cf_group_target:
                continue
            group_family_counts = Counter(str(row["family_key"]) for row in rows)
            if any(
                family_counts[family] + count > config.max_slots_per_family_per_block
                for family, count in group_family_counts.items()
            ):
                continue
            # Respect the same text/list/object caps used by the ordinary
            # sampler so atomic exposure does not weaken existing protections.
            projected_tokens = Counter()
            for row in (*chosen_meta, *rows):
                projected_tokens[str(row["field_type"])] += int(row["supervised_tokens"])
            if (
                projected_tokens["text"]
                > int(
                    round(
                        config.block_tokens
                        * min(
                            float(config.max_text_token_share),
                            max(0.0, 1.0 - float(config.min_typed_non_text_share)),
                        )
                    )
                )
                or projected_tokens["list"] > int(round(config.block_tokens * config.max_list_token_share))
                or projected_tokens["object"] > int(round(config.block_tokens * config.max_object_token_share))
                or sum(int(row["supervised_tokens"]) for row in chosen_meta) + group_tokens
                > int(config.block_tokens * 0.45)
            ):
                continue
            for row in rows:
                chosen_meta.append(row)
                spent_keys.add(_meta_key(row))
                family_counts[str(row["family_key"])] += 1
                reason_by_uid[int(row["slot_uid"])] = "complete_counterfactual_group"
            cf_group_tokens += group_tokens
            cf_group_selected.append(str(rows[0]["counterfactual_group"]))
        # Never let the later field-level quotas or exact-token closure draw a
        # lone member of another group. A group that did not fit atomically is
        # omitted from this block and remains available to future blocks.
        selected_group_ids = set(cf_group_selected)
        all_meta = [
            row
            for row in all_meta
            if not row.get("counterfactual_group")
            or str(row["counterfactual_group"]) in selected_group_ids
        ]

    def _prioritized(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        scored = [(_priority_sort_key(r, prior_usage=usage, config=config, rng=rng), r) for r in rows]
        scored.sort(key=lambda pair: pair[0])
        return [r for _, r in scored]

    has_natural = any(b != "synthetic" for b in allowed_buckets)
    has_synthetic = "synthetic" in allowed_buckets

    # Compute effective text ceiling respecting both max_text_token_share and min_typed_non_text_share
    eff_max_text_share = min(
        float(config.max_text_token_share),
        max(0.0, 1.0 - float(config.min_typed_non_text_share)),
    )
    max_text_tokens = int(round(config.block_tokens * eff_max_text_share))
    max_object_tokens = int(round(config.block_tokens * float(config.max_object_token_share)))
    max_list_tokens = int(round(config.block_tokens * float(config.max_list_token_share)))

    # Step 1: Protected typed core across ALL 9 types, boolean true/false/missing,
    # natural present text, natural missingness, multi-item lists, and nested objects.
    protected_quotas: list[tuple[str, Any, int]] = [
        ("protected_boolean_true", lambda r: r["field_type"] == "boolean" and r["observability_state"] == "present", 24),
        ("protected_boolean_false", lambda r: r["field_type"] == "boolean" and r["observability_state"] == "false", 24),
        ("protected_boolean_missing", lambda r: r["field_type"] == "boolean" and r["observability_state"] == "missing", 10),
        ("protected_number_zero", lambda r: r["field_type"] == "number" and r["observability_state"] == "zero", 10),
        ("protected_number_present", lambda r: r["field_type"] == "number" and r["observability_state"] == "present", 20),
        ("protected_date_present", lambda r: r["field_type"] == "date" and r["observability_state"] == "present", 24),
        ("protected_time_present", lambda r: r["field_type"] == "time" and r["observability_state"] == "present", 18),
        ("protected_duration_present", lambda r: r["field_type"] == "duration" and r["observability_state"] in {"present", "zero"}, 22),
        ("protected_enum_present", lambda r: r["field_type"] == "enum" and r["observability_state"] == "present", 20),
        ("protected_multi_item_list", lambda r: r["field_type"] == "list" and (r.get("list_item_count") or 0) >= 2, 12),
        ("protected_nested_object", lambda r: r["field_type"] == "object" and r["observability_state"] == "present", 8),
    ]
    if has_natural:
        protected_quotas.extend(
            [
                (
                    "protected_natural_present_text",
                    lambda r: reservoir_bucket(r) != "synthetic"
                    and r["field_type"] == "text"
                    and r["observability_state"] == "present",
                    24,
                ),
                (
                    "protected_natural_missing",
                    lambda r: reservoir_bucket(r) != "synthetic" and r["observability_state"] == "missing",
                    12,
                ),
            ]
        )
    if has_synthetic:
        protected_quotas.append(
            (
                "protected_synthetic_missing",
                lambda r: reservoir_bucket(r) == "synthetic" and r["observability_state"] == "missing",
                12,
            )
        )

    protected_budget_cap = int(config.block_tokens * 0.45)
    for reason, pred, count in protected_quotas:
        if sum(int(r["supervised_tokens"]) for r in chosen_meta) >= protected_budget_cap:
            break
        elig = _prioritized([r for r in all_meta if pred(r) and _meta_key(r) not in spent_keys])
        taken = 0
        for row in elig:
            if taken >= count:
                break
            fam = str(row["family_key"])
            if family_counts[fam] >= config.max_slots_per_family_per_block:
                continue
            wt = int(row["supervised_tokens"])
            if sum(int(r["supervised_tokens"]) for r in chosen_meta) + wt > protected_budget_cap:
                break
            if row["field_type"] == "object" and (
                sum(int(r["supervised_tokens"]) for r in chosen_meta if r["field_type"] == "object") + wt
                > max_object_tokens
            ):
                continue
            if row["field_type"] == "list" and (
                sum(int(r["supervised_tokens"]) for r in chosen_meta if r["field_type"] == "list") + wt
                > max_list_tokens
            ):
                continue
            chosen_meta.append(row)
            spent_keys.add(_meta_key(row))
            family_counts[fam] += 1
            reason_by_uid[int(row["slot_uid"])] = reason
            taken += 1

    # Step 2: Source-aware missingness quotas (separate synthetic vs natural missingness!)
    current_syn_missing = sum(
        int(r["supervised_tokens"])
        for r in chosen_meta
        if reservoir_bucket(r) == "synthetic" and r["observability_state"] == "missing"
    )
    current_nat_missing = sum(
        int(r["supervised_tokens"])
        for r in chosen_meta
        if reservoir_bucket(r) != "synthetic" and r["observability_state"] == "missing"
    )
    missing_targets: list[tuple[str, float, int]] = []
    if has_synthetic:
        missing_targets.append(("synthetic", config.synthetic_missing_fraction, current_syn_missing))
    if has_natural:
        missing_targets.append(("natural", config.natural_missing_fraction, current_nat_missing))

    for bucket_label, target_frac, already in missing_targets:
        want = max(0, int(round(config.block_tokens * target_frac)) - already)
        if want <= 0:
            continue
        pool = _prioritized(
            [
                r
                for r in all_meta
                if r["observability_state"] == "missing"
                and ((reservoir_bucket(r) == "synthetic") == (bucket_label == "synthetic"))
                and _meta_key(r) not in spent_keys
            ]
        )
        avail_tokens = sum(int(r["supervised_tokens"]) for r in pool)
        take_toks = min(want, avail_tokens)
        if take_toks > 0:
            try:
                picked = _exact_subset_tokens(
                    pool,
                    take_toks,
                    spent_keys=spent_keys,
                    family_counts=family_counts,
                    max_per_family=config.max_slots_per_family_per_block,
                )
                for r in picked:
                    chosen_meta.append(r)
                    reason_by_uid[int(r["slot_uid"])] = f"source_missing_quota_{bucket_label}"
            except ValueError:
                pass

    # Step 3: Allocate remaining token budget across active reservoir buckets targeting
    # the FULL block proportions (subtracting already-used tokens per bucket from Steps 1–2),
    # while strictly preventing object/list/text token dominance!
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in all_meta:
        if _meta_key(row) not in spent_keys:
            by_bucket[reservoir_bucket(row)].append(row)

    used_by_bucket: Counter[str] = Counter()
    for row in chosen_meta:
        used_by_bucket[reservoir_bucket(row)] += int(row["supervised_tokens"])

    used_tokens = sum(int(r["supervised_tokens"]) for r in chosen_meta)
    remaining = config.block_tokens - used_tokens

    avail_by_bucket = {
        b: sum(int(r["supervised_tokens"]) for r in by_bucket.get(b, []))
        for b in ("synthetic", "natural_upstream", "natural_generated")
    }
    active_weight = sum(
        float(config.reservoir_proportions.get(b, 0.0))
        for b in avail_by_bucket
        if b in allowed_buckets and avail_by_bucket[b] > 0
    )
    if active_weight <= 0:
        raise RuntimeError("No remaining token capacity in any allowed reservoir bucket")

    raw_targets: dict[str, int] = {}
    for b in ("synthetic", "natural_upstream", "natural_generated"):
        if b not in allowed_buckets or avail_by_bucket[b] <= 0:
            raw_targets[b] = 0
            continue
        w = float(config.reservoir_proportions.get(b, 0.0)) / active_weight
        full_bucket_goal = int(round(config.block_tokens * w))
        needed = max(0, full_bucket_goal - used_by_bucket[b])
        raw_targets[b] = min(avail_by_bucket[b], needed)

    # Reconcile raw_targets sum to exact `remaining`
    shortfall = remaining - sum(raw_targets.values())
    for b in ("natural_upstream", "synthetic", "natural_generated"):
        if shortfall == 0:
            break
        if b not in allowed_buckets:
            continue
        spare = avail_by_bucket[b] - raw_targets[b]
        if shortfall > 0 and spare > 0:
            add = min(shortfall, spare)
            raw_targets[b] += add
            shortfall -= add
        elif shortfall < 0 and raw_targets[b] > 0:
            sub = min(-shortfall, raw_targets[b])
            raw_targets[b] -= sub
            shortfall += sub

    text_tokens_used = sum(int(r["supervised_tokens"]) for r in chosen_meta if r["field_type"] == "text")
    object_tokens_used = sum(int(r["supervised_tokens"]) for r in chosen_meta if r["field_type"] == "object")
    list_tokens_used = sum(int(r["supervised_tokens"]) for r in chosen_meta if r["field_type"] == "list")

    def _take_subpool(
        pool: list[dict[str, Any]],
        want_tokens: int,
    ) -> tuple[list[dict[str, Any]], int]:
        if want_tokens <= 0 or not pool:
            return [], 0
        avail = sum(int(r["supervised_tokens"]) for r in pool if _meta_key(r) not in spent_keys)
        target = min(want_tokens, avail)
        if target <= 0:
            return [], 0
        try:
            picked = _exact_subset_tokens(
                pool,
                target,
                spent_keys=spent_keys,
                family_counts=family_counts,
                max_per_family=config.max_slots_per_family_per_block,
            )
            return picked, sum(int(r["supervised_tokens"]) for r in picked)
        except ValueError:
            return [], 0

    bucket_picks: list[dict[str, Any]] = []
    for b in ("natural_generated", "natural_upstream", "synthetic"):
        want = raw_targets[b]
        if want <= 0:
            continue
        pool_all = by_bucket[b]
        text_pool = _prioritized([r for r in pool_all if r["field_type"] == "text"])
        compact_typed_pool = _prioritized(
            [r for r in pool_all if r["field_type"] not in {"text", "object", "list"}]
        )
        list_pool = _prioritized([r for r in pool_all if r["field_type"] == "list"])
        object_pool = _prioritized([r for r in pool_all if r["field_type"] == "object"])

        picked_here: list[dict[str, Any]] = []
        rem_here = want

        # 3a. Explicit text allocation (especially vital for natural_upstream & natural_generated!)
        allowed_text_here = max(0, max_text_tokens - text_tokens_used)
        if b == "synthetic":
            desired_text = min(allowed_text_here, int(round(want * 0.14)), rem_here)
        else:
            desired_text = min(
                allowed_text_here,
                int(round(want * float(config.natural_text_target_share))),
                rem_here,
            )
        p_text, got_text = _take_subpool(text_pool, desired_text)
        picked_here.extend(p_text)
        text_tokens_used += got_text
        rem_here -= got_text

        # 3b. Compact typed fields (boolean, number, date, time, duration, enum) get priority
        # so long 51-token object/list completions never squeeze rare typed fields!
        if rem_here > 0:
            if b == "synthetic":
                # Reserve bounded shares for list & object within their caps, give bulk to compact typed
                compact_goal = int(round(rem_here * 0.65))
            else:
                compact_goal = int(round(rem_here * 0.55))
            p_compact, got_compact = _take_subpool(compact_typed_pool, compact_goal)
            picked_here.extend(p_compact)
            rem_here -= got_compact

        # 3c. Bounded list allocation (respecting max_list_tokens)
        if rem_here > 0:
            allowed_list_here = max(0, max_list_tokens - list_tokens_used)
            list_goal = min(allowed_list_here, max(0, int(round(rem_here * 0.50))))
            p_list, got_list = _take_subpool(list_pool, list_goal)
            picked_here.extend(p_list)
            list_tokens_used += got_list
            rem_here -= got_list

        # 3d. Bounded object allocation (respecting max_object_tokens)
        if rem_here > 0:
            allowed_obj_here = max(0, max_object_tokens - object_tokens_used)
            obj_goal = min(allowed_obj_here, rem_here)
            p_obj, got_obj = _take_subpool(object_pool, obj_goal)
            picked_here.extend(p_obj)
            object_tokens_used += got_obj
            rem_here -= got_obj

        # 3e. Fill any remaining bucket budget from compact typed -> bounded list -> bounded text -> bounded object
        if rem_here > 0:
            p_c2, got_c2 = _take_subpool(compact_typed_pool, rem_here)
            picked_here.extend(p_c2)
            rem_here -= got_c2
        if rem_here > 0:
            allowed_list_here = max(0, max_list_tokens - list_tokens_used)
            p_l2, got_l2 = _take_subpool(list_pool, min(rem_here, allowed_list_here))
            picked_here.extend(p_l2)
            list_tokens_used += got_l2
            rem_here -= got_l2
        if rem_here > 0:
            allowed_text_here = max(0, max_text_tokens - text_tokens_used)
            p_t2, got_t2 = _take_subpool(text_pool, min(rem_here, allowed_text_here))
            picked_here.extend(p_t2)
            text_tokens_used += got_t2
            rem_here -= got_t2
        if rem_here > 0:
            allowed_obj_here = max(0, max_object_tokens - object_tokens_used)
            p_o2, got_o2 = _take_subpool(object_pool, min(rem_here, allowed_obj_here))
            picked_here.extend(p_o2)
            object_tokens_used += got_o2
            rem_here -= got_o2

        for r in picked_here:
            reason_by_uid[int(r["slot_uid"])] = f"balanced_reservoir_{b}"
        bucket_picks.extend(picked_here)

    chosen_meta.extend(bucket_picks)

    # Step 4: Exact-token closure for any residual tokens (strictly within allowed buckets & caps!)
    residual = config.block_tokens - sum(int(r["supervised_tokens"]) for r in chosen_meta)
    if residual > 0:
        fallback_pool = _prioritized(
            [
                r
                for r in all_meta
                if _meta_key(r) not in spent_keys
                and (r["field_type"] != "text" or text_tokens_used < max_text_tokens)
                and (r["field_type"] != "object" or object_tokens_used < max_object_tokens)
                and (r["field_type"] != "list" or list_tokens_used < max_list_tokens)
            ]
        )
        try:
            closure = _exact_subset_tokens(
                fallback_pool,
                residual,
                spent_keys=spent_keys,
                family_counts=family_counts,
                max_per_family=config.max_slots_per_family_per_block * 2,
            )
        except ValueError:
            any_remaining = _prioritized([r for r in all_meta if _meta_key(r) not in spent_keys])
            closure = _exact_subset_tokens(
                any_remaining,
                residual,
                spent_keys=spent_keys,
                family_counts=family_counts,
                max_per_family=config.max_slots_per_family_per_block * 4,
            )
        for r in closure:
            reason_by_uid[int(r["slot_uid"])] = "exact_token_closure"
        chosen_meta.extend(closure)

    # Order curriculum: interleave synthetic and natural evenly by supervised tokens
    syn_rows = [r for r in chosen_meta if reservoir_bucket(r) == "synthetic"]
    nat_rows = [r for r in chosen_meta if reservoir_bucket(r) != "synthetic"]
    rng.shuffle(syn_rows)
    rng.shuffle(nat_rows)
    ordered_meta = interleave(syn_rows, nat_rows) if (syn_rows and nat_rows) else (syn_rows or nat_rows)

    if config.curriculum_ordering == "easy_to_hard":
        rank = {"easy": 0, "medium": 1, "hard": 2}
        ordered_meta.sort(key=lambda r: (rank.get(str(r["difficulty"]), 1), int(r["supervised_tokens"])))
    elif config.curriculum_ordering == "hard_first":
        rank = {"hard": 0, "medium": 1, "easy": 2}
        ordered_meta.sort(key=lambda r: (rank.get(str(r["difficulty"]), 1), -int(r["supervised_tokens"])))

    boundaries = update_boundaries(
        ordered_meta,
        milestone_tokens=config.block_tokens,
        updates_per_milestone=config.updates_per_block,
    )

    # Fetch full JSON records from disk in O(1) seek per chosen slot
    ordered_uids = [int(r["slot_uid"]) for r in ordered_meta]
    full_rows = registry.fetch_slots_by_uids(ordered_uids)
    for meta, full in zip(ordered_meta, full_rows, strict=True):
        full["selection_reason"] = reason_by_uid.get(int(meta["slot_uid"]), "balanced")
        full["reservoir_stratum"] = reservoir_bucket(meta)

    selected_cf_counts: Counter[str] = Counter(
        str(row["counterfactual_group"])
        for row in full_rows
        if row.get("counterfactual_group")
    )
    selected_cf_deltas: Counter[str] = Counter()
    for group_id in cf_group_selected:
        selected_cf_deltas.update(verified_cf_group_deltas[group_id])
    partial_cf_groups = [
        group_id
        for group_id, selected_count in selected_cf_counts.items()
        if selected_count != len(cf_groups.get(group_id, []))
    ]

    # Compute detailed exposure audit
    bucket_toks: Counter[str] = Counter()
    type_toks: Counter[str] = Counter()
    lang_toks: Counter[str] = Counter()
    skill_toks: Counter[str] = Counter()
    obs_toks: Counter[str] = Counter()
    source_toks: Counter[str] = Counter()
    fam_slot_counts: Counter[str] = Counter()
    repeat_by_source: Counter[str] = Counter()
    nat_missing_toks = 0
    syn_missing_toks = 0
    nat_present_text_toks = 0

    for m in ordered_meta:
        wt = int(m["supervised_tokens"])
        bkt = reservoir_bucket(m)
        bucket_toks[bkt] += wt
        type_toks[str(m["field_type"])] += wt
        lang_toks[str(m["language"])] += wt
        skill_toks[str(m["semantic_skill"])] += wt
        obs_toks[str(m["observability_state"])] += wt
        src = str(m["source_dataset"])
        source_toks[src] += wt
        fam_slot_counts[str(m["family_key"])] += 1
        if usage[_meta_key(m)] > 0:
            repeat_by_source[src] += 1
        if m["observability_state"] == "missing":
            if bkt == "synthetic":
                syn_missing_toks += wt
            else:
                nat_missing_toks += wt
        if bkt != "synthetic" and m["field_type"] == "text" and m["observability_state"] == "present":
            nat_present_text_toks += wt

    audit = {
        "rows": len(full_rows),
        "supervised_tokens": sum(int(m["supervised_tokens"]) for m in ordered_meta),
        "prompt_tokens": sum(int(m["prompt_tokens"] or 0) for m in ordered_meta),
        "unique_slots": len({_meta_key(m) for m in ordered_meta}),
        "unique_families": len(fam_slot_counts),
        "max_slots_in_single_family": max(fam_slot_counts.values()) if fam_slot_counts else 0,
        "repeat_slots_from_prior": sum(1 for m in ordered_meta if usage[_meta_key(m)] > 0),
        "repeat_slots_by_source": dict(repeat_by_source),
        "natural_missing_tokens": nat_missing_toks,
        "synthetic_missing_tokens": syn_missing_toks,
        "natural_present_text_tokens": nat_present_text_toks,
        "updates": len(boundaries),
        "optimizer_update_end_rows": boundaries,
        "tokens_by_reservoir_stratum": dict(bucket_toks),
        "tokens_by_field_type": dict(type_toks),
        "tokens_by_language": dict(lang_toks),
        "tokens_by_semantic_skill": dict(skill_toks),
        "tokens_by_observability_state": dict(obs_toks),
        "tokens_by_source_dataset": dict(source_toks),
        "counterfactual_group_exposure": {
            "eligible_complete_groups": len(verified_cf_group_deltas),
            "selected_complete_groups": len(selected_cf_counts) - len(partial_cf_groups),
            "selected_group_ids": sorted(selected_cf_counts),
            "target_tokens": cf_group_target,
            "selected_tokens": cf_group_tokens,
            "target_coverage": cf_group_tokens / cf_group_target if cf_group_target else None,
            "selected_partial_groups": len(partial_cf_groups),
            "selected_changed_slots": selected_cf_deltas["changed"],
            "selected_invariant_slots": selected_cf_deltas["invariant"],
        },
    }
    if config.counterfactual_group_fraction <= 0.0:
        audit.pop("counterfactual_group_exposure")
    return full_rows, audit
