"""Dynamic exact-token 12,000-token block curriculum builder for Phase 18 (Arms S, N, R, X).

Guarantees:
- Exact 12,000 supervised tokens and 150 nonempty optimizer updates per block.
- Protected typed-supervision core (>= 50% synthetic typed supervision + guaranteed coverage of
  all 9 field types, boolean true/false/missing, and missingness).
- Zero duplicate slots within any single 12,000-token block.
- Controlled replay tracking across blocks (no silent memorization loops).
- Full audit tagging (`selection_reason`) for every row in every frozen block manifest.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from clairlet.research.phase17_schedules import (
    interleave,
    row_key,
    sha256_file,
    summarize_pool,
    take_exact,
    text_cell,
    token_sum,
    type_status,
    update_boundaries,
)
from clairlet.research.phase17_training import lr_multiplier
from clairlet.research.phase18_data import (
    PHASE18_BLOCK_TOKENS,
    PHASE18_TOTAL_UPDATES,
    PHASE18_UPDATES_PER_BLOCK,
)


def compute_phase18_step_lr(
    global_step: int,
    *,
    base_lr: float,
    lr_override: float | None,
    block_step: int,
    block_steps: int,
) -> float:
    """Compute exact step LR: baseline 600-step cosine OR bounded block-level LR override."""
    if lr_override is None:
        return base_lr * lr_multiplier(global_step, warmup_steps=24, total_steps=PHASE18_TOTAL_UPDATES)
    progress = block_step / max(1, block_steps)
    factor = 0.85 + 0.15 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return max(1e-5, min(1e-4, lr_override * factor))


def _difficulty_score(row: dict[str, Any]) -> tuple[int, int, int]:
    """Deterministic structural difficulty proxy for curriculum ordering (no label leakage)."""
    type_tier = {
        "boolean": 1,
        "enum": 1,
        "time": 2,
        "number": 2,
        "duration": 3,
        "date": 3,
        "text": 4,
        "list": 5,
        "object": 5,
    }.get(str(row["field_type"]), 3)
    sup = int(row["supervised_tokens"])
    prompt = int(row["prompt_tokens"])
    return (type_tier, sup, prompt)


def _reserve_protected_typed_core(
    synthetic_rows: list[dict[str, Any]],
    rng: random.Random,
    spent_in_block: set[tuple[str, str]],
    prior_usage: Counter[tuple[str, str]],
) -> list[dict[str, Any]]:
    """Reserve guaranteed coverage of all 9 types, boolean polarities, and missingness."""
    reserve: list[dict[str, Any]] = []
    quotas: list[tuple[tuple[str, str], int]] = [
        (("boolean", "true"), 16),
        (("boolean", "false"), 16),
        (("boolean", "missing"), 6),
        (("date", "present"), 16),
        (("list", "present"), 12),
        (("duration", "present"), 16),
        (("object", "present"), 10),
        (("enum", "present"), 10),
        (("enum", "missing"), 8),
        (("number", "present"), 12),
        (("number", "missing"), 6),
        (("text", "present"), 12),
        (("text", "missing"), 10),
        (("time", "present"), 12),
    ]
    for key, amount in quotas:
        eligible = [r for r in synthetic_rows if type_status(r) == key and row_key(r) not in spent_in_block]
        # Prefer least-previously-used slots for diversity across epochs
        eligible.sort(key=lambda r: (prior_usage[row_key(r)], rng.random()))
        chosen = eligible[: min(amount, len(eligible))]
        for r in chosen:
            tagged = {**r, "selection_reason": "protected_typed_core"}
            reserve.append(tagged)
            spent_in_block.add(row_key(r))
    return reserve


def _take_exact_prefer_fresh(
    pool: list[dict[str, Any]],
    target: int,
    rng: random.Random,
    spent_in_block: set[tuple[str, str]],
    prior_usage: Counter[tuple[str, str]],
    selection_reason: str,
) -> list[dict[str, Any]]:
    """Select exact `target` supervised tokens without within-block duplicates, preferring fresher rows."""
    if target <= 0:
        return []
    available = [r for r in pool if row_key(r) not in spent_in_block]
    if not available:
        raise ValueError(f"Empty pool when selecting {target} tokens for {selection_reason}")
    # First try unseen / least-used tier; fall back to full available pool if exact subset needs more rows
    min_use = min(prior_usage[row_key(r)] for r in available)
    fresh = [r for r in available if prior_usage[row_key(r)] == min_use]
    chosen: list[dict[str, Any]]
    if token_sum(fresh) >= target:
        try:
            chosen = take_exact(fresh, target, rng, spent_in_block)
        except ValueError:
            chosen = take_exact(available, target, rng, spent_in_block)
    else:
        chosen = take_exact(available, target, rng, spent_in_block)
    return [{**r, "selection_reason": selection_reason} for r in chosen]


def _select_skill_rows(
    candidates: list[dict[str, Any]],
    *,
    field_type: str,
    expected_status: str | None,
    source_preference: str,
    max_tokens: int,
    rng: random.Random,
    spent_in_block: set[tuple[str, str]],
    prior_usage: Counter[tuple[str, str]],
    max_repeats: int,
    selection_reason: str,
) -> list[dict[str, Any]]:
    """Select up to `max_tokens` verified candidate rows matching a skill prescription."""
    matched = []
    for row in candidates:
        k = row_key(row)
        if k in spent_in_block or prior_usage[k] >= max_repeats:
            continue
        kind, st = type_status(row)
        if kind != field_type:
            continue
        if expected_status is not None and st != expected_status:
            continue
        origin = str(row.get("pool_origin", ""))
        if source_preference == "natural" and "natural" not in origin:
            continue
        if source_preference == "synthetic" and "synthetic" not in origin:
            continue
        if source_preference == "publisher" and "publisher" not in origin:
            continue
        matched.append(row)

    matched.sort(key=lambda r: (prior_usage[row_key(r)], rng.random()))
    selected: list[dict[str, Any]] = []
    running = 0
    for row in matched:
        w = int(row["supervised_tokens"])
        if running + w > max_tokens:
            continue
        selected.append({**row, "selection_reason": selection_reason})
        spent_in_block.add(row_key(row))
        running += w
        if running >= max_tokens:
            break
    return selected


def build_phase18_block_schedule(
    *,
    seed: int,
    arm: str,
    block_index: int,
    train_synthetic: list[dict[str, Any]],
    train_natural: list[dict[str, Any]],
    mining_reserve: list[dict[str, Any]],
    mining_probe: list[dict[str, Any]],
    prior_slot_usage: Counter[tuple[str, str]],
    natural_fraction: float,
    type_multipliers: dict[str, float] | None = None,
    missing_target_fraction: float | None = None,
    curriculum_ordering: str = "interleaved",
    admitted_mining_ids: list[str] | None = None,
    admit_skills: list[dict[str, Any]] | None = None,
    targeted_replay_ids: list[str] | None = None,
    block_tokens: int = PHASE18_BLOCK_TOKENS,
    updates_per_block: int = PHASE18_UPDATES_PER_BLOCK,
    max_repeats: int = 2,
) -> dict[str, Any]:
    """Construct one exact 12,000-token, 150-update block schedule and full exposure metadata."""
    if not (0.075 - 1e-9 <= natural_fraction <= 0.50 + 1e-9):
        raise ValueError(f"natural_fraction={natural_fraction} outside [0.075, 0.50]")

    rng = random.Random(seed * 100 + block_index)
    spent_in_block: set[tuple[str, str]] = set()

    nat_target_total = int(round(block_tokens * natural_fraction))
    syn_target_total = block_tokens - nat_target_total

    mining_by_key = {row_key(r): r for r in (mining_reserve + mining_probe)}
    train_by_key = {row_key(r): r for r in (train_synthetic + train_natural)}

    natural_selected: list[dict[str, Any]] = []
    synthetic_selected: list[dict[str, Any]] = []

    def _is_natural(row: dict[str, Any]) -> bool:
        return row.get("source_dataset") == "rajpurkar/squad_v2"

    # 1. Integrate explicit admitted mining IDs
    for sid in admitted_mining_ids or []:
        a, b = sid.split("::", 1)
        key = (a, b)
        if key in spent_in_block or key not in mining_by_key:
            continue
        row = {**mining_by_key[key], "selection_reason": "admitted_mining_id"}
        if _is_natural(row):
            if token_sum(natural_selected) + int(row["supervised_tokens"]) <= nat_target_total:
                natural_selected.append(row)
                spent_in_block.add(key)
        else:
            if token_sum(synthetic_selected) + int(row["supervised_tokens"]) <= syn_target_total - 2500:
                synthetic_selected.append(row)
                spent_in_block.add(key)

    # 2. Integrate skill-level verified mining admissions (preferring unseen mining_reserve first!)
    for req in admit_skills or []:
        ftype = str(req["field_type"])
        status = req.get("expected_status")
        src_pref = str(req.get("source_preference", "any"))
        req_max = int(req["max_tokens"])

        # Prefer unseen mining_reserve; only spill into mining_probe if reserve is exhausted
        chosen = _select_skill_rows(
            mining_reserve,
            field_type=ftype,
            expected_status=status,
            source_preference=src_pref,
            max_tokens=req_max,
            rng=rng,
            spent_in_block=spent_in_block,
            prior_usage=prior_slot_usage,
            max_repeats=max_repeats,
            selection_reason=f"admitted_mining_reserve:{ftype}",
        )
        rem_tok = req_max - token_sum(chosen)
        if rem_tok >= 20:
            chosen.extend(
                _select_skill_rows(
                    mining_probe,
                    field_type=ftype,
                    expected_status=status,
                    source_preference=src_pref,
                    max_tokens=rem_tok,
                    rng=rng,
                    spent_in_block=spent_in_block,
                    prior_usage=prior_slot_usage,
                    max_repeats=max_repeats,
                    selection_reason=f"admitted_mining_probe:{ftype}",
                )
            )
        for row in chosen:
            w = int(row["supervised_tokens"])
            if _is_natural(row):
                if token_sum(natural_selected) + w <= nat_target_total:
                    natural_selected.append(row)
                else:
                    spent_in_block.discard(row_key(row))
            else:
                if token_sum(synthetic_selected) + w <= syn_target_total - 2500:
                    synthetic_selected.append(row)
                else:
                    spent_in_block.discard(row_key(row))

    # 3. Integrate explicit targeted replay IDs from training pool
    for sid in targeted_replay_ids or []:
        a, b = sid.split("::", 1)
        key = (a, b)
        if key in spent_in_block or key not in train_by_key:
            continue
        row = {**train_by_key[key], "selection_reason": "targeted_replay"}
        w = int(row["supervised_tokens"])
        if _is_natural(row):
            if token_sum(natural_selected) + w <= nat_target_total:
                natural_selected.append(row)
                spent_in_block.add(key)
        else:
            if token_sum(synthetic_selected) + w <= syn_target_total - 2500:
                synthetic_selected.append(row)
                spent_in_block.add(key)

    # 4. Protected typed core (always present in every block across every arm)
    core_rows = _reserve_protected_typed_core(train_synthetic, rng, spent_in_block, prior_slot_usage)
    synthetic_selected.extend(core_rows)

    # 5. Fill natural target exactly (including natural missing balance where available)
    nat_remaining = nat_target_total - token_sum(natural_selected)
    if nat_remaining > 0:
        # Include up to 36 tokens of natural missing (12 slots x 3 tokens) if available
        nat_miss_pool = text_cell(train_natural, "en", "missing")
        avail_nat_miss_tok = token_sum([r for r in nat_miss_pool if row_key(r) not in spent_in_block])
        nat_miss_target = min(36, avail_nat_miss_tok, nat_remaining)
        # Keep multiple of 3 (each null completion is 3 tokens)
        nat_miss_target = (nat_miss_target // 3) * 3
        if nat_miss_target > 0:
            natural_selected.extend(
                _take_exact_prefer_fresh(
                    nat_miss_pool,
                    nat_miss_target,
                    rng,
                    spent_in_block,
                    prior_slot_usage,
                    "base_natural_missing",
                )
            )
            nat_remaining = nat_target_total - token_sum(natural_selected)
        if nat_remaining > 0:
            natural_selected.extend(
                _take_exact_prefer_fresh(
                    text_cell(train_natural, "en", "present"),
                    nat_remaining,
                    rng,
                    spent_in_block,
                    prior_slot_usage,
                    "base_natural_present",
                )
            )

    # 6. Apply optional missingness target boost on synthetic pool
    if missing_target_fraction is not None:
        desired_missing_toks = int(round(block_tokens * missing_target_fraction))
        cur_missing_toks = token_sum(
            [r for r in (natural_selected + synthetic_selected) if r["expected_status"] == "missing"]
        )
        need_miss = max(0, desired_missing_toks - cur_missing_toks)
        syn_miss_pool = [r for r in train_synthetic if r["expected_status"] == "missing" and row_key(r) not in spent_in_block]
        avail_miss = token_sum(syn_miss_pool)
        take_miss = min(need_miss, avail_miss, max(0, syn_target_total - token_sum(synthetic_selected) - 300))
        take_miss = (take_miss // 3) * 3
        if take_miss > 0:
            try:
                synthetic_selected.extend(
                    _take_exact_prefer_fresh(
                        syn_miss_pool,
                        take_miss,
                        rng,
                        spent_in_block,
                        prior_slot_usage,
                        "adaptive_missing_balance",
                    )
                )
            except ValueError:
                pass

    # 7. Apply optional type_multipliers to allocate additional synthetic budget to prioritized types
    multipliers = {k: float(v) for k, v in (type_multipliers or {}).items() if float(v) > 1.0}
    if multipliers:
        # Compute baseline per-type token share in train_synthetic
        syn_type_tot: Counter[str] = Counter()
        for r in train_synthetic:
            syn_type_tot[str(r["field_type"])] += int(r["supervised_tokens"])
        total_syn_pool = max(1, sum(syn_type_tot.values()))
        for ftype in sorted(multipliers, key=lambda t: (-multipliers[t], t)):
            mult = multipliers[ftype]
            base_share = syn_type_tot[ftype] / total_syn_pool
            extra_target = int(round(syn_target_total * base_share * (mult - 1.0)))
            syn_rem = syn_target_total - token_sum(synthetic_selected)
            # Leave >= 400 tokens headroom for exact subset-sum completion
            cap = min(extra_target, max(0, syn_rem - 400))
            if cap < 30:
                continue
            type_pool = [r for r in train_synthetic if r["field_type"] == ftype and row_key(r) not in spent_in_block]
            avail = token_sum(type_pool)
            actual_target = min(cap, max(0, avail - 40))
            if actual_target < 20:
                continue
            # Try exact or greedy within +/- 20 tokens
            type_pool.sort(key=lambda r: (prior_slot_usage[row_key(r)], rng.random()))
            added = 0
            for r in type_pool:
                w = int(r["supervised_tokens"])
                if added + w > actual_target:
                    continue
                synthetic_selected.append({**r, "selection_reason": f"type_multiplier:{ftype}"})
                spent_in_block.add(row_key(r))
                added += w
                if added >= actual_target:
                    break

    # 8. Fill remaining synthetic target to hit exact 12,000 supervised tokens
    syn_remaining = syn_target_total - token_sum(synthetic_selected)
    if syn_remaining < 0:
        raise RuntimeError(f"Synthetic allocation exceeded target by {-syn_remaining} tokens")
    if syn_remaining > 0:
        # Down-weighted types (< 1.0) are deprioritized into fallback pool
        downweighted = {k for k, v in (type_multipliers or {}).items() if float(v) < 1.0}
        primary_fill = [r for r in train_synthetic if r["field_type"] not in downweighted]
        if token_sum([r for r in primary_fill if row_key(r) not in spent_in_block]) >= syn_remaining:
            try:
                synthetic_selected.extend(
                    _take_exact_prefer_fresh(
                        primary_fill,
                        syn_remaining,
                        rng,
                        spent_in_block,
                        prior_slot_usage,
                        "base_synthetic",
                    )
                )
            except ValueError:
                synthetic_selected.extend(
                    _take_exact_prefer_fresh(
                        train_synthetic,
                        syn_remaining,
                        rng,
                        spent_in_block,
                        prior_slot_usage,
                        "base_synthetic",
                    )
                )
        else:
            synthetic_selected.extend(
                _take_exact_prefer_fresh(
                    train_synthetic,
                    syn_remaining,
                    rng,
                    spent_in_block,
                    prior_slot_usage,
                    "base_synthetic",
                )
            )

    # 9. Apply curriculum ordering while interleaving natural and synthetic evenly across updates
    if curriculum_ordering == "easy_to_hard":
        synthetic_selected.sort(key=_difficulty_score)
        natural_selected.sort(key=_difficulty_score)
    elif curriculum_ordering == "hard_first":
        synthetic_selected.sort(key=_difficulty_score, reverse=True)
        natural_selected.sort(key=_difficulty_score, reverse=True)
    else:
        rng.shuffle(synthetic_selected)
        rng.shuffle(natural_selected)

    ordered_rows = interleave(synthetic_selected, natural_selected)
    if token_sum(ordered_rows) != block_tokens:
        raise RuntimeError(f"Block token sum {token_sum(ordered_rows)} != {block_tokens}")
    if len({row_key(r) for r in ordered_rows}) != len(ordered_rows):
        raise RuntimeError("Duplicate slot detected within a single 12,000-token block")

    boundaries = update_boundaries(
        ordered_rows, milestone_tokens=block_tokens, updates_per_milestone=updates_per_block
    )

    # Compute rich exposure telemetry
    reason_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"rows": 0, "tokens": 0})
    origin_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"rows": 0, "tokens": 0})
    repeat_slots = 0
    for r in ordered_rows:
        rc = str(r.get("selection_reason", "unknown"))
        orig = str(r.get("pool_origin", "unknown"))
        reason_counts[rc]["rows"] += 1
        reason_counts[rc]["tokens"] += int(r["supervised_tokens"])
        origin_counts[orig]["rows"] += 1
        origin_counts[orig]["tokens"] += int(r["supervised_tokens"])
        if prior_slot_usage[row_key(r)] > 0:
            repeat_slots += 1

    # Stable digest of row ordering
    order_digest = hashlib.sha256(
        "\n".join(f"{r['record_id']}::{r['field_name']}" for r in ordered_rows).encode("utf-8")
    ).hexdigest()

    return {
        "seed": seed,
        "arm": arm,
        "block_index": block_index,
        "block_tokens": block_tokens,
        "updates_per_block": updates_per_block,
        "natural_fraction_requested": round(natural_fraction, 4),
        "natural_fraction_actual": round(token_sum(natural_selected) / block_tokens, 6),
        "synthetic_tokens": token_sum(synthetic_selected),
        "natural_tokens": token_sum(natural_selected),
        "curriculum_ordering": curriculum_ordering,
        "order_sha256": order_digest,
        "repeat_slots_from_prior_blocks": repeat_slots,
        "fresh_slots_this_block": len(ordered_rows) - repeat_slots,
        "selection_reasons": {k: dict(v) for k, v in sorted(reason_counts.items())},
        "pool_origins": {k: dict(v) for k, v in sorted(origin_counts.items())},
        "pool_summary": summarize_pool(ordered_rows),
        "optimizer_update_end_rows": boundaries,
        "rows": ordered_rows,
    }


def write_frozen_block_schedule(
    block_plan: dict[str, Any],
    *,
    schedule_path: Path,
    manifest_path: Path,
    root: Path,
) -> dict[str, Any]:
    """Freeze a block's exact JSONL rows and manifest JSON with SHA-256 digests."""
    schedule_path.parent.mkdir(parents=True, exist_ok=True)
    rows = block_plan["rows"]
    with schedule_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {k: v for k, v in block_plan.items() if k != "rows"}
    manifest["schedule_file"] = str(schedule_path.relative_to(root))
    manifest["schedule_sha256"] = sha256_file(schedule_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest
