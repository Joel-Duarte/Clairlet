"""Streaming seeded orchestrator for Clairlet Forge v2 synthetic dataset generation.

Generates reproducible, world-state-driven, solver-and-evidence-verified synthetic
slot records at 100k+ scale with:
- Clean disjoint unseen-family evaluation holdout (`UNSEEN_FAMILY_PAIRS`)
- Balanced coverage across all 9 canonical field types (`text`, `number`, `date`,
  `time`, `duration`, `boolean`, `enum`, `list`, `object`)
- Orthogonal composition of 14 semantic scenarios x 18 document genres x 5 languages
- Paired base/perturbed counterfactual groups (`counterfactual_pairs.jsonl`)
- Explicit preservation of non-training-compatible observability states
  (`ambiguous`, `explicit_null`, `explicit_empty` -> `unsupported_states.jsonl`)
- Optional full Flash tokenizer + BPE + EOS + token-cap + XGrammar verification
- Streaming JSONL + Zstd Parquet outputs and comprehensive JSON telemetry report.
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from clairlet.data_factory.contracts import (
    sha256_file,
    stable_hash,
    write_parquet_from_jsonl,
)
from clairlet.data_factory.forge_v2.counterfactuals import (
    COUNTERFACTUAL_SCENARIOS,
    generate_counterfactual_group,
)
from clairlet.data_factory.forge_v2.multilingual import (
    SUPPORTED_LANGUAGES,
    pick_language,
)
from clairlet.data_factory.forge_v2.renderers import (
    RENDERER_FAMILIES,
    render_bundle,
    sample_render_style,
)
from clairlet.data_factory.forge_v2.scenarios import (
    SCENARIO_FAMILIES,
    SCENARIO_REGISTRY,
    SCENARIOS_BY_TYPE,
)
from clairlet.data_factory.forge_v2.solvers import (
    GENERATOR_VERSION,
    RENDERER_VERSION,
    SOLVER_VERSION,
    SOURCE_DATASET,
    solve_and_verify_bundle,
)
from clairlet.data_factory.schema import SUPPORTED_FIELD_TYPES


def build_family_splits() -> tuple[frozenset[tuple[str, str]], frozenset[tuple[str, str]]]:
    """Deterministically partition all 14x18 = 252 `(scenario, renderer)` pairs.

    Uses a Latin-diagonal holdout `(s_idx + r_idx) % 7 == 0` so that:
    - `unseen_pairs` has exactly 36 disjoint pairs covering ALL 14 scenarios and ALL 18 renderers.
    - `train_pairs` has exactly 216 pairs covering ALL 14 scenarios and ALL 18 renderers.
    - Overlap between `train_pairs` and `unseen_pairs` is strictly empty.
    """
    train_pairs: set[tuple[str, str]] = set()
    unseen_pairs: set[tuple[str, str]] = set()
    for s_idx, scen in enumerate(SCENARIO_FAMILIES):
        for r_idx, rend in enumerate(RENDERER_FAMILIES):
            if (s_idx + r_idx) % 7 == 0:
                unseen_pairs.add((scen, rend))
            else:
                train_pairs.add((scen, rend))
    return frozenset(train_pairs), frozenset(unseen_pairs)


TRAIN_FAMILY_PAIRS, UNSEEN_FAMILY_PAIRS = build_family_splits()

TRAIN_RENDERERS_BY_SCENARIO: dict[str, tuple[str, ...]] = {
    scen: tuple(r for r in RENDERER_FAMILIES if (scen, r) in TRAIN_FAMILY_PAIRS)
    for scen in SCENARIO_FAMILIES
}
UNSEEN_RENDERERS_BY_SCENARIO: dict[str, tuple[str, ...]] = {
    scen: tuple(r for r in RENDERER_FAMILIES if (scen, r) in UNSEEN_FAMILY_PAIRS)
    for scen in SCENARIO_FAMILIES
}


@dataclass
class ForgeV2Config:
    """Configuration for a reproducible Forge v2 dataset generation run."""

    target_candidates: int = 100_000
    seed: int = 19000
    output_dir: Path = Path("data/phase19/forge_v2")
    report_path: Path = Path("artifacts/phase19_cache/forge_v2_report.json")
    verify_flash_contract: bool = True
    check_grammar: bool = True
    write_parquet: bool = True
    unseen_fraction: float = 0.08
    counterfactual_fraction: float = 0.12
    unsupported_stream_fraction: float = 0.05
    multilingual_hard_fraction: float = 0.03


class ForgeV2Engine:
    """Streaming orchestrator generating and verifying Forge v2 synthetic datasets."""

    def __init__(self, config: ForgeV2Config) -> None:
        self.cfg = config
        self._checker: Any = None
        if self.cfg.verify_flash_contract:
            from clairlet.data_factory.contracts import FlashContractChecker

            self._checker = FlashContractChecker()

    def run(self) -> dict[str, Any]:
        """Execute full streaming generation, verification, Parquet export, and reporting."""
        t0 = time.time()
        out_dir = self.cfg.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        self.cfg.report_path.parent.mkdir(parents=True, exist_ok=True)

        paths = {
            "admitted_jsonl": out_dir / "admitted.jsonl",
            "admitted_parquet": out_dir / "admitted.parquet",
            "unseen_family_eval": out_dir / "unseen_family_eval.jsonl",
            "counterfactual_pairs": out_dir / "counterfactual_pairs.jsonl",
            "unsupported_states": out_dir / "unsupported_states.jsonl",
            "quarantined": out_dir / "quarantined.jsonl",
            "rejected": out_dir / "rejected.jsonl",
        }

        rng = random.Random(self.cfg.seed)
        target_total = max(100, int(self.cfg.target_candidates))

        n_unseen_target = max(18, int(target_total * self.cfg.unseen_fraction))
        n_cf_target = max(24, int(target_total * self.cfg.counterfactual_fraction))
        n_unsup_target = max(18, int(target_total * self.cfg.unsupported_stream_fraction))
        n_ml_target = max(12, int(target_total * self.cfg.multilingual_hard_fraction))
        n_train_target = max(40, target_total - n_unseen_target - n_cf_target - n_unsup_target - n_ml_target)

        # Streaming counters
        counts = Counter[str]()
        by_type_all = Counter[str]()
        by_type_admitted = Counter[str]()
        by_type_unseen = Counter[str]()
        by_skill = Counter[str]()
        by_lang = Counter[str]()
        by_genre = Counter[str]()
        by_obs = Counter[str]()
        by_difficulty = Counter[str]()
        by_scenario = Counter[str]()
        by_renderer = Counter[str]()
        rejection_reasons = Counter[str]()
        quarantine_reasons = Counter[str]()

        train_families_seen: set[str] = set()
        unseen_families_seen: set[str] = set()
        cf_groups_seen: set[str] = set()
        cf_deltas = Counter[str]()
        seen_slot_keys: set[str] = set()

        seed_cursor = self.cfg.seed * 1000

        def next_seed() -> int:
            nonlocal seed_cursor
            seed_cursor += 1
            return seed_cursor

        with (
            paths["admitted_jsonl"].open("w", encoding="utf-8") as fh_admitted,
            paths["unseen_family_eval"].open("w", encoding="utf-8") as fh_unseen,
            paths["counterfactual_pairs"].open("w", encoding="utf-8") as fh_cf,
            paths["unsupported_states"].open("w", encoding="utf-8") as fh_unsup,
            paths["quarantined"].open("w", encoding="utf-8") as fh_quar,
            paths["rejected"].open("w", encoding="utf-8") as fh_rej,
        ):

            def _write_row(fh: Any, row: dict[str, Any]) -> None:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

            def _record_meta_stats(row: dict[str, Any], bucket: str) -> None:
                ft = str(row.get("field_type", "unknown"))
                by_type_all[ft] += 1
                if bucket == "admitted":
                    by_type_admitted[ft] += 1
                elif bucket == "unseen_family_eval":
                    by_type_unseen[ft] += 1
                by_skill[str(row.get("semantic_skill", "unknown"))] += 1
                by_lang[str(row.get("language", "unknown"))] += 1
                by_genre[str(row.get("document_genre", "unknown"))] += 1
                by_obs[str(row.get("observability_state", "unknown"))] += 1
                by_difficulty[str(row.get("difficulty", "unknown"))] += 1
                by_scenario[str(row.get("generator_family", "unknown"))] += 1
                by_renderer[str(row.get("renderer_family", "unknown"))] += 1

            def _emit_verified_outcome(
                row: dict[str, Any],
                solver_status: str,
                solver_errors: list[str],
                dest_bucket: str,
                *,
                allow_dedup: bool = True,
            ) -> bool:
                """Route one candidate slot through dedup + optional Flash contract check."""
                counts["candidates_total"] += 1

                if solver_status == "rejected":
                    counts["rejected"] += 1
                    for e in solver_errors:
                        rejection_reasons[e.split(":")[0]] += 1
                    _write_row(fh_rej, row)
                    _record_meta_stats(row, "rejected")
                    return False

                if allow_dedup:
                    dedup_key = stable_hash(
                        f"{row.get('document_text', '')}\x1f{row.get('field_name', '')}\x1f{row.get('field_instructions', '')}"
                    )[:24]
                    if dedup_key in seen_slot_keys:
                        row = dict(row)
                        row["admission_tier"] = "quarantined"
                        row["partition_role"] = "quarantined"
                        row["quarantine_reason"] = "duplicate_document_slot"
                        counts["quarantined"] += 1
                        quarantine_reasons["duplicate_document_slot"] += 1
                        _write_row(fh_quar, row)
                        _record_meta_stats(row, "quarantined")
                        return False
                    seen_slot_keys.add(dedup_key)

                if solver_status == "unsupported_state":
                    counts["unsupported_states"] += 1
                    _write_row(fh_unsup, row)
                    _record_meta_stats(row, "unsupported_states")
                    return True

                # Training-compatible slot: run FlashContractChecker if enabled
                if self._checker is not None:
                    checked_row, flash_errs = self._checker.check_and_materialize(
                        row, check_grammar=self.cfg.check_grammar
                    )
                    counts["flash_checked"] += 1
                    if flash_errs:
                        checked_row["partition_role"] = "rejected"
                        checked_row["admission_tier"] = "quarantined"
                        checked_row["verification_tier"] = "rejected"
                        checked_row["training_compatible"] = False
                        checked_row["rejection_reason"] = ";".join(flash_errs)
                        counts["rejected"] += 1
                        for e in flash_errs:
                            rejection_reasons[e.split(":")[0]] += 1
                        _write_row(fh_rej, checked_row)
                        _record_meta_stats(checked_row, "rejected")
                        return False
                    counts["flash_verified"] += 1
                    row = checked_row

                if dest_bucket == "admitted":
                    counts["admitted"] += 1
                    train_families_seen.add(str(row["family_key"]))
                    _write_row(fh_admitted, row)
                elif dest_bucket == "unseen_family_eval":
                    counts["unseen_family_eval"] += 1
                    unseen_families_seen.add(str(row["family_key"]))
                    _write_row(fh_unseen, row)
                elif dest_bucket == "counterfactual_pairs":
                    counts["counterfactual_pairs"] += 1
                    if row.get("counterfactual_group"):
                        cf_groups_seen.add(str(row["counterfactual_group"]))
                    cf_deltas[str(row.get("counterfactual_expected_delta", "none"))] += 1
                    _write_row(fh_cf, row)
                else:
                    raise ValueError(f"Unknown destination bucket: {dest_bucket!r}")

                _record_meta_stats(row, dest_bucket)
                return True

            def _run_balanced_stream(
                *,
                slot_budget: int,
                dest_bucket: str,
                partition_role: str,
                renderers_by_scenario: dict[str, tuple[str, ...]],
                forced_languages: tuple[str, ...] | None = None,
                balance_counter: Counter[str] | None = None,
            ) -> None:
                emitted = 0
                stream_type_counts = balance_counter if balance_counter is not None else Counter[str]()
                base_total = sum(stream_type_counts[ft] for ft in SUPPORTED_FIELD_TYPES)
                per_type_goal = max(1, (base_total + slot_budget) // len(SUPPORTED_FIELD_TYPES))
                per_type_soft_cap = int(per_type_goal * 1.04) + 2

                while emitted < slot_budget:
                    # Pick the field type furthest behind its balanced quota
                    min_cnt = min(stream_type_counts[ft] for ft in SUPPORTED_FIELD_TYPES)
                    lagging = [ft for ft in SUPPORTED_FIELD_TYPES if stream_type_counts[ft] == min_cnt]
                    target_ft = rng.choice(lagging)

                    scen_name = rng.choice(SCENARIOS_BY_TYPE[target_ft])
                    avail_rends = renderers_by_scenario[scen_name]
                    min_r = min(by_renderer[r] for r in avail_rends)
                    lagging_rends = [r for r in avail_rends if by_renderer[r] <= min_r + 2]
                    rend_name = rng.choice(lagging_rends)
                    lang = rng.choice(forced_languages) if forced_languages else pick_language(rng)

                    w_seed = next_seed()
                    local_rng = random.Random(w_seed)
                    prog = SCENARIO_REGISTRY[scen_name]
                    world = prog.build_world(local_rng, lang, w_seed)
                    bundle = prog.compile_bundle(world, local_rng)
                    style = sample_render_style(local_rng)
                    rendered = render_bundle(bundle, rend_name, local_rng, style=style)

                    # Keep slots that match lagging/under-cap types (always keep target_ft!)
                    selected_names: set[str] = set()
                    for t in bundle.targets:
                        if t.field_type == target_ft or stream_type_counts[t.field_type] < per_type_soft_cap:
                            selected_names.add(t.field_name)

                    outcomes = solve_and_verify_bundle(
                        bundle,
                        rendered,
                        partition_role=partition_role,
                        reservoir_category="B_forge_v2_synthetic",
                        target_filter=selected_names,
                    )
                    for o in outcomes:
                        if emitted >= slot_budget:
                            break
                        _emit_verified_outcome(o.record, o.status, o.errors, dest_bucket)
                        if balance_counter is None and o.status == "admitted":
                            stream_type_counts[str(o.record.get("field_type", ""))] += 1
                        emitted += 1

            # 1. Balanced Held-out Unseen-Family Eval Stream (strictly UNSEEN_FAMILY_PAIRS)
            _run_balanced_stream(
                slot_budget=n_unseen_target,
                dest_bucket="unseen_family_eval",
                partition_role="unseen_family_eval",
                renderers_by_scenario=UNSEEN_RENDERERS_BY_SCENARIO,
            )

            # 2. Dedicated Observability & Unsupported-State Stream
            unsup_emitted = 0
            obs_prog = SCENARIO_REGISTRY["distractor_missingness_observability"]
            while unsup_emitted < n_unsup_target:
                w_seed = next_seed()
                local_rng = random.Random(w_seed)
                lang = pick_language(rng)
                rend_name = rng.choice(TRAIN_RENDERERS_BY_SCENARIO["distractor_missingness_observability"])
                world = obs_prog.build_world(local_rng, lang, w_seed)
                world.extra["include_unsupported"] = True
                bundle = obs_prog.compile_bundle(world, local_rng)
                rendered = render_bundle(bundle, rend_name, local_rng)
                outcomes = solve_and_verify_bundle(
                    bundle,
                    rendered,
                    partition_role="train",
                    reservoir_category="B_forge_v2_synthetic",
                )
                for o in outcomes:
                    if unsup_emitted >= n_unsup_target:
                        break
                    _emit_verified_outcome(o.record, o.status, o.errors, "admitted")
                    unsup_emitted += 1

            # 3. Dedicated Counterfactual Pairs Stream (strictly TRAIN_FAMILY_PAIRS)
            cf_emitted = 0
            while cf_emitted < n_cf_target:
                scen_name = rng.choice(COUNTERFACTUAL_SCENARIOS)
                rend_name = rng.choice(TRAIN_RENDERERS_BY_SCENARIO[scen_name])
                lang = pick_language(rng)
                cf_seed = next_seed()
                group = generate_counterfactual_group(
                    scenario_family=scen_name,
                    renderer_family=rend_name,
                    lang=lang,
                    seed=cf_seed,
                    partition_role="mining_reserve",
                    reservoir_category="E_mining_and_counterfactual",
                )
                if not group.valid:
                    # Emit any failing outcomes cleanly to rejected (never silently drop)
                    for o in (*group.base_outcomes, *group.perturbed_outcomes):
                        _emit_verified_outcome(
                            o.record,
                            "rejected",
                            o.errors or [group.error or "counterfactual_group_invalid"],
                            "counterfactual_pairs",
                            allow_dedup=False,
                        )
                        cf_emitted += 1
                    continue

                # Pre-check Flash contract on the entire group before admitting so pairs stay complete!
                group_rows: list[tuple[dict[str, Any], list[str]]] = []
                group_ok = True
                for o in (*group.base_outcomes, *group.perturbed_outcomes):
                    if self._checker is not None:
                        checked, ferrs = self._checker.check_and_materialize(
                            o.record, check_grammar=self.cfg.check_grammar
                        )
                        counts["flash_checked"] += 1
                        if ferrs:
                            group_ok = False
                            group_rows.append((checked, ferrs))
                        else:
                            counts["flash_verified"] += 1
                            group_rows.append((checked, []))
                    else:
                        group_rows.append((o.record, []))

                if not group_ok:
                    for row, ferrs in group_rows:
                        row = dict(row)
                        row["partition_role"] = "rejected"
                        row["admission_tier"] = "quarantined"
                        row["training_compatible"] = False
                        row["rejection_reason"] = ";".join(ferrs or ["counterfactual_peer_failed"])
                        counts["candidates_total"] += 1
                        counts["rejected"] += 1
                        for e in ferrs or ["counterfactual_peer_failed"]:
                            rejection_reasons[e.split(":")[0]] += 1
                        _write_row(fh_rej, row)
                        _record_meta_stats(row, "rejected")
                        cf_emitted += 1
                else:
                    cf_groups_seen.add(group.group_id)
                    for row, _ in group_rows:
                        counts["candidates_total"] += 1
                        counts["counterfactual_pairs"] += 1
                        cf_deltas[str(row.get("counterfactual_expected_delta", "none"))] += 1
                        _write_row(fh_cf, row)
                        _record_meta_stats(row, "counterfactual_pairs")
                        cf_emitted += 1

            # 4. Multilingual Hard Mixed Stream (non-English verified locales across train)
            non_en = tuple(lang for lang in SUPPORTED_LANGUAGES if lang != "en")
            _run_balanced_stream(
                slot_budget=n_ml_target,
                dest_bucket="admitted",
                partition_role="train",
                renderers_by_scenario=TRAIN_RENDERERS_BY_SCENARIO,
                forced_languages=non_en,
            )

            # 5. Balanced Train Stream (strictly TRAIN_FAMILY_PAIRS, globally balanced across all 9 types)
            _run_balanced_stream(
                slot_budget=n_train_target,
                dest_bucket="admitted",
                partition_role="train",
                renderers_by_scenario=TRAIN_RENDERERS_BY_SCENARIO,
                balance_counter=by_type_all,
            )

        parquet_rows = 0
        if self.cfg.write_parquet:
            parquet_rows = write_parquet_from_jsonl(paths["admitted_jsonl"], paths["admitted_parquet"])

        elapsed = round(time.time() - t0, 2)
        overlap = sorted(train_families_seen & unseen_families_seen)
        dup_count = quarantine_reasons.get("duplicate_document_slot", 0)
        dup_rate = round(dup_count / max(1, counts["candidates_total"]), 6)

        checksums: dict[str, str] = {}
        for label, p in paths.items():
            if p.exists():
                checksums[label] = sha256_file(p)

        report: dict[str, Any] = {
            "source_dataset": SOURCE_DATASET,
            "generator_version": GENERATOR_VERSION,
            "renderer_version": RENDERER_VERSION,
            "solver_version": SOLVER_VERSION,
            "seed": self.cfg.seed,
            "target_candidates": self.cfg.target_candidates,
            "elapsed_seconds": elapsed,
            "flash_contract_enabled": self.cfg.verify_flash_contract,
            "grammar_check_enabled": self.cfg.check_grammar,
            "counts": {
                "candidates_total": counts["candidates_total"],
                "admitted": counts["admitted"],
                "admitted_parquet_rows": parquet_rows,
                "unseen_family_eval": counts["unseen_family_eval"],
                "counterfactual_pairs": counts["counterfactual_pairs"],
                "counterfactual_groups": len(cf_groups_seen),
                "unsupported_states": counts["unsupported_states"],
                "quarantined": counts["quarantined"],
                "rejected": counts["rejected"],
                "flash_checked": counts["flash_checked"],
                "flash_verified": counts["flash_verified"],
            },
            "counterfactual_deltas": dict(sorted(cf_deltas.items())),
            "breakdowns": {
                "by_field_type_all": dict(sorted(by_type_all.items())),
                "by_field_type_admitted": dict(sorted(by_type_admitted.items())),
                "by_field_type_unseen_eval": dict(sorted(by_type_unseen.items())),
                "by_semantic_skill": dict(sorted(by_skill.items())),
                "by_language": dict(sorted(by_lang.items())),
                "by_document_genre": dict(sorted(by_genre.items())),
                "by_observability_state": dict(sorted(by_obs.items())),
                "by_difficulty": dict(sorted(by_difficulty.items())),
                "by_scenario_family": dict(sorted(by_scenario.items())),
                "by_renderer_family": dict(sorted(by_renderer.items())),
            },
            "family_diversity": {
                "total_scenario_families": len(SCENARIO_FAMILIES),
                "total_renderer_families": len(RENDERER_FAMILIES),
                "configured_train_pairs": len(TRAIN_FAMILY_PAIRS),
                "configured_unseen_pairs": len(UNSEEN_FAMILY_PAIRS),
                "observed_train_family_keys": len(train_families_seen),
                "observed_unseen_family_keys": len(unseen_families_seen),
                "train_unseen_family_overlap_count": len(overlap),
            },
            "quality_diagnostics": {
                "duplicate_slots": dup_count,
                "duplicate_rate": dup_rate,
                "rejection_reasons": dict(sorted(rejection_reasons.items())),
                "quarantine_reasons": dict(sorted(quarantine_reasons.items())),
            },
            "artifacts": {label: str(p) for label, p in paths.items() if p.exists()},
            "sha256": checksums,
        }

        self.cfg.report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return report
