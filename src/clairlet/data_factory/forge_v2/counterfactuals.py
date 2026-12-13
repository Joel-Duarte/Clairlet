"""Counterfactual world-state perturbation and paired verification engine for Forge v2.

Generates minimally perturbed `(base, perturbed)` world-state pairs rendered with
aligned layout/phrasing seeds, deterministically verifies every field as `changed`
vs `invariant`, and keeps complete counterfactual groups inside a single `family_key`
and `partition_role`.
"""

from __future__ import annotations

import datetime as dt
import random
from dataclasses import dataclass

from clairlet.data_factory.forge_v2.renderers import render_bundle, sample_render_style
from clairlet.data_factory.forge_v2.scenarios import ENUM_SETS, SCENARIO_REGISTRY
from clairlet.data_factory.forge_v2.solvers import VerifiedSlotOutcome, solve_and_verify_bundle
from clairlet.data_factory.forge_v2.world_state import WorldState

COUNTERFACTUAL_SCENARIOS: tuple[str, ...] = (
    "competing_dates_timeline",
    "amendment_supersession",
    "authorization_negation_conditional",
    "unit_conversion_competing_numbers",
    "line_item_financial_association",
    "ordered_repeated_list_tracking",
    "nested_object_dossier",
    "travel_booking_itinerary",
    "time_schedule_shift",
    "enum_policy_classification",
    "duration_sla_intervals",
    "medical_incident_triage",
)


@dataclass
class CounterfactualGroupResult:
    """Verified paired base + perturbed slot records belonging to one counterfactual group."""

    group_id: str
    mutation_name: str
    scenario_family: str
    renderer_family: str
    family_key: str
    changed_fields: list[str]
    invariant_fields: list[str]
    base_outcomes: list[VerifiedSlotOutcome]
    perturbed_outcomes: list[VerifiedSlotOutcome]
    valid: bool
    error: str | None = None


def perturb_world_state(base: WorldState, rng: random.Random) -> tuple[WorldState, str]:
    """Return a minimally perturbed deep copy of `base` and the deterministic mutation label."""
    pert = base.deep_clone()
    pert.world_id = f"{base.world_id}_cf"
    fam = base.scenario_family

    if fam == "competing_dates_timeline":
        ev_last = pert.events[2]
        assert ev_last.event_date is not None
        ev_last.event_date = ev_last.event_date + dt.timedelta(days=rng.randint(5, 14))
        return pert, "shift_latest_inspection_date"

    if fam == "amendment_supersession":
        if rng.random() < 0.5:
            r_amt = pert.revisions[0]
            r_amt.revised_value = round(float(r_amt.revised_value) + rng.choice([250.0, 475.5, 620.0]), 2)
            return pert, "amend_contract_price"
        pert.extra["penalty_waived"] = not bool(pert.extra["penalty_waived"])
        return pert, "flip_penalty_waiver"

    if fam == "authorization_negation_conditional":
        if rng.random() < 0.5:
            pert.decisions[0].base_approved = not pert.decisions[0].base_approved
            return pert, "reverse_approval_decision"
        c_cond = pert.decisions[1]
        assert c_cond.threshold_value is not None
        if c_cond.exception_triggered:
            c_cond.exception_triggered = False
            c_cond.observed_value = float(int(c_cond.threshold_value) - 75)
        else:
            c_cond.exception_triggered = True
            c_cond.observed_value = float(int(c_cond.threshold_value) + 115)
        return pert, "cross_conditional_threshold"

    if fam == "unit_conversion_competing_numbers":
        m_gross = pert.measurements[2]
        m_disc = pert.measurements[3]
        m_net = pert.measurements[4]
        new_disc = 0.0 if float(m_disc.raw_value) > 0.0 else 210.0
        m_disc.raw_value = new_disc
        m_disc.target_value = new_disc
        m_disc.is_zero = (new_disc == 0.0)
        new_tax = round((float(m_gross.raw_value) - new_disc) * 0.10, 2)
        new_net = round(float(m_gross.raw_value) - new_disc + new_tax, 2)
        pert.extra["tax"] = new_tax
        m_net.raw_value = new_net
        m_net.target_value = new_net
        return pert, "toggle_zero_discount"

    if fam == "line_item_financial_association":
        t_idx = int(pert.extra["target_idx"]) % len(pert.items)
        pert.items[t_idx].unit_price = round(pert.items[t_idx].unit_price + rng.choice([15.0, 32.5, 48.0]), 2)
        return pert, "amend_line_item_unit_price"

    if fam == "ordered_repeated_list_tracking":
        pert.ordered_tags.append(pert.ordered_tags[0])
        return pert, "append_repeated_checkpoint"

    if fam == "nested_object_dossier":
        assets = pert.extra["assets"]
        t_idx = int(pert.extra["target_idx"]) % len(assets)
        cur_status = assets[t_idx]["status"]
        alt_statuses = [s for s in ENUM_SETS["compliance_verdict"] if s != cur_status]
        assets[t_idx]["status"] = rng.choice(alt_statuses)
        return pert, "alter_nested_asset_status"

    if fam == "travel_booking_itinerary":
        if rng.random() < 0.5:
            pert.bookings[1].status = "confirmed" if pert.bookings[1].status == "cancelled" else "cancelled"
            return pert, "toggle_secondary_booking_cancellation"
        pert.bookings[0].baggage_count = 2 if pert.bookings[0].baggage_count == 0 else 0
        return pert, "toggle_zero_baggage_count"

    if fam == "time_schedule_shift":
        cur_h = int(pert.extra["cutoff_h"])
        pert.extra["cutoff_h"] = cur_h - 1 if cur_h >= 19 else cur_h + 1
        return pert, "shift_cutoff_hour"

    if fam == "enum_policy_classification":
        cur = pert.enum_states["active_verdict"]
        decoy = pert.enum_states["decoy_verdict"]
        candidates = [v for v in ENUM_SETS["compliance_verdict"] if v not in (cur, decoy)]
        pert.enum_states["active_verdict"] = rng.choice(candidates)
        return pert, "swap_compliance_verdict"

    if fam == "duration_sla_intervals":
        if pert.extra["iso_comp"]:
            pert.extra["iso_comp"] = {}
            return pert, "zero_out_retention_duration"
        pert.extra["iso_comp"] = {"days": 21}
        return pert, "activate_retention_duration"

    if fam == "medical_incident_triage":
        pert.extra["allergies_present"] = not bool(pert.extra["allergies_present"])
        return pert, "flip_allergy_reporting"

    raise ValueError(f"No counterfactual perturbation defined for scenario {fam!r}")


def generate_counterfactual_group(
    *,
    scenario_family: str,
    renderer_family: str,
    lang: str,
    seed: int,
    partition_role: str = "mining_reserve",
    reservoir_category: str = "E_mining_and_counterfactual",
) -> CounterfactualGroupResult:
    """Build, render, solve, and verify one complete `(base, perturbed)` counterfactual group."""
    program = SCENARIO_REGISTRY[scenario_family]
    rng = random.Random(seed)
    base_world = program.build_world(rng, lang, seed)
    pert_world, mutation_name = perturb_world_state(base_world, rng)

    compile_seed = seed * 31 + 7
    render_seed = seed * 37 + 13
    style = sample_render_style(random.Random(render_seed))

    base_bundle = program.compile_bundle(base_world, random.Random(compile_seed))
    pert_bundle = program.compile_bundle(pert_world, random.Random(compile_seed))

    base_doc = render_bundle(base_bundle, renderer_family, random.Random(render_seed), style=style)
    pert_doc = render_bundle(pert_bundle, renderer_family, random.Random(render_seed), style=style)

    # Deterministically classify every target field as `changed` vs `invariant`
    base_map = {t.field_name: t for t in base_bundle.targets}
    pert_map = {t.field_name: t for t in pert_bundle.targets}
    deltas: dict[str, str] = {}
    changed_fields: list[str] = []
    invariant_fields: list[str] = []

    for fname, bt in base_map.items():
        pt = pert_map.get(fname)
        if pt is None:
            continue
        is_changed = (
            bt.expected_status != pt.expected_status
            or bt.expected_value != pt.expected_value
            or type(bt.expected_value) is not type(pt.expected_value)
        )
        if is_changed:
            deltas[fname] = "changed"
            changed_fields.append(fname)
        else:
            deltas[fname] = "invariant"
            invariant_fields.append(fname)

    group_id = f"cf_{scenario_family[:8]}_{renderer_family[:8]}_{seed}"
    family_key = f"forge_v2/{scenario_family}__{renderer_family}"

    # Verify both documents independently via the deterministic solver + evidence verifier
    base_outcomes = solve_and_verify_bundle(
        base_bundle,
        base_doc,
        partition_role=partition_role,
        reservoir_category=reservoir_category,
        counterfactual_group=group_id,
        counterfactual_role="base",
        counterfactual_deltas=deltas,
        family_key_override=family_key,
    )
    pert_outcomes = solve_and_verify_bundle(
        pert_bundle,
        pert_doc,
        partition_role=partition_role,
        reservoir_category=reservoir_category,
        counterfactual_group=group_id,
        counterfactual_role="perturbed",
        counterfactual_deltas=deltas,
        family_key_override=family_key,
    )

    all_ok = (
        len(changed_fields) >= 1
        and len(invariant_fields) >= 1
        and all(o.status == "admitted" for o in base_outcomes)
        and all(o.status == "admitted" for o in pert_outcomes)
    )
    err = None
    if not all_ok:
        if len(changed_fields) < 1:
            err = "no_changed_fields"
        elif len(invariant_fields) < 1:
            err = "no_invariant_fields"
        else:
            bad = [
                f"{o.record.get('field_name')}:{o.errors}"
                for o in (*base_outcomes, *pert_outcomes)
                if o.status != "admitted"
            ]
            err = f"slot_verification_failed:{','.join(bad[:3])}"

    return CounterfactualGroupResult(
        group_id=group_id,
        mutation_name=mutation_name,
        scenario_family=scenario_family,
        renderer_family=renderer_family,
        family_key=family_key,
        changed_fields=changed_fields,
        invariant_fields=invariant_fields,
        base_outcomes=base_outcomes,
        perturbed_outcomes=pert_outcomes,
        valid=all_ok,
        error=err,
    )
