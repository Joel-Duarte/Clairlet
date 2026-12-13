"""Generator family 5: Contracts, policies, and conditional business rules with endorsements."""

from __future__ import annotations

import random
from datetime import date, timedelta
from typing import Any

from clairlet.generators.base import BaseGenerator, GeneratorConfig, find_all_spans
from clairlet.schemas.canonical import (
    Difficulty,
    FieldLabel,
    FieldSpec,
    FieldType,
    ValueStatus,
    VerificationTier,
)


class ContractPolicyGenerator(BaseGenerator):
    family_name = "contracts_and_policies"
    schema_family = "conditional_policy"

    def build_world_state(self, rng: random.Random, cfg: GeneratorConfig) -> dict[str, Any]:
        eval_date = date(2026, rng.randint(4, 9), rng.randint(1, 25))
        e1_start = eval_date - timedelta(days=30)
        e2_start = eval_date - timedelta(days=5) if cfg.difficulty != Difficulty.EASY else eval_date + timedelta(days=20)
        base_deductible = rng.choice([500, 1000, 2500])
        e1_deductible = base_deductible + 500
        e2_deductible = base_deductible + 1500

        base_notice = rng.choice([30, 45, 60])
        e1_notice = base_notice + 15

        # Precedence solver: highest numbered endorsement effective on eval_date wins
        active_deductible = base_deductible
        if e1_start <= eval_date:
            active_deductible = e1_deductible
        if e2_start <= eval_date:
            active_deductible = e2_deductible

        active_notice = e1_notice if e1_start <= eval_date else base_notice
        late_fee_waived = cfg.difficulty == Difficulty.HARD and rng.random() > 0.5
        return {
            "template_variant": f"policy_{cfg.language}_{cfg.difficulty.value}",
            "reference_date": eval_date.isoformat(),
            "e1_start": e1_start.isoformat(),
            "e2_start": e2_start.isoformat(),
            "base_deductible": base_deductible,
            "e1_deductible": e1_deductible,
            "e2_deductible": e2_deductible,
            "active_deductible": active_deductible,
            "base_notice": base_notice,
            "e1_notice": e1_notice,
            "active_notice": active_notice,
            "late_fee_waived": late_fee_waived,
            "policy_id": f"POL-{rng.randint(10000, 99999)}",
        }

    def render_document(
        self, world: dict[str, Any], rng: random.Random, cfg: GeneratorConfig
    ) -> tuple[str, dict[str, FieldSpec], list[str]]:
        pt = cfg.language == "pt"
        if pt:
            lines = [
                f"APÓLICE E ADITIVOS ({world['policy_id']})",
                "Regra de precedência: aditivos numerados prevalecem sobre o texto base e sobre aditivos de número inferior quando vigentes na data de consulta.",
                f"Texto Base: Franquia padrão de {world['base_deductible']} USD; aviso prévio de cancelamento de {world['base_notice']} dias.",
                f"Aditivo 1 (vigência a partir de {world['e1_start']}): Altera a franquia para {world['e1_deductible']} USD e o aviso prévio para {world['e1_notice']} dias.",
                f"Aditivo 2 (vigência a partir de {world['e2_start']}): Altera a franquia para {world['e2_deductible']} USD.",
                "Multa por atraso: " + ("isentada integralmente." if world["late_fee_waived"] else "aplicável conforme cláusula 9."),
            ]
        else:
            lines = [
                f"MASTER POLICY & ENDORSEMENTS ({world['policy_id']})",
                "Order of precedence: a numbered endorsement prevails over the base policy and lower-numbered endorsements once effective on the evaluation date.",
                f"Base Text: Standard deductible is {world['base_deductible']} USD; cancellation notice is {world['base_notice']} days.",
                f"Endorsement 1 (effective {world['e1_start']}): Sets deductible to {world['e1_deductible']} USD and cancellation notice to {world['e1_notice']} days.",
                f"Endorsement 2 (effective {world['e2_start']}): Sets deductible to {world['e2_deductible']} USD.",
                "Late-payment fee: " + ("waived in full." if world["late_fee_waived"] else "applies per Section 9."),
            ]
        doc = "\n".join(lines)
        ref = world["reference_date"]
        fields = {
            "policy_id": FieldSpec(name="policy_id", type=FieldType.TEXT, instructions="Policy identifier."),
            "effective_deductible_usd": FieldSpec(name="effective_deductible_usd", type=FieldType.NUMBER, integer=True, unit="USD", instructions=f"Deductible in force on {ref} under precedence rules."),
            "cancellation_notice_days": FieldSpec(name="cancellation_notice_days", type=FieldType.DURATION, integer=True, unit="days", instructions=f"Cancellation notice period in force on {ref}."),
            "late_fee_waived": FieldSpec(name="late_fee_waived", type=FieldType.BOOLEAN, instructions="Whether late-payment fees are waived."),
        }
        protected = [world["policy_id"], str(world["active_deductible"]), str(world["active_notice"])]
        return doc, fields, protected

    def solve(
        self, world: dict[str, Any], doc_text: str, fields: dict[str, FieldSpec], cfg: GeneratorConfig
    ) -> dict[str, FieldLabel]:
        eval_d = date.fromisoformat(world["reference_date"])
        e1_d = date.fromisoformat(world["e1_start"])
        e2_d = date.fromisoformat(world["e2_start"])

        deductible = world["base_deductible"]
        if e1_d <= eval_d:
            deductible = world["e1_deductible"]
        if e2_d <= eval_d:
            deductible = world["e2_deductible"]
        notice = world["e1_notice"] if e1_d <= eval_d else world["base_notice"]

        return {
            "policy_id": FieldLabel(value=world["policy_id"], status=ValueStatus.PRESENT, evidence_spans=find_all_spans(doc_text, world["policy_id"])[:1], verification_tier=VerificationTier.GOLD, verification_method="executable_solver:contracts", solver_name="ContractPrecedenceSolver"),
            "effective_deductible_usd": FieldLabel(value=deductible, normalized_value=str(deductible), unit="USD", status=ValueStatus.PRESENT, verification_tier=VerificationTier.GOLD, verification_method="executable_solver:contracts_precedence", solver_name="ContractPrecedenceSolver"),
            "cancellation_notice_days": FieldLabel(value=notice, normalized_value=str(notice), unit="days", status=ValueStatus.PRESENT, verification_tier=VerificationTier.GOLD, verification_method="executable_solver:contracts_precedence", solver_name="ContractPrecedenceSolver"),
            "late_fee_waived": FieldLabel(value=world["late_fee_waived"], status=ValueStatus.PRESENT, verification_tier=VerificationTier.GOLD, verification_method="executable_solver:contracts", solver_name="ContractPrecedenceSolver"),
        }
