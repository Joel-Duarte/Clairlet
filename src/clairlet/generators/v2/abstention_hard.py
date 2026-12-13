"""Forge v2 family 4: Missing values, negations, plausible distractors, and genuine ambiguity abstention."""

from __future__ import annotations

import random
from typing import Any

from clairlet.generators.base import BaseGenerator, GeneratorConfig, find_all_spans
from clairlet.schemas.canonical import (
    FieldLabel,
    FieldSpec,
    FieldType,
    ValueStatus,
    VerificationTier,
)


class AbstentionHardGenerator(BaseGenerator):
    family_name = "abstention_hard"
    schema_family = "v2_abstention"

    def build_world_state(self, rng: random.Random, cfg: GeneratorConfig) -> dict[str, Any]:
        del cfg
        primary_org = rng.choice(["Vortex Freight Ltd.", "Cairn Logistics Co.", "Solano Supply S.A.", "Atlas Maritime AG"])
        distractor_org = rng.choice(["Meridian Broker LLC", "Beacon Courier Group", "Boreal Holdings"])
        ref_id = f"CLM-{rng.randint(10000, 99999)}"
        has_escalation = rng.random() < 0.35
        escalation_owner = rng.choice(["Helena Cruz", "Devon Brooks", "Lia Santos"]) if has_escalation else None
        is_approved = rng.choice([True, False])
        ambiguous_slash = f"0{rng.randint(1, 9)}/0{rng.randint(1, 9)}/2026"
        while ambiguous_slash[:2] == ambiguous_slash[3:5]:
            ambiguous_slash = f"0{rng.randint(1, 9)}/0{rng.randint(1, 9)}/2026"
        present_fee = rng.randint(50, 450)
        fee_negated = rng.random() < 0.65

        return {
            "template_variant": f"abstention_{'esc' if has_escalation else 'null'}_{rng.randint(0, 2)}",
            "primary_org": primary_org,
            "distractor_org": distractor_org,
            "ref_id": ref_id,
            "escalation_owner": escalation_owner,
            "is_approved": is_approved,
            "ambiguous_slash": ambiguous_slash,
            "present_fee": present_fee,
            "fee_negated": fee_negated,
        }

    def render_document(
        self, world: dict[str, Any], rng: random.Random, cfg: GeneratorConfig
    ) -> tuple[str, dict[str, FieldSpec], list[str]]:
        del rng
        if cfg.language == "pt":
            esc_text = (
                f"Responsável pelo escalonamento: {world['escalation_owner']}."
                if world["escalation_owner"]
                else "Responsável pelo escalonamento: TBD (a ser designado pelo comitê)."
            )
            fee_text = (
                "Cláusula de multa: não há cobrança de multa rescisória neste contrato."
                if world["fee_negated"]
                else f"Multa contratual fixa: USD {world['present_fee']}.00."
            )
            app_text = "Status de aprovação: APROVADO." if world["is_approved"] else "Status de aprovação: REJEITADO (sem data de aprovação emitida)."
            doc = (
                f"RELATÓRIO DE SINISTRO {world['ref_id']}\n"
                f"Seguradora principal titular: {world['primary_org']}.\n"
                f"Corretor intermediário apenas para contato (não é a seguradora): {world['distractor_org']}.\n"
                f"{app_text}\n"
                f"{esc_text}\n"
                f"{fee_text}\n"
                f"Data manuscrita sem especificação de formato dia/mês vs mês/dia: {world['ambiguous_slash']}."
            )
            fields = {
                "claim_id": FieldSpec(name="claim_id", type=FieldType.TEXT, instructions="Claim reference code."),
                "primary_insurer": FieldSpec(name="primary_insurer", type=FieldType.TEXT, instructions="Primary underwriting insurer only (exclude intermediary broker)."),
                "escalation_owner": FieldSpec(name="escalation_owner", type=FieldType.TEXT, instructions="Named escalation manager if already assigned, or null if TBD/unknown."),
                "is_approved": FieldSpec(name="is_approved", type=FieldType.BOOLEAN, instructions="True if claim is approved, False if rejected."),
                "penalty_fee": FieldSpec(name="penalty_fee", type=FieldType.NUMBER, unit="USD", integer=True, instructions="Explicit rescission penalty amount if charged, otherwise null when waived or absent."),
                "inspection_date": FieldSpec(name="inspection_date", type=FieldType.DATE, instructions="Unambiguous ISO date YYYY-MM-DD; return null if date format is genuinely ambiguous."),
            }
        else:
            esc_text = (
                f"Assigned escalation lead: {world['escalation_owner']}."
                if world["escalation_owner"]
                else "Assigned escalation lead: unknown / TBD pending board sign-off."
            )
            fee_text = (
                "Cancellation penalty fee: explicitly waived — no penalty fee applies."
                if world["fee_negated"]
                else f"Standard cancellation penalty fee: USD {world['present_fee']}."
            )
            app_text = "Approval status: APPROVED." if world["is_approved"] else "Approval status: REJECTED (approval certificate not issued)."
            doc = (
                f"COMPLIANCE REVIEW RECORD {world['ref_id']}\n"
                f"Primary underwriting insurer: {world['primary_org']}.\n"
                f"Secondary forwarding broker (do NOT confuse with insurer): {world['distractor_org']}.\n"
                f"{app_text}\n"
                f"{esc_text}\n"
                f"{fee_text}\n"
                f"Handwritten inspection stamp without stated DD/MM or MM/DD convention: {world['ambiguous_slash']}."
            )
            fields = {
                "claim_id": FieldSpec(name="claim_id", type=FieldType.TEXT, instructions="Compliance review reference ID."),
                "primary_insurer": FieldSpec(name="primary_insurer", type=FieldType.TEXT, instructions="Primary underwriting insurer name (not the forwarding broker)."),
                "escalation_owner": FieldSpec(name="escalation_owner", type=FieldType.TEXT, instructions="Named escalation lead if designated, otherwise null if TBD/unknown."),
                "is_approved": FieldSpec(name="is_approved", type=FieldType.BOOLEAN, instructions="True if approved, False if rejected."),
                "penalty_fee": FieldSpec(name="penalty_fee", type=FieldType.NUMBER, unit="USD", integer=True, instructions="Numeric penalty fee in USD if applicable, else null when negated or none applies."),
                "inspection_date": FieldSpec(name="inspection_date", type=FieldType.DATE, instructions="Unambiguous ISO date YYYY-MM-DD; return null if date day/month order is ambiguous."),
            }
        protected = [world["ref_id"], world["primary_org"]]
        if world["escalation_owner"]:
            protected.append(world["escalation_owner"])
        return doc, fields, protected

    def solve(
        self, world: dict[str, Any], doc_text: str, fields: dict[str, FieldSpec], cfg: GeneratorConfig
    ) -> dict[str, FieldLabel]:
        del fields, cfg
        labels: dict[str, FieldLabel] = {
            "claim_id": FieldLabel(
                value=world["ref_id"],
                normalized_value=world["ref_id"],
                status=ValueStatus.PRESENT,
                evidence_spans=find_all_spans(doc_text, world["ref_id"]),
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="AbstentionHardSolver",
            ),
            "primary_insurer": FieldLabel(
                value=world["primary_org"],
                normalized_value=world["primary_org"],
                status=ValueStatus.PRESENT,
                evidence_spans=find_all_spans(doc_text, world["primary_org"]),
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="AbstentionHardSolver",
            ),
            "is_approved": FieldLabel(
                value=bool(world["is_approved"]),
                normalized_value=bool(world["is_approved"]),
                status=ValueStatus.PRESENT,
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="AbstentionHardSolver",
            ),
            "inspection_date": FieldLabel(
                value=None,
                normalized_value=None,
                status=ValueStatus.AMBIGUOUS,
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="AbstentionHardSolver",
                notes="Ambiguous slash date without convention requires abstention.",
            ),
        }
        if world["escalation_owner"]:
            labels["escalation_owner"] = FieldLabel(
                value=world["escalation_owner"],
                normalized_value=world["escalation_owner"],
                status=ValueStatus.PRESENT,
                evidence_spans=find_all_spans(doc_text, world["escalation_owner"]),
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="AbstentionHardSolver",
            )
        else:
            labels["escalation_owner"] = FieldLabel(
                value=None,
                normalized_value=None,
                status=ValueStatus.MISSING,
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="AbstentionHardSolver",
            )

        if world["fee_negated"]:
            labels["penalty_fee"] = FieldLabel(
                value=None,
                normalized_value=None,
                status=ValueStatus.MISSING,
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="AbstentionHardSolver",
            )
        else:
            labels["penalty_fee"] = FieldLabel(
                value=int(world["present_fee"]),
                normalized_value=str(world["present_fee"]),
                status=ValueStatus.PRESENT,
                unit="USD",
                evidence_spans=find_all_spans(doc_text, str(world["present_fee"])),
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="AbstentionHardSolver",
            )
        return labels
