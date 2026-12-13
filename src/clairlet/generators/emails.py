"""Generator family 3: Emails and conversational requests with corrections and negation."""

from __future__ import annotations

import random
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

SENDERS = [
    ("Mariana Ribeiro", "mariana@aurora-ops.io", "Marcos Ribeiro"),
    ("Claire Vance", "cvance@heliosdata.org", "Clara Vance"),
    ("Rafael Nogueira", "rafael@brisa-tech.com.br", "Rafaela Nogueira"),
]


class EmailRequestGenerator(BaseGenerator):
    family_name = "emails_and_requests"
    schema_family = "conversational_email"

    def build_world_state(self, rng: random.Random, cfg: GeneratorConfig) -> dict[str, Any]:
        sender, email, distractor_name = rng.choice(SENDERS)
        initial_seats = rng.randint(10, 40)
        corrected_seats = initial_seats + rng.choice([-4, 5, 12])
        has_correction = cfg.difficulty != Difficulty.EASY
        final_seats = corrected_seats if has_correction else initial_seats
        urgency = rng.choice(["low", "normal", "urgent"])
        approved = rng.choice([True, False])
        budget_mentioned = cfg.difficulty != Difficulty.HARD or rng.random() > 0.5
        budget = rng.randint(2000, 15000) if budget_mentioned else None
        ticket_id = f"REQ-{rng.randint(1000, 9999)}"
        return {
            "template_variant": f"email_{cfg.language}_{'corr' if has_correction else 'direct'}",
            "sender": sender,
            "email": email,
            "distractor_name": distractor_name,
            "initial_seats": initial_seats,
            "final_seats": final_seats,
            "has_correction": has_correction,
            "urgency": urgency,
            "approved": approved,
            "budget": budget,
            "ticket_id": ticket_id,
        }

    def render_document(
        self, world: dict[str, Any], rng: random.Random, cfg: GeneratorConfig
    ) -> tuple[str, dict[str, FieldSpec], list[str]]:
        pt = cfg.language == "pt"
        if pt:
            body = [
                f"De: {world['sender']} <{world['email']}>",
                f"Assunto: Solicitação {world['ticket_id']} - Licenças",
                "",
                f"Olá equipe, aqui é {world['sender']}.",
            ]
            if cfg.include_distractors:
                body.append(f"Em cópia está {world['distractor_name']}, que apenas acompanhará.")
            if world["has_correction"]:
                body.append(f"Inicialmente pedimos {world['initial_seats']} assentos, mas por favor ignore esse número.")
                body.append(f"Precisamos exatamente de {world['final_seats']} assentos ativos.")
            else:
                body.append(f"Precisamos de {world['final_seats']} assentos ativos.")
            body.append(f"Prioridade: {world['urgency']}.")
            body.append("Aprovação da diretoria: " + ("sim, aprovado ontem." if world["approved"] else "não foi aprovado ainda."))
            body.append(f"Orçamento máximo: {world['budget']} USD." if world["budget"] else "Orçamento ainda não definido.")
        else:
            body = [
                f"From: {world['sender']} <{world['email']}>",
                f"Subject: Request {world['ticket_id']} - Seat Provisioning",
                "",
                f"Hi team, this is {world['sender']}.",
            ]
            if cfg.include_distractors:
                body.append(f"CC'd {world['distractor_name']} for visibility only (not the requester).")
            if world["has_correction"]:
                body.append(f"Earlier I asked for {world['initial_seats']} seats — please disregard that figure.")
                body.append(f"We actually need {world['final_seats']} seats provisioned.")
            else:
                body.append(f"Please provision {world['final_seats']} seats.")
            body.append(f"Priority level: {world['urgency']}.")
            body.append("Manager sign-off: " + ("Yes, approved." if world["approved"] else "No, not approved yet."))
            body.append(f"Approved budget cap: {world['budget']} USD." if world["budget"] else "No budget cap has been set yet.")

        doc = "\n".join(body)
        fields = {
            "requester_name": FieldSpec(name="requester_name", type=FieldType.TEXT, instructions="Primary requester name (not CC'd contacts)."),
            "ticket_id": FieldSpec(name="ticket_id", type=FieldType.TEXT, instructions="Request ticket identifier."),
            "requested_seats": FieldSpec(name="requested_seats", type=FieldType.NUMBER, integer=True, instructions="Final requested number of seats after any corrections."),
            "urgency": FieldSpec(name="urgency", type=FieldType.ENUM, enum=["low", "normal", "urgent"]),
            "is_approved": FieldSpec(name="is_approved", type=FieldType.BOOLEAN, instructions="Whether manager approval has been granted."),
            "budget_usd": FieldSpec(name="budget_usd", type=FieldType.NUMBER, integer=True, nullable=True, unit="USD", instructions="Budget cap in USD if specified; null otherwise."),
        }
        protected = [world["sender"], world["ticket_id"], str(world["final_seats"]), world["urgency"]]
        if world["budget"] is not None:
            protected.append(str(world["budget"]))
        return doc, fields, protected

    def solve(
        self, world: dict[str, Any], doc_text: str, fields: dict[str, FieldSpec], cfg: GeneratorConfig
    ) -> dict[str, FieldLabel]:
        b = world["budget"]
        return {
            "requester_name": FieldLabel(value=world["sender"], status=ValueStatus.PRESENT, evidence_spans=find_all_spans(doc_text, world["sender"])[:1], verification_tier=VerificationTier.GOLD, verification_method="executable_solver:emails", solver_name="EmailSolver"),
            "ticket_id": FieldLabel(value=world["ticket_id"], status=ValueStatus.PRESENT, evidence_spans=find_all_spans(doc_text, world["ticket_id"])[:1], verification_tier=VerificationTier.GOLD, verification_method="executable_solver:emails", solver_name="EmailSolver"),
            "requested_seats": FieldLabel(value=world["final_seats"], normalized_value=str(world["final_seats"]), status=ValueStatus.PRESENT, verification_tier=VerificationTier.GOLD, verification_method="executable_solver:emails", solver_name="EmailSolver"),
            "urgency": FieldLabel(value=world["urgency"], status=ValueStatus.PRESENT, evidence_spans=find_all_spans(doc_text, world["urgency"])[:1], verification_tier=VerificationTier.GOLD, verification_method="executable_solver:emails", solver_name="EmailSolver"),
            "is_approved": FieldLabel(value=world["approved"], status=ValueStatus.PRESENT, verification_tier=VerificationTier.GOLD, verification_method="executable_solver:emails", solver_name="EmailSolver"),
            "budget_usd": FieldLabel(value=b, normalized_value=str(b) if b is not None else None, unit="USD" if b is not None else None, status=ValueStatus.PRESENT if b is not None else ValueStatus.EXPLICIT_NULL, verification_tier=VerificationTier.GOLD, verification_method="executable_solver:emails", solver_name="EmailSolver"),
        }
