"""Generator family 2: Reservations, schedules, and travel bookings."""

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

CITIES = [
    ("Lisbon", "LIS", "Madrid", "MAD"),
    ("São Paulo", "GRU", "Recife", "REC"),
    ("Chicago", "ORD", "Toronto", "YYZ"),
    ("Tokyo", "HND", "Osaka", "KIX"),
]
PASSENGERS = ["Ana Beatriz Costa", "Ana Maria Costa", "David Kowalski", "David K. Kowalski", "Sofia Mendes", "Lucas Ferreira"]


class TravelReservationGenerator(BaseGenerator):
    family_name = "travel_reservations"
    schema_family = "booking_itinerary"

    def build_world_state(self, rng: random.Random, cfg: GeneratorConfig) -> dict[str, Any]:
        orig_city, orig_code, dst_city, dst_code = rng.choice(CITIES)
        ref_date = date(2026, rng.randint(2, 10), rng.randint(1, 20))
        lead_days = rng.randint(3, 18)
        dep_date = ref_date + timedelta(days=lead_days)
        stay_nights = rng.randint(2, 9)
        ret_date = dep_date + timedelta(days=stay_nights)
        rebooked = cfg.difficulty == Difficulty.HARD
        if rebooked:
            final_dep = dep_date + timedelta(days=2)
            final_stay = stay_nights - 1
            final_ret = final_dep + timedelta(days=final_stay)
        else:
            final_dep = dep_date
            final_stay = stay_nights
            final_ret = ret_date

        pnr = "".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ23456789", k=6))
        cancelled_pnr = "".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ23456789", k=6))
        pax = rng.sample(PASSENGERS, rng.randint(1, 3))
        seat_assigned = cfg.difficulty != Difficulty.HARD or rng.random() > 0.35
        seat = f"{rng.randint(4, 28)}{rng.choice(['A', 'C', 'D', 'F'])}" if seat_assigned else None

        return {
            "template_variant": f"travel_{cfg.language}_{'rebook' if rebooked else 'std'}",
            "reference_date": ref_date.isoformat(),
            "orig_city": orig_city,
            "orig_code": orig_code,
            "dst_city": dst_city,
            "dst_code": dst_code,
            "orig_dep": dep_date.isoformat(),
            "orig_ret": ret_date.isoformat(),
            "final_dep": final_dep.isoformat(),
            "final_ret": final_ret.isoformat(),
            "trip_days": final_stay,
            "pnr": pnr,
            "cancelled_pnr": cancelled_pnr,
            "rebooked": rebooked,
            "passengers": pax,
            "seat": seat,
            "dep_time": f"{rng.randint(6, 21):02d}:{rng.choice(['00', '15', '30', '45'])}",
            "cabin": rng.choice(["economy", "premium_economy", "business"]),
        }

    def render_document(
        self, world: dict[str, Any], rng: random.Random, cfg: GeneratorConfig
    ) -> tuple[str, dict[str, FieldSpec], list[str]]:
        pt = cfg.language == "pt"
        pax_str = ", ".join(world["passengers"])
        lines = []
        if pt:
            lines.append(f"CONFIRMAÇÃO DE RESERVA AÉREA (Data de referência: {world['reference_date']})")
            lines.append(f"Código localizador ativo (PNR): {world['pnr']}")
            if world["rebooked"]:
                lines.append(f"Reserva anterior cancelada: {world['cancelled_pnr']} (ida era {world['orig_dep']}, retorno {world['orig_ret']})")
                lines.append(f"Nova data de embarque confirmada: {world['final_dep']} às {world['dep_time']}")
                lines.append(f"Nova data de retorno: {world['final_ret']}")
            else:
                lines.append(f"Rota: {world['orig_city']} ({world['orig_code']}) -> {world['dst_city']} ({world['dst_code']})")
                lines.append(f"Embarque: {world['final_dep']} às {world['dep_time']}")
                lines.append(f"Retorno: {world['final_ret']}")
            lines.append(f"Passageiros: {pax_str}")
            lines.append(f"Classe: {world['cabin']}")
            lines.append(f"Assento atribuído: {world['seat'] if world['seat'] else 'a definir no check-in'}")
        else:
            lines.append(f"FLIGHT ITINERARY & BOOKING CONFIRMATION (Issued: {world['reference_date']})")
            lines.append(f"Active Confirmation Code (PNR): {world['pnr']}")
            if world["rebooked"]:
                lines.append(f"Voided prior booking: {world['cancelled_pnr']} (original departure {world['orig_dep']}, return {world['orig_ret']})")
                lines.append(f"Confirmed rebooked departure: {world['final_dep']} at {world['dep_time']}")
                lines.append(f"Confirmed rebooked return: {world['final_ret']}")
            else:
                lines.append(f"Route: {world['orig_city']} ({world['orig_code']}) -> {world['dst_city']} ({world['dst_code']})")
                lines.append(f"Departure: {world['final_dep']} at {world['dep_time']}")
                lines.append(f"Return: {world['final_ret']}")
            lines.append(f"Passengers: {pax_str}")
            lines.append(f"Cabin Class: {world['cabin']}")
            lines.append(f"Assigned Seat: {world['seat'] if world['seat'] else 'Not assigned yet'}")

        doc = "\n".join(lines)
        fields = {
            "pnr": FieldSpec(name="pnr", type=FieldType.TEXT, instructions="Active PNR booking code." if not pt else "Código localizador ativo."),
            "departure_date": FieldSpec(name="departure_date", type=FieldType.DATE, instructions="Confirmed departure date." if not pt else "Data confirmada de embarque."),
            "departure_time": FieldSpec(name="departure_time", type=FieldType.TIME, instructions="Departure local time (HH:MM)." if not pt else "Horário de embarque (HH:MM)."),
            "trip_duration_days": FieldSpec(name="trip_duration_days", type=FieldType.DURATION, unit="days", integer=True, instructions="Number of days between confirmed departure and return."),
            "passengers": FieldSpec(name="passengers", type=FieldType.LIST, items="text", instructions="Passenger names in order."),
            "assigned_seat": FieldSpec(name="assigned_seat", type=FieldType.TEXT, nullable=True, instructions="Seat code if assigned; null if pending check-in."),
            "cabin": FieldSpec(name="cabin", type=FieldType.ENUM, enum=["economy", "premium_economy", "business"]),
        }
        protected = [world["pnr"], world["final_dep"], world["dep_time"], world["cabin"], *world["passengers"]]
        if world["seat"]:
            protected.append(world["seat"])
        return doc, fields, protected

    def solve(
        self, world: dict[str, Any], doc_text: str, fields: dict[str, FieldSpec], cfg: GeneratorConfig
    ) -> dict[str, FieldLabel]:
        d1 = date.fromisoformat(world["final_dep"])
        d2 = date.fromisoformat(world["final_ret"])
        days = (d2 - d1).days
        seat = world["seat"]
        pax_spans = []
        for p in world["passengers"]:
            pax_spans.extend(find_all_spans(doc_text, p)[:1])
        return {
            "pnr": FieldLabel(value=world["pnr"], status=ValueStatus.PRESENT, evidence_spans=find_all_spans(doc_text, world["pnr"])[:1], verification_tier=VerificationTier.GOLD, verification_method="executable_solver:travel", solver_name="TravelSolver"),
            "departure_date": FieldLabel(value=world["final_dep"], normalized_value=world["final_dep"], status=ValueStatus.PRESENT, evidence_spans=find_all_spans(doc_text, world["final_dep"])[:1], verification_tier=VerificationTier.GOLD, verification_method="executable_solver:travel", solver_name="TravelSolver"),
            "departure_time": FieldLabel(value=world["dep_time"], normalized_value=world["dep_time"], status=ValueStatus.PRESENT, evidence_spans=find_all_spans(doc_text, world["dep_time"])[:1], verification_tier=VerificationTier.GOLD, verification_method="executable_solver:travel", solver_name="TravelSolver"),
            "trip_duration_days": FieldLabel(value=days, normalized_value=str(days), unit="days", status=ValueStatus.PRESENT, verification_tier=VerificationTier.GOLD, verification_method="executable_solver:travel_date_diff", solver_name="TravelSolver"),
            "passengers": FieldLabel(value=world["passengers"], status=ValueStatus.PRESENT, evidence_spans=pax_spans, verification_tier=VerificationTier.GOLD, verification_method="executable_solver:travel", solver_name="TravelSolver"),
            "assigned_seat": FieldLabel(value=seat, status=ValueStatus.PRESENT if seat else ValueStatus.EXPLICIT_NULL, evidence_spans=find_all_spans(doc_text, seat)[:1] if seat else [], verification_tier=VerificationTier.GOLD, verification_method="executable_solver:travel", solver_name="TravelSolver"),
            "cabin": FieldLabel(value=world["cabin"], status=ValueStatus.PRESENT, evidence_spans=find_all_spans(doc_text, world["cabin"])[:1], verification_tier=VerificationTier.GOLD, verification_method="executable_solver:travel", solver_name="TravelSolver"),
        }
