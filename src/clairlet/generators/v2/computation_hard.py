"""Forge v2 family 3: Hard multi-step computation, conditional discounts, rounding, and underspecified nulls."""

from __future__ import annotations

import random
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from clairlet.generators.base import BaseGenerator, GeneratorConfig, format_money
from clairlet.schemas.canonical import (
    FieldLabel,
    FieldSpec,
    FieldType,
    ValueStatus,
    VerificationTier,
)


class ComputationHardGenerator(BaseGenerator):
    family_name = "computation_hard"
    schema_family = "v2_computation"

    def build_world_state(self, rng: random.Random, cfg: GeneratorConfig) -> dict[str, Any]:
        loc = rng.choice(["us", "eu"]) if cfg.number_format == "auto" else cfg.number_format
        currency = rng.choice(["USD", "EUR", "BRL", "GBP"])
        q1 = rng.randint(4, 18)
        p1 = Decimal(rng.randint(1550, 9550)) / Decimal("100")
        q2 = rng.randint(2, 12)
        p2 = Decimal(rng.randint(850, 4950)) / Decimal("100")
        total_qty = q1 + q2

        threshold = rng.choice([12, 15, 20])
        high_disc = Decimal(rng.choice(["0.12", "0.15"]))
        low_disc = Decimal("0.05")
        disc_rate = high_disc if total_qty >= threshold else low_disc

        tax_rate = Decimal(rng.choice(["0.07", "0.10", "0.19", "0.21"]))
        shipping = Decimal(rng.choice(["18.00", "25.50", "40.00"]))

        raw_subtotal = Decimal(q1) * p1 + Decimal(q2) * p2
        discount_amt = (raw_subtotal * disc_rate).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        discounted = raw_subtotal - discount_amt
        tax_amt = (discounted * tax_rate).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        final_total = (discounted + tax_amt + shipping).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

        customs_missing = rng.random() < 0.45

        return {
            "template_variant": f"cond_invoice_{loc}",
            "locale_fmt": loc,
            "currency": currency,
            "q1": q1,
            "p1": p1,
            "q2": q2,
            "p2": p2,
            "threshold": threshold,
            "high_disc_pct": int(high_disc * 100),
            "low_disc_pct": int(low_disc * 100),
            "tax_pct": int(tax_rate * 100),
            "shipping": shipping,
            "raw_subtotal": raw_subtotal.quantize(Decimal("0.01")),
            "discounted_subtotal": discounted.quantize(Decimal("0.01")),
            "final_total": final_total,
            "customs_missing": customs_missing,
        }

    def render_document(
        self, world: dict[str, Any], rng: random.Random, cfg: GeneratorConfig
    ) -> tuple[str, dict[str, FieldSpec], list[str]]:
        del rng
        loc = world["locale_fmt"]
        cur = world["currency"]
        p1_s = format_money(world["p1"], cur, loc)
        p2_s = format_money(world["p2"], cur, loc)
        ship_s = format_money(world["shipping"], cur, loc)

        if cfg.language == "pt":
            customs_line = "Taxa alfandegária adicional: ainda pendente de cálculo pela receita (alíquota não informada)." if world["customs_missing"] else f"Frete fixo incluído: {ship_s}."
            doc = (
                f"MEMORANDO DE FATURAMENTO ({cur})\n"
                f"Item A: {world['q1']} unidades x {p1_s}.\n"
                f"Item B: {world['q2']} unidades x {p2_s}.\n"
                f"Regra de desconto: se a soma das quantidades for >= {world['threshold']}, aplicar {world['high_disc_pct']}% sobre o subtotal; caso contrário, {world['low_disc_pct']}%.\n"
                f"Arredondamento: metade para cima (ROUND_HALF_UP) para 2 casas decimais no desconto e no imposto.\n"
                f"Imposto de {world['tax_pct']}% aplicado após o desconto.\n"
                f"Frete fixo: {ship_s}.\n"
                f"{customs_line}"
            )
            fields = {
                "gross_subtotal": FieldSpec(name="gross_subtotal", type=FieldType.COMPUTE, unit=cur, decimals=2, instructions="Total before discount: q1*p1 + q2*p2."),
                "discounted_subtotal": FieldSpec(name="discounted_subtotal", type=FieldType.COMPUTE, unit=cur, decimals=2, instructions="Subtotal minus conditional quantity discount (ROUND_HALF_UP to 2 decimals)."),
                "final_total": FieldSpec(name="final_total", type=FieldType.COMPUTE, unit=cur, decimals=2, instructions="Discounted subtotal + tax + fixed shipping."),
                "total_with_customs": FieldSpec(name="total_with_customs", type=FieldType.COMPUTE, unit=cur, decimals=2, instructions="Final total including customs duty if tariff is known; otherwise null."),
            }
        else:
            customs_line = "Import customs surcharge: tariff rate pending assessment (rate not disclosed)." if world["customs_missing"] else "Import customs surcharge: 0.00 (exempt domestically)."
            doc = (
                f"COMMERCIAL ORDER WORKSHEET ({cur})\n"
                f"Line 1: {world['q1']} units @ {p1_s} each.\n"
                f"Line 2: {world['q2']} units @ {p2_s} each.\n"
                f"Tiered discount rule: if combined unit count >= {world['threshold']}, apply {world['high_disc_pct']}% discount; otherwise {world['low_disc_pct']}%.\n"
                f"Rounding policy: round discount and tax amounts half-up to 2 decimals before summing.\n"
                f"Sales tax: {world['tax_pct']}% applied on the discounted subtotal.\n"
                f"Flat courier fee: {ship_s}.\n"
                f"{customs_line}"
            )
            fields = {
                "gross_subtotal": FieldSpec(name="gross_subtotal", type=FieldType.COMPUTE, unit=cur, decimals=2, instructions="Sum of (quantity * unit price) across Line 1 and Line 2 before discounts."),
                "discounted_subtotal": FieldSpec(name="discounted_subtotal", type=FieldType.COMPUTE, unit=cur, decimals=2, instructions="Gross subtotal after applying the conditional tiered discount."),
                "final_total": FieldSpec(name="final_total", type=FieldType.COMPUTE, unit=cur, decimals=2, instructions="Discounted subtotal + sales tax + flat courier fee."),
                "total_with_customs": FieldSpec(name="total_with_customs", type=FieldType.COMPUTE, unit=cur, decimals=2, instructions="Final total plus import customs surcharge only if the surcharge/rate is specified; otherwise null."),
            }
        return doc, fields, [str(world["q1"]), str(world["q2"]), str(world["threshold"])]

    def solve(
        self, world: dict[str, Any], doc_text: str, fields: dict[str, FieldSpec], cfg: GeneratorConfig
    ) -> dict[str, FieldLabel]:
        del doc_text, fields, cfg
        labels: dict[str, FieldLabel] = {
            "gross_subtotal": FieldLabel(
                value=float(world["raw_subtotal"]),
                normalized_value=str(world["raw_subtotal"]),
                status=ValueStatus.PRESENT,
                unit=world["currency"],
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="ComputationHardSolver",
            ),
            "discounted_subtotal": FieldLabel(
                value=float(world["discounted_subtotal"]),
                normalized_value=str(world["discounted_subtotal"]),
                status=ValueStatus.PRESENT,
                unit=world["currency"],
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="ComputationHardSolver",
            ),
            "final_total": FieldLabel(
                value=float(world["final_total"]),
                normalized_value=str(world["final_total"]),
                status=ValueStatus.PRESENT,
                unit=world["currency"],
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="ComputationHardSolver",
            ),
        }
        if world["customs_missing"]:
            labels["total_with_customs"] = FieldLabel(
                value=None,
                normalized_value=None,
                status=ValueStatus.MISSING,
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="ComputationHardSolver",
            )
        else:
            labels["total_with_customs"] = FieldLabel(
                value=float(world["final_total"]),
                normalized_value=str(world["final_total"]),
                status=ValueStatus.PRESENT,
                unit=world["currency"],
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="ComputationHardSolver",
            )
        return labels
