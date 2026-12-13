"""Forge v2 family 1: Hard numerical extraction with sign, locale, unit conversion, and amendments."""

from __future__ import annotations

import random
from decimal import Decimal
from typing import Any

from clairlet.generators.base import (
    BaseGenerator,
    GeneratorConfig,
    find_all_spans,
    format_number_locale,
)
from clairlet.schemas.canonical import (
    FieldLabel,
    FieldSpec,
    FieldType,
    ValueStatus,
    VerificationTier,
)


class NumericalHardGenerator(BaseGenerator):
    family_name = "numerical_hard"
    schema_family = "v2_numerical"

    def build_world_state(self, rng: random.Random, cfg: GeneratorConfig) -> dict[str, Any]:
        style = rng.choice(["ledger_amendment", "telemetry_scientific", "unit_logistics"])
        locale_fmt = rng.choice(["us", "eu"]) if cfg.number_format == "auto" else cfg.number_format
        sign_val = Decimal(rng.choice(["-1", "1"])) * (Decimal(rng.randint(1205, 89995)) / Decimal("100"))
        old_quote = (Decimal(rng.randint(1500, 9000)) + Decimal(rng.randint(10, 95)) / Decimal("100"))
        new_quote = (old_quote * Decimal(rng.choice(["0.82", "0.91", "1.12", "1.18"]))).quantize(Decimal("0.01"))
        # Ensure new != old
        if new_quote == old_quote:
            new_quote += Decimal("25.00")

        grams_val = rng.choice([250, 500, 750, 1250, 2400, 3500])
        kg_val = (Decimal(grams_val) / Decimal("1000")).quantize(Decimal("0.001"))

        sci_mant = Decimal(rng.randint(125, 875)) / Decimal("100")
        sci_exp = rng.choice([3, 4, 5, 6])
        sci_exact = sci_mant * (Decimal(10) ** sci_exp)

        range_low = rng.randint(15, 45)
        range_high = range_low + rng.randint(10, 40)
        currency = rng.choice(["USD", "EUR", "BRL", "GBP"])
        has_sci = rng.random() < 0.75

        return {
            "template_variant": f"{style}_{locale_fmt}",
            "style": style,
            "locale_fmt": locale_fmt,
            "currency": currency,
            "net_adjustment": sign_val,
            "old_quote": old_quote,
            "new_quote": new_quote,
            "grams_val": grams_val,
            "kg_val": kg_val,
            "sci_mant": sci_mant,
            "sci_exp": sci_exp,
            "sci_exact": sci_exact if has_sci else None,
            "range_low": range_low,
            "range_high": range_high,
            "noise_num": rng.randint(1000, 9999),
        }

    def render_document(
        self, world: dict[str, Any], rng: random.Random, cfg: GeneratorConfig
    ) -> tuple[str, dict[str, FieldSpec], list[str]]:
        loc = world["locale_fmt"]
        cur = world["currency"]
        net_s = ("-" if world["net_adjustment"] < 0 else "+") + format_number_locale(abs(world["net_adjustment"]), locale=loc, decimals=2)
        old_s = format_number_locale(world["old_quote"], locale=loc, decimals=2)
        new_s = format_number_locale(world["new_quote"], locale=loc, decimals=2)
        sci_line = (
            f"Peak particle load: {world['sci_mant']:.2f}e{world['sci_exp']} units"
            if world["sci_exact"] is not None
            else "Peak particle load: telemetry offline (not recorded)"
        )

        sci_pt = (
            f"Carga máxima de partículas: {world['sci_mant']:.2f}e{world['sci_exp']} unidades"
            if world["sci_exact"] is not None
            else "Carga máxima de partículas: sensor indisponível (não registrada)"
        )

        if cfg.language == "pt":
            doc = (
                f"BOLETIM TÉCNICO DE CONCILIAÇÃO #{world['noise_num']}\n"
                f"Convenção numérica do documento: {'europeia (vírgula decimal)' if loc == 'eu' else 'americana (ponto decimal)'}.\n"
                f"Orçamento preliminar anterior (revogado): {cur} {old_s}.\n"
                f"Aditivo B (em vigor): o valor contratado atualizado passa a ser {cur} {new_s}.\n"
                f"Variação líquida apurada na conta: {net_s} {cur}.\n"
                f"Massa aferida da amostra: {world['grams_val']} g (informar na ficha em quilogramas).\n"
                f"Faixa operacional homologada: mínimo {world['range_low']} bar até máximo {world['range_high']} bar.\n"
                f"{sci_pt}.\n"
                f"Referência auxiliar interna: lote L-{world['noise_num']}."
            )
            fields = {
                "revised_quote": FieldSpec(name="revised_quote", type=FieldType.NUMBER, unit=cur, decimals=2, instructions="Final amended quote currently in effect (ignore superseded preliminary quotes)."),
                "net_adjustment": FieldSpec(name="net_adjustment", type=FieldType.NUMBER, unit=cur, decimals=2, instructions="Signed net account variance (preserve negative sign if minus)."),
                "sample_mass_kg": FieldSpec(name="sample_mass_kg", type=FieldType.NUMBER, unit="kg", decimals=3, instructions="Measured sample mass converted to kilograms (kg)."),
                "pressure_upper_limit": FieldSpec(name="pressure_upper_limit", type=FieldType.NUMBER, integer=True, unit="bar", instructions="Maximum allowed operating pressure in bar."),
                "peak_particle_load": FieldSpec(name="peak_particle_load", type=FieldType.NUMBER, integer=True, instructions="Exact integer value from scientific notation if recorded, else null."),
            }
        else:
            doc = (
                f"RECONCILIATION AUDIT MEMO #{world['noise_num']}\n"
                f"Number format convention: {'European (comma decimal, dot thousands)' if loc == 'eu' else 'US (dot decimal, comma thousands)'}.\n"
                f"Original preliminary estimate (superseded by Addendum B): {cur} {old_s}.\n"
                f"Addendum B (superseding figure): final approved amount is {cur} {new_s}.\n"
                f"Signed net balance adjustment: {net_s} {cur}.\n"
                f"Parcel tare mass: {world['grams_val']} grams (note: report in kilograms).\n"
                f"Operating band: {world['range_low']} bar min to {world['range_high']} bar max.\n"
                f"{sci_line}.\n"
                f"Internal audit batch ID: B-{world['noise_num']} (do not confuse with financial totals)."
            )
            fields = {
                "revised_quote": FieldSpec(name="revised_quote", type=FieldType.NUMBER, unit=cur, decimals=2, instructions="Final approved quote after Addendum B (ignore superseded preliminary estimate)."),
                "net_adjustment": FieldSpec(name="net_adjustment", type=FieldType.NUMBER, unit=cur, decimals=2, instructions="Signed net balance adjustment (preserve negative sign if negative)."),
                "sample_mass_kg": FieldSpec(name="sample_mass_kg", type=FieldType.NUMBER, unit="kg", decimals=3, instructions="Parcel tare mass converted from grams to kilograms."),
                "pressure_upper_limit": FieldSpec(name="pressure_upper_limit", type=FieldType.NUMBER, integer=True, unit="bar", instructions="Upper bound of the operating pressure range in bar."),
                "peak_particle_load": FieldSpec(name="peak_particle_load", type=FieldType.NUMBER, integer=True, instructions="Peak particle count expanded from scientific notation as an integer, or null if offline."),
            }
        return doc, fields, [new_s, net_s, str(world["grams_val"]), str(world["range_high"])]

    def solve(
        self, world: dict[str, Any], doc_text: str, fields: dict[str, FieldSpec], cfg: GeneratorConfig
    ) -> dict[str, FieldLabel]:
        del fields, cfg
        labels: dict[str, FieldLabel] = {
            "revised_quote": FieldLabel(
                value=float(world["new_quote"]),
                normalized_value=str(world["new_quote"]),
                status=ValueStatus.PRESENT,
                unit=world["currency"],
                evidence_spans=find_all_spans(doc_text, format_number_locale(world["new_quote"], locale=world["locale_fmt"], decimals=2)),
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="NumericalHardSolver",
            ),
            "net_adjustment": FieldLabel(
                value=float(world["net_adjustment"]),
                normalized_value=str(world["net_adjustment"]),
                status=ValueStatus.PRESENT,
                unit=world["currency"],
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="NumericalHardSolver",
            ),
            "sample_mass_kg": FieldLabel(
                value=float(world["kg_val"]),
                normalized_value=str(world["kg_val"]),
                status=ValueStatus.PRESENT,
                unit="kg",
                evidence_spans=find_all_spans(doc_text, str(world["grams_val"])),
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="NumericalHardSolver",
            ),
            "pressure_upper_limit": FieldLabel(
                value=int(world["range_high"]),
                normalized_value=str(world["range_high"]),
                status=ValueStatus.PRESENT,
                unit="bar",
                evidence_spans=find_all_spans(doc_text, str(world["range_high"])),
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="NumericalHardSolver",
            ),
        }
        if world["sci_exact"] is not None:
            labels["peak_particle_load"] = FieldLabel(
                value=int(world["sci_exact"]),
                normalized_value=str(int(world["sci_exact"])),
                status=ValueStatus.PRESENT,
                evidence_spans=find_all_spans(doc_text, f"{world['sci_mant']:.2f}e{world['sci_exp']}"),
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="NumericalHardSolver",
            )
        else:
            labels["peak_particle_load"] = FieldLabel(
                value=None,
                normalized_value=None,
                status=ValueStatus.MISSING,
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="NumericalHardSolver",
            )
        return labels
