"""Generator family 4: Parameterized tables, product specs, and technical records (zero duplicates)."""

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

PREFIXES = [
    ("ClairNode", "CN"),
    ("EdgeSensor", "ES"),
    ("AtlasSwitch", "AS"),
    ("BeaconGateway", "BG"),
    ("VortexCompute", "VC"),
    ("HeliosStorage", "HS"),
    ("PulseRouter", "PR"),
    ("KestrelBridge", "KB"),
]
TIERS = ["S1", "X4", "Pro", "Max", "Nano", "Core", "Lite", "Ultra"]


class TechnicalTableGenerator(BaseGenerator):
    family_name = "tables_and_specs"
    schema_family = "technical_spec_table"

    def build_world_state(self, rng: random.Random, cfg: GeneratorConfig) -> dict[str, Any]:
        n_rows = 3 if cfg.difficulty == Difficulty.EASY else rng.randint(4, 5)
        chosen_prefixes = rng.sample(PREFIXES, n_rows)
        rows = []
        used_models: set[str] = set()
        for idx, (prefix, code) in enumerate(chosen_prefixes):
            tier = rng.choice(TIERS)
            rev = rng.randint(10, 99)
            model = f"{prefix}-{tier}-{rev}"
            while model in used_models:
                rev += 1
                model = f"{prefix}-{tier}-{rev}"
            used_models.add(model)
            sku = f"{code}-{tier.upper()}-{rng.randint(1000, 9999)}"
            ports = rng.choice([2, 4, 8, 12, 16, 24, 32, 48])
            watts = round(rng.uniform(8.5, 165.0), 1)
            # Ensure at least one active row
            status = "active" if idx == 0 else rng.choice(["active", "active", "deprecated", "standby"])
            rows.append((model, sku, ports, watts, status))

        rng.shuffle(rows)
        active_rows = [r for r in rows if r[4] == "active"]
        target = rng.choice(active_rows)
        active_models = [r[0] for r in active_rows]
        total_active_watts = round(sum(r[3] for r in active_rows), 1)
        layout = rng.choice(["markdown", "ascii", "kv"])
        rack_id = f"RACK-{rng.randint(10, 99)}-{rng.choice(['A', 'B', 'C'])}"

        return {
            "template_variant": f"table_{layout}_{cfg.language}",
            "layout": layout,
            "rack_id": rack_id,
            "rows": rows,
            "target_model": target[0],
            "target_sku": target[1],
            "target_ports": target[2],
            "target_watts": target[3],
            "active_models": active_models,
            "total_active_watts": total_active_watts,
        }

    def render_document(
        self, world: dict[str, Any], rng: random.Random, cfg: GeneratorConfig
    ) -> tuple[str, dict[str, FieldSpec], list[str]]:
        pt = cfg.language == "pt"
        layout = world["layout"]
        lines = [
            f"{'INVENTÁRIO TÉCNICO DE HARDWARE' if pt else 'HARDWARE SPECIFICATION INVENTORY'} ({world['rack_id']})"
        ]
        if layout == "markdown":
            lines.append(
                "| Modelo | SKU | Portas | Consumo_W | Status |"
                if pt
                else "| Model | SKU | Ports | Power_W | Status |"
            )
            lines.append("|---|---|---|---|---|")
            for model, sku, ports, watts, status in world["rows"]:
                lines.append(f"| {model} | {sku} | {ports} | {watts:.1f} | {status} |")
        elif layout == "ascii":
            lines.append(
                "Modelo ; SKU ; Portas ; Consumo_W ; Status"
                if pt
                else "Model ; SKU ; Ports ; Power_W ; Status"
            )
            for model, sku, ports, watts, status in world["rows"]:
                lines.append(f"{model} ; {sku} ; {ports} ; {watts:.1f} ; {status}")
        else:
            for model, sku, ports, watts, status in world["rows"]:
                if pt:
                    lines.append(
                        f"- Modelo: {model} | SKU: {sku} | Portas: {ports} | Consumo_W: {watts:.1f} | Status: {status}"
                    )
                else:
                    lines.append(
                        f"- Model: {model} | SKU: {sku} | Ports: {ports} | Power_W: {watts:.1f} | Status: {status}"
                    )

        if cfg.include_distractors:
            spare_watts = round(world["total_active_watts"] + rng.uniform(15.0, 60.0), 1)
            lines.append(
                f"Nota: Capacidade nominal do disjuntor do rack é {spare_watts:.1f} W."
                if pt
                else f"Note: Rack breaker rated ceiling is {spare_watts:.1f} W (do not confuse with active load)."
            )

        doc = "\n".join(lines)
        fields = {
            "target_sku": FieldSpec(
                name="target_sku",
                type=FieldType.TEXT,
                instructions=(
                    f"Código SKU do modelo {world['target_model']}."
                    if pt
                    else f"SKU code for model {world['target_model']}."
                ),
            ),
            "target_spec": FieldSpec(
                name="target_spec",
                type=FieldType.OBJECT,
                instructions=(
                    f"Objeto de especificação para {world['target_model']}."
                    if pt
                    else f"Specification object for {world['target_model']}."
                ),
                properties={
                    "ports": FieldSpec(name="ports", type=FieldType.NUMBER, integer=True),
                    "power_w": FieldSpec(name="power_w", type=FieldType.NUMBER, decimals=1, unit="W"),
                },
            ),
            "active_models": FieldSpec(
                name="active_models",
                type=FieldType.LIST,
                items="text",
                instructions=(
                    "Todos os modelos com Status 'active', na ordem da tabela."
                    if pt
                    else "All models whose Status is 'active', in table order."
                ),
            ),
            "total_active_power_w": FieldSpec(
                name="total_active_power_w",
                type=FieldType.COMPUTE,
                decimals=1,
                unit="W",
                instructions=(
                    "Soma de Consumo_W apenas para modelos com Status 'active'."
                    if pt
                    else "Sum of Power_W across models with Status 'active'."
                ),
            ),
        }
        protected = [
            world["target_sku"],
            world["target_model"],
            str(world["target_ports"]),
            f"{world['target_watts']:.1f}",
            *world["active_models"],
        ]
        return doc, fields, protected

    def solve(
        self, world: dict[str, Any], doc_text: str, fields: dict[str, FieldSpec], cfg: GeneratorConfig
    ) -> dict[str, FieldLabel]:
        active_spans = []
        for m in world["active_models"]:
            active_spans.extend(find_all_spans(doc_text, m)[:1])
        return {
            "target_sku": FieldLabel(
                value=world["target_sku"],
                status=ValueStatus.PRESENT,
                evidence_spans=find_all_spans(doc_text, world["target_sku"])[:1],
                verification_tier=VerificationTier.GOLD,
                verification_method="executable_solver:tables",
                solver_name="TableSolver",
            ),
            "target_spec": FieldLabel(
                value={"ports": world["target_ports"], "power_w": world["target_watts"]},
                status=ValueStatus.PRESENT,
                verification_tier=VerificationTier.GOLD,
                verification_method="executable_solver:tables",
                solver_name="TableSolver",
            ),
            "active_models": FieldLabel(
                value=world["active_models"],
                status=ValueStatus.PRESENT if world["active_models"] else ValueStatus.EMPTY,
                evidence_spans=active_spans,
                verification_tier=VerificationTier.GOLD,
                verification_method="executable_solver:tables",
                solver_name="TableSolver",
            ),
            "total_active_power_w": FieldLabel(
                value=world["total_active_watts"],
                normalized_value=str(world["total_active_watts"]),
                unit="W",
                status=ValueStatus.PRESENT,
                verification_tier=VerificationTier.GOLD,
                verification_method="executable_solver:tables_sum",
                solver_name="TableSolver",
            ),
        }
