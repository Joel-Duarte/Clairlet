"""Clairlet Forge v2: World-state-driven compositional synthetic dataset engine."""

from __future__ import annotations

from clairlet.data_factory.forge_v2.counterfactuals import (
    COUNTERFACTUAL_SCENARIOS,
    CounterfactualGroupResult,
    generate_counterfactual_group,
    perturb_world_state,
)
from clairlet.data_factory.forge_v2.engine import (
    TRAIN_FAMILY_PAIRS,
    UNSEEN_FAMILY_PAIRS,
    ForgeV2Config,
    ForgeV2Engine,
)
from clairlet.data_factory.forge_v2.multilingual import (
    LANGUAGE_WEIGHTS,
    SUPPORTED_LANGUAGES,
    format_currency_locale,
    format_date_locale,
    format_duration_locale,
    format_number_locale,
    format_time_locale,
)
from clairlet.data_factory.forge_v2.renderers import (
    RENDERER_FAMILIES,
    RenderedDocument,
    RenderStyle,
    render_bundle,
    sample_render_style,
)
from clairlet.data_factory.forge_v2.scenarios import (
    ENUM_SETS,
    SCENARIO_FAMILIES,
    SCENARIO_REGISTRY,
    SCENARIOS_BY_TYPE,
)
from clairlet.data_factory.forge_v2.solvers import (
    GENERATOR_VERSION,
    RENDERER_VERSION,
    SOLVER_VERSION,
    SOURCE_DATASET,
    VerifiedSlotOutcome,
    is_strict_iso_duration,
    solve_and_verify_bundle,
)

__all__ = [
    "COUNTERFACTUAL_SCENARIOS",
    "ENUM_SETS",
    "GENERATOR_VERSION",
    "LANGUAGE_WEIGHTS",
    "RENDERER_FAMILIES",
    "RENDERER_VERSION",
    "SCENARIOS_BY_TYPE",
    "SCENARIO_FAMILIES",
    "SCENARIO_REGISTRY",
    "SOLVER_VERSION",
    "SOURCE_DATASET",
    "SUPPORTED_LANGUAGES",
    "TRAIN_FAMILY_PAIRS",
    "UNSEEN_FAMILY_PAIRS",
    "CounterfactualGroupResult",
    "ForgeV2Config",
    "ForgeV2Engine",
    "RenderStyle",
    "RenderedDocument",
    "VerifiedSlotOutcome",
    "format_currency_locale",
    "format_date_locale",
    "format_duration_locale",
    "format_number_locale",
    "format_time_locale",
    "generate_counterfactual_group",
    "is_strict_iso_duration",
    "perturb_world_state",
    "render_bundle",
    "sample_render_style",
    "solve_and_verify_bundle",
]
