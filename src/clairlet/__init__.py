"""Clairlet — Small models. Structured intelligence."""

from __future__ import annotations

from typing import Any

from clairlet.constants import (
    ATTRIBUTION_TEXT,
    CLI_NAME,
    PACKAGE_NAME,
    PROJECT_NAME,
    SCHEMA_VERSION,
    TAGLINE,
)

__version__ = "0.1.0"
__all__ = [
    "ATTRIBUTION_TEXT",
    "CLI_NAME",
    "Extractor",
    "FlashConfig",
    "FlashExtractor",
    "NanoFlashCascade",
    "PACKAGE_NAME",
    "PROJECT_NAME",
    "SCHEMA_VERSION",
    "TAGLINE",
    "__version__",
]


def __getattr__(name: str) -> Any:
    if name == "Extractor":
        from clairlet.runtime.extractor import Extractor

        return Extractor
    if name in {"FlashConfig", "FlashExtractor"}:
        from clairlet.runtime import flash

        return getattr(flash, name)
    if name == "NanoFlashCascade":
        from clairlet.runtime.cascade import NanoFlashCascade

        return NanoFlashCascade
    raise AttributeError(f"module 'clairlet' has no attribute {name!r}")
