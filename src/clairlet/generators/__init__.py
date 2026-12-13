"""Clairlet Forge — Procedural synthetic dataset generation framework."""

from clairlet.generators.base import (
    BaseGenerator,
    GeneratorConfig,
    GeneratorRegistry,
    format_money,
    format_number_locale,
    inject_ocr_noise,
    verify_document_support,
)
from clairlet.generators.contracts import ContractPolicyGenerator
from clairlet.generators.emails import EmailRequestGenerator
from clairlet.generators.invoices import InvoiceReceiptGenerator
from clairlet.generators.tables import TechnicalTableGenerator
from clairlet.generators.travel import TravelReservationGenerator

DEFAULT_REGISTRY = GeneratorRegistry()
for _cls in (
    InvoiceReceiptGenerator,
    TravelReservationGenerator,
    EmailRequestGenerator,
    TechnicalTableGenerator,
    ContractPolicyGenerator,
):
    DEFAULT_REGISTRY.register(_cls())


def generate_batch(
    count: int = 200,
    seed: int = 42,
    languages: tuple[str, ...] = ("en", "pt"),
) -> list:
    return DEFAULT_REGISTRY.generate_batch(count=count, seed=seed, languages=languages)


__all__ = [
    "BaseGenerator",
    "ContractPolicyGenerator",
    "DEFAULT_REGISTRY",
    "EmailRequestGenerator",
    "GeneratorConfig",
    "GeneratorRegistry",
    "InvoiceReceiptGenerator",
    "TechnicalTableGenerator",
    "TravelReservationGenerator",
    "format_money",
    "format_number_locale",
    "generate_batch",
    "inject_ocr_noise",
    "verify_document_support",
]
