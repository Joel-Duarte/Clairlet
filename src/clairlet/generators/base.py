"""Core abstractions, formatting utilities, OCR noise, and document-support checks for Clairlet Forge."""

from __future__ import annotations

import hashlib
import random
from abc import ABC, abstractmethod
from decimal import Decimal
from typing import Any

from pydantic import BaseModel

from clairlet.schemas.canonical import (
    CanonicalRecord,
    Difficulty,
    FieldLabel,
    FieldSpec,
    SourceSpan,
    ValueStatus,
    VerificationTier,
)


class GeneratorConfig(BaseModel):
    seed: int = 42
    difficulty: Difficulty = Difficulty.MEDIUM
    language: str = "en"
    ocr_noise_prob: float = 0.0
    include_distractors: bool = True
    number_format: str = "auto"  # "us" | "eu" | "auto"


def format_number_locale(value: Decimal | float | int, locale: str = "us", decimals: int = 2) -> str:
    q = Decimal(10) ** -decimals if decimals > 0 else Decimal(1)
    d = Decimal(str(value)).quantize(q)
    raw = f"{d:,.{decimals}f}"
    if locale == "eu":
        # 1,234.56 -> 1.234,56
        return raw.replace(",", "_").replace(".", ",").replace("_", ".")
    return raw


def format_money(value: Decimal, currency: str, locale: str = "us") -> str:
    num = format_number_locale(value, locale=locale, decimals=2)
    symbols = {"USD": "$", "EUR": "€", "GBP": "£", "BRL": "R$"}
    sym = symbols.get(currency, f"{currency} ")
    if locale == "eu":
        return f"{num} {currency}"
    return f"{sym}{num}"


def find_all_spans(text: str, needle: str) -> list[SourceSpan]:
    if not needle:
        return []
    spans: list[SourceSpan] = []
    start = 0
    while True:
        idx = text.find(needle, start)
        if idx == -1:
            break
        spans.append(SourceSpan(start=idx, end=idx + len(needle), text=needle))
        start = idx + len(needle)
    return spans


def inject_ocr_noise(
    text: str, rng: random.Random, prob: float = 0.015, protected_substrings: list[str] | None = None
) -> str:
    """Apply subtle OCR-like noise outside protected exact-span substrings."""
    if prob <= 0.0:
        return text
    protected_ranges: list[tuple[int, int]] = []
    for sub in protected_substrings or []:
        if not sub:
            continue
        idx = 0
        while True:
            pos = text.find(sub, idx)
            if pos == -1:
                break
            protected_ranges.append((pos, pos + len(sub)))
            idx = pos + len(sub)

    def _is_protected(i: int) -> bool:
        return any(a <= i < b for a, b in protected_ranges)

    subs = {"O": "0", "l": "1", "I": "1", "S": "5"}
    out = list(text)
    for i, ch in enumerate(out):
        if _is_protected(i):
            continue
        if ch in subs and rng.random() < prob:
            out[i] = subs[ch]
    return "".join(out)


def verify_document_support(
    record: CanonicalRecord, protected_substrings: list[str] | None = None
) -> tuple[bool, str | None]:
    """Verify rendered document text genuinely supports all claimed spans, facts, and protected tokens."""
    doc = record.document_text
    for sub in protected_substrings or []:
        if sub and sub not in doc:
            return False, f"missing_protected_token:{sub!r}"
    for fname, label in record.verified_labels.items():
        for sp in label.evidence_spans:
            if sp.end > len(doc) or doc[sp.start : sp.end] != sp.text:
                return False, f"span_mismatch:{fname}:{sp.text!r}"
        if label.status == ValueStatus.PRESENT and label.evidence_spans:
            if not any(sp.text in doc for sp in label.evidence_spans):
                return False, f"missing_evidence_text:{fname}"
    return True, None


class BaseGenerator(ABC):
    family_name: str
    schema_family: str

    @abstractmethod
    def build_world_state(self, rng: random.Random, cfg: GeneratorConfig) -> dict[str, Any]:
        """Step 1: Generate structured world state from seed."""

    @abstractmethod
    def render_document(
        self, world: dict[str, Any], rng: random.Random, cfg: GeneratorConfig
    ) -> tuple[str, dict[str, FieldSpec], list[str]]:
        """Step 2-3: Render document text, field specifications/instructions, and protected spans."""

    @abstractmethod
    def solve(
        self, world: dict[str, Any], doc_text: str, fields: dict[str, FieldSpec], cfg: GeneratorConfig
    ) -> dict[str, FieldLabel]:
        """Step 4: Independently derive gold labels via deterministic executable solver."""

    def generate_one(self, cfg: GeneratorConfig) -> CanonicalRecord:
        rng = random.Random(cfg.seed)
        world = self.build_world_state(rng, cfg)
        doc_text, fields, protected = self.render_document(world, rng, cfg)
        if cfg.ocr_noise_prob > 0.0:
            doc_text = inject_ocr_noise(doc_text, rng, prob=cfg.ocr_noise_prob, protected_substrings=protected)
        gold_labels = self.solve(world, doc_text, fields, cfg)

        doc_hash = hashlib.sha256(doc_text.encode("utf-8")).hexdigest()[:16]
        rec_id = f"forge::{self.family_name}::{cfg.language}::{cfg.difficulty.value}::s{cfg.seed}"
        template_id = f"{self.family_name}::{world.get('template_variant', 'v0')}"

        record = CanonicalRecord(
            record_id=rec_id,
            document_id=f"doc_{doc_hash}",
            source_dataset="clairlet/clairlet-forge",
            source_record_id=rec_id,
            source_revision="forge-1.0.0",
            source_split="generated",
            source_license="Apache-2.0",
            commercial_allowed=True,
            redistribution_allowed=True,
            provenance={"generator": self.family_name, "template_variant": template_id},
            document_text=doc_text,
            reference_date=world.get("reference_date"),
            language=cfg.language,
            document_category=self.family_name,
            schema_family=self.schema_family,
            generator_family=self.family_name,
            difficulty=cfg.difficulty,
            fields=fields,
            original_labels=gold_labels,
            verified_labels=gold_labels,
            verification_method=f"executable_solver:{self.family_name}",
            verification_tier=VerificationTier.GOLD,
            split_group_id=template_id,
            generation_seed=cfg.seed,
            generation_config=cfg.model_dump(mode="json"),
        )
        ok, reason = verify_document_support(record, protected_substrings=protected)
        if not ok:
            record.quarantined = True
            record.quarantine_reason = reason
            record.verification_tier = VerificationTier.REJECTED
        return record


class GeneratorRegistry:
    def __init__(self) -> None:
        self._generators: dict[str, BaseGenerator] = {}

    def register(self, gen: BaseGenerator) -> None:
        self._generators[gen.family_name] = gen

    def names(self) -> list[str]:
        return sorted(self._generators.keys())

    def get(self, name: str) -> BaseGenerator:
        return self._generators[name]

    def generate_batch(
        self,
        count: int = 200,
        seed: int = 42,
        languages: tuple[str, ...] = ("en", "pt"),
    ) -> list[CanonicalRecord]:
        rng = random.Random(seed)
        families = self.names()
        diffs = [Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD]
        records: list[CanonicalRecord] = []
        for idx in range(count):
            fam = families[idx % len(families)]
            diff = diffs[(idx // len(families)) % len(diffs)]
            lang = languages[(idx // (len(families) * len(diffs))) % len(languages)]
            rec_seed = seed * 10_000 + idx
            ocr_prob = 0.015 if diff == Difficulty.HARD and rng.random() < 0.35 else 0.0
            cfg = GeneratorConfig(
                seed=rec_seed,
                difficulty=diff,
                language=lang,
                ocr_noise_prob=ocr_prob,
                include_distractors=(diff != Difficulty.EASY),
            )
            records.append(self._generators[fam].generate_one(cfg))
        return records
