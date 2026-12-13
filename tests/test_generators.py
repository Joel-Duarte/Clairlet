"""Tests for Clairlet Forge procedural generators, property tests, and 1,000+ seed consistency."""

from hypothesis import given, settings
from hypothesis import strategies as st

from clairlet.generators import (
    DEFAULT_REGISTRY,
    GeneratorConfig,
    generate_batch,
    verify_document_support,
)
from clairlet.preparation import analyze_duplicates
from clairlet.schemas import Difficulty, VerificationTier
from clairlet.verification import verify_record


def test_five_generator_families_and_determinism() -> None:
    names = DEFAULT_REGISTRY.names()
    assert len(names) >= 5
    b1 = generate_batch(count=25, seed=42)
    b2 = generate_batch(count=25, seed=42)
    assert [r.record_id for r in b1] == [r.record_id for r in b2]
    assert [r.document_text for r in b1] == [r.document_text for r in b2]
    assert {r.language for r in b1} == {"en", "pt"}


def test_two_hundred_generated_records_have_zero_exact_duplicates() -> None:
    batch = generate_batch(count=200, seed=42)
    dedup = analyze_duplicates(batch)
    assert dedup.exact_duplicate_records == 0, dedup.duplicate_record_ids
    assert dedup.unique_documents == 200


def test_thousand_seeds_consistency_and_solver_support() -> None:
    records = generate_batch(count=1000, seed=101)
    assert len(records) == 1000
    for rec in records:
        assert not rec.quarantined, f"Quarantined seed={rec.generation_seed}: {rec.quarantine_reason}"
        assert rec.verification_tier == VerificationTier.GOLD
        ok, reason = verify_document_support(rec)
        assert ok, reason
        outcome = verify_record(rec)
        assert outcome.is_valid, f"Failed verification on {rec.record_id}: {outcome.field_errors}"


@given(
    seed=st.integers(min_value=0, max_value=100_000),
    family_idx=st.integers(min_value=0, max_value=4),
    diff=st.sampled_from([Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD]),
    lang=st.sampled_from(["en", "pt"]),
)
@settings(max_examples=40)
def test_generator_property_based(seed: int, family_idx: int, diff: Difficulty, lang: str) -> None:
    fam = DEFAULT_REGISTRY.names()[family_idx]
    gen = DEFAULT_REGISTRY.get(fam)
    rec = gen.generate_one(GeneratorConfig(seed=seed, difficulty=diff, language=lang, ocr_noise_prob=0.015))
    assert not rec.quarantined
    assert verify_record(rec).is_valid
