"""Milestone C: Comprehensive CPU contract, candidate, schema, and Architecture A invariance tests (120+ fixtures)."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from clairlet.preparation.system1_candidates import (
    extract_date_candidates,
    extract_number_candidates,
    normalize_target_date,
    normalize_target_number,
    strict_values_match,
)
from clairlet.preparation.system1_targets import (
    ObservabilityClass,
    char_span_to_token_span,
    collate_typed,
    compile_schema,
    compile_targets,
)
from clairlet.runtime.system1 import (
    ScoredFieldOutputs,
    assemble,
    extract_deterministic_candidate_control,
    score_and_normalize,
)
from clairlet.schemas.canonical import (
    CanonicalRecord,
    FieldLabel,
    FieldSpec,
    FieldType,
    SplitName,
    ValueStatus,
    VerificationTier,
)
from clairlet.schemas.storage import read_dev_records

# ---------------------------------------------------------------------------
# 1. 110+ Deterministic Candidate & Normalization Fixtures
# ---------------------------------------------------------------------------

NUMBER_FIXTURES: list[tuple[str, str, str | None, str, str]] = [
    # (doc_text, lang, target_unit, expected_norm, expected_transform_prefix)
    ("Invoice total: USD 1,234.56 due now.", "en", None, "1234.56", "direct"),
    ("Valor total: R$ 1.234,56 à vista.", "pt", None, "1234.56", "direct"),
    ("Net adjustment: -440.99 BRL.", "en", None, "-440.99", "direct"),
    ("Unicode minus: −87.25 EUR.", "en", None, "-87.25", "direct"),
    ("Positive delta: +12.5% YoY.", "en", None, "12.5", "direct"),
    ("Scientific load: 2.5e-3 bar.", "en", None, "0.0025", "direct"),
    ("Scientific high: 1.2E+4 units.", "en", None, "12000", "direct"),
    ("Space thousands US: 12 999.50 USD.", "en", None, "12999.5", "direct"),
    ("Space thousands EU: 12 999,50 EUR.", "fr", None, "12999.5", "direct"),
    ("NBSP thousands: 45\u00a0678,90 EUR.", "fr", None, "45678.9", "direct"),
    ("Apostrophe thousands: 9'876.50 CHF.", "de", None, "9876.5", "direct"),
    ("CJK yuan suffix: 费用为18.5元。", "zh", None, "18.5", "direct"),
    ("Japanese yen: 合計 12,800円。", "ja", None, "12800", "direct"),
    ("Korean won: 결제금액 54,000원.", "ko", None, "54000", "direct"),
    ("Thai baht: ราคา 1,450 บาท", "th", None, "1450", "direct"),
    ("Parcel mass: 250 grams.", "en", "kg", "0.25", "unit_convert:"),
    ("Massa da amostra: 750 gramas.", "pt", "kg", "0.75", "unit_convert:"),
    ("Mass: 1250 g.", "en", "kg", "1.25", "unit_convert:"),
    ("Mass: 2.5 kg in grams.", "en", "g", "2500", "unit_convert:"),
    ("Weight: 500 mg.", "en", "g", "0.5", "unit_convert:"),
    ("Distance: 350 cm.", "en", "m", "3.5", "unit_convert:"),
    ("Distance: 2.4 km.", "en", "m", "2400", "unit_convert:"),
    ("SLA window: 48 hours.", "en", "days", "2", "unit_convert:"),
    ("Prazo: 120 horas corridas.", "pt", "days", "5", "unit_convert:"),
    ("Duration: 3 weeks.", "en", "days", "21", "unit_convert:"),
    ("Storage: 4 GB allocated.", "en", "MB", "4000", "unit_convert:"),
    ("EU doc hint. Convenção europeia (vírgula decimal): 1.234.", "pt", None, "1234", "direct"),
    ("US doc hint. Number format convention: US (dot decimal): 1,234.", "en", None, "1234", "direct"),
    ("Zero value: 0.00 USD.", "en", None, "0", "direct"),
    ("Small decimal: 0.0075.", "en", None, "0.0075", "direct"),
    ("Large US number: $1,234,567.89.", "en", None, "1234567.89", "direct"),
    ("Large EU number: €1.234.567,89.", "de", None, "1234567.89", "direct"),
    ("GBP currency: £99.95.", "en", None, "99.95", "direct"),
    ("INR currency: ₹4,500.00.", "hi", None, "4500", "direct"),
    ("Basis points: 75 bps.", "en", None, "75", "direct"),
    ("Signed integer: -1024.", "en", None, "-1024", "direct"),
    ("Multiple values: old 100.00, revised 250.50.", "en", None, "250.5", "direct"),
    ("Pressure band: 24 bar min to 44 bar max.", "en", None, "44", "direct"),
    ("Currency no space: USD500.25.", "en", None, "500.25", "direct"),
    ("Trailing percent: 0.5%.", "en", None, "0.5", "direct"),
]

DATE_FIXTURES: list[tuple[str, str, str | None, str, str]] = [
    # (doc_text, lang, ref_date, expected_iso, expected_transform)
    ("Filing date: 2025-04-30.", "en", None, "2025-04-30", "direct"),
    ("Date: 2026/01/20 14:08.", "ja", None, "2026-01-20", "direct"),
    ("Date dot ISO: 2026.07.15.", "en", None, "2026-07-15", "direct"),
    ("English MDY: April 15, 2028.", "en", None, "2028-04-15", "direct"),
    ("English DMY: 31 March 2025.", "en", None, "2025-03-31", "direct"),
    ("English ordinal: May 3rd, 2026.", "en", None, "2026-05-03", "direct"),
    ("English abbr: 12 Nov 2024.", "en", None, "2024-11-12", "direct"),
    ("English abbr MDY: Sept. 9, 2027.", "en", None, "2027-09-09", "direct"),
    ("Portuguese full: 28 de fevereiro de 2025.", "pt", None, "2025-02-28", "direct"),
    ("Portuguese março: 15 de março de 2025.", "pt", None, "2025-03-15", "direct"),
    ("Portuguese abbr: 08 abr 2026.", "pt", None, "2026-04-08", "direct"),
    ("Spanish full: 19 de octubre de 2025.", "es", None, "2025-10-19", "direct"),
    ("French full: 14 juillet 2026.", "fr", None, "2026-07-14", "direct"),
    ("French août: 22 août 2025.", "fr", None, "2025-08-22", "direct"),
    ("Italian full: 9 aprile 2026.", "it", None, "2026-04-09", "direct"),
    ("Italian dot: Data invio: 29.03.2026.", "it", None, "2026-03-29", "direct"),
    ("German März: 15. März 2025.", "de", None, "2025-03-15", "direct"),
    ("German dot: 04.11.2026.", "de", None, "2026-11-04", "direct"),
    ("Polish genitive: 12 maja 2026.", "pl", None, "2026-05-12", "direct"),
    ("Indonesian: 17 Agustus 2025.", "id", None, "2025-08-17", "direct"),
    ("Chinese YMD: 日期：2027年7月1日。", "zh", None, "2027-07-01", "direct"),
    ("Chinese MD year-inferred: 2027年通知，6月28日截止。", "zh", None, "2027-06-28", "year_inferred"),
    ("Korean YMD: 접수일시: 2026년 4월 26일.", "ko", None, "2026-04-26", "direct"),
    ("Korean MD year-inferred: 2026년 안내, 4월 17일 발생.", "ko", None, "2026-04-17", "year_inferred"),
    ("Thai Buddhist slash: วันที่ 05/03/2569.", "th", None, "2026-03-05", "buddhist_era"),
    ("Thai Buddhist ISO: 2569-03-07.", "th", None, "2026-03-07", "buddhist_era"),
    ("Unambiguous DMY slash: 22/03/2024.", "it", None, "2024-03-22", "direct"),
    ("Unambiguous MDY slash: 03/22/2024.", "en", None, "2024-03-22", "direct"),
    ("Symmetric slash: 06/06/2026.", "en", None, "2026-06-06", "direct"),
    ("Leap year ISO: 2024-02-29.", "en", None, "2024-02-29", "direct"),
    ("Relative EN after: 14 calendar days after the filing date.", "en", "2025-06-28", "2025-07-12", "relative_date"),
    ("Relative EN before: 5 days before reference.", "en", "2025-06-10", "2025-06-05", "relative_date"),
    ("Relative EN weeks: 2 weeks after notice.", "en", "2025-03-01", "2025-03-15", "relative_date"),
    ("Relative PT após: 45 dias corridos após a data de referência.", "pt", "2025-03-10", "2025-04-24", "relative_date"),
    ("Relative PT antes: 7 dias antes da emissão.", "pt", "2025-03-10", "2025-03-03", "relative_date"),
    ("Relative PT semanas: 3 semanas após o aviso.", "pt", "2025-01-01", "2025-01-22", "relative_date"),
    ("Relative EN yesterday: shipped yesterday.", "en", "2025-05-10", "2025-05-09", "relative_date"),
    ("Relative EN tomorrow: due tomorrow.", "en", "2025-05-10", "2025-05-11", "relative_date"),
    ("Relative PT amanhã: entrega amanhã.", "pt", "2025-05-10", "2025-05-11", "relative_date"),
    ("Relative PT ontem: registrado ontem.", "pt", "2025-05-10", "2025-05-09", "relative_date"),
]

STRICT_MATCHER_FIXTURES: list[tuple[FieldType, Any, ValueStatus, Any, ValueStatus, bool, bool]] = [
    # (ftype, exp_val, exp_st, pred_val, pred_st, abstained, expected_match)
    (FieldType.TEXT, "Acme Corp", ValueStatus.PRESENT, "acme corp", ValueStatus.PRESENT, False, True),
    (FieldType.TEXT, "Acme Corp", ValueStatus.PRESENT, "Acme  Corp", ValueStatus.PRESENT, False, True),
    (FieldType.TEXT, "Acme Corp", ValueStatus.PRESENT, "Beta LLC", ValueStatus.PRESENT, False, False),
    (FieldType.TEXT, "Acme Corp", ValueStatus.PRESENT, "Acme Corp", ValueStatus.PRESENT, True, False),
    (FieldType.TEXT, None, ValueStatus.EXPLICIT_NULL, None, ValueStatus.EXPLICIT_NULL, False, True),
    (FieldType.TEXT, None, ValueStatus.MISSING, None, ValueStatus.EXPLICIT_NULL, False, True),
    (FieldType.TEXT, None, ValueStatus.MISSING, "N/A", ValueStatus.PRESENT, False, False),
    (FieldType.TEXT, None, ValueStatus.AMBIGUOUS, None, ValueStatus.EXPLICIT_NULL, False, False),
    (FieldType.TEXT, None, ValueStatus.AMBIGUOUS, None, ValueStatus.AMBIGUOUS, False, True),
    (FieldType.DATE, None, ValueStatus.AMBIGUOUS, None, ValueStatus.MISSING, False, False),
    (FieldType.DATE, None, ValueStatus.AMBIGUOUS, None, ValueStatus.AMBIGUOUS, False, True),
    (FieldType.DATE, "2025-04-30", ValueStatus.PRESENT, "2025-04-30", ValueStatus.PRESENT, False, True),
    (FieldType.DATE, "2025-04-30", ValueStatus.PRESENT, "2025-04-29", ValueStatus.PRESENT, False, False),
    (FieldType.NUMBER, 100.0, ValueStatus.PRESENT, 100, ValueStatus.PRESENT, False, True),
    (FieldType.NUMBER, 100.00, ValueStatus.PRESENT, 100.01, ValueStatus.PRESENT, False, False),
    (FieldType.NUMBER, -440.99, ValueStatus.PRESENT, "-440.99", ValueStatus.PRESENT, False, True),
    (FieldType.NUMBER, 0.25, ValueStatus.PRESENT, Decimal("0.250"), ValueStatus.PRESENT, False, True),
    (FieldType.NUMBER, 5, ValueStatus.PRESENT, None, ValueStatus.UNSUPPORTED, False, False),
    (FieldType.NUMBER, None, ValueStatus.EXPLICIT_NULL, None, ValueStatus.FAILED_EXTRACTION, False, False),
    (FieldType.BOOLEAN, False, ValueStatus.PRESENT, False, ValueStatus.PRESENT, False, True),
    (FieldType.BOOLEAN, False, ValueStatus.PRESENT, None, ValueStatus.EXPLICIT_NULL, False, False),
    (FieldType.BOOLEAN, False, ValueStatus.PRESENT, None, ValueStatus.MISSING, False, False),
    (FieldType.BOOLEAN, True, ValueStatus.PRESENT, False, ValueStatus.PRESENT, False, False),
    (FieldType.BOOLEAN, None, ValueStatus.EXPLICIT_NULL, False, ValueStatus.PRESENT, False, False),
    (FieldType.ENUM, "approved", ValueStatus.PRESENT, "APPROVED", ValueStatus.PRESENT, False, True),
    (FieldType.ENUM, "approved", ValueStatus.PRESENT, "rejected", ValueStatus.PRESENT, False, False),
    (FieldType.ENUM, None, ValueStatus.EXPLICIT_NULL, None, ValueStatus.EXPLICIT_NULL, False, True),
    (FieldType.ENUM, None, ValueStatus.MISSING, "pending", ValueStatus.PRESENT, False, False),
    (FieldType.TEXT, "São Paulo", ValueStatus.PRESENT, "são paulo", ValueStatus.PRESENT, False, True),
    (FieldType.TEXT, "東京", ValueStatus.PRESENT, "東京", ValueStatus.PRESENT, False, True),
]


def _make_record(
    doc_text: str,
    fields: dict[str, FieldSpec],
    labels: dict[str, FieldLabel],
    *,
    reference_date: str | None = None,
    language: str = "en",
) -> CanonicalRecord:
    return CanonicalRecord(
        record_id="test::rec",
        document_id="test::doc",
        source_dataset="unit_test",
        source_record_id="rec",
        source_revision="v1",
        source_license="mit",
        document_text=doc_text,
        reference_date=reference_date,
        language=language,
        fields=fields,
        verified_labels=labels,
        verification_tier=VerificationTier.GOLD,
        split=SplitName.TRAIN,
    )


@pytest.mark.parametrize("doc,lang,unit,exp_norm,exp_tf", NUMBER_FIXTURES)
def test_number_candidate_fixtures(doc: str, lang: str, unit: str | None, exp_norm: str, exp_tf: str) -> None:
    cands = extract_number_candidates(doc, language=lang, target_unit=unit)
    matched = [c for c in cands if c.normalized_value == exp_norm and c.transform.startswith(exp_tf)]
    assert matched, f"Expected {exp_norm} ({exp_tf}) in {cands} for {doc!r}"
    for c in matched:
        assert doc[c.char_start : c.char_end] == c.surface


@pytest.mark.parametrize("doc,lang,ref_date,exp_iso,exp_tf", DATE_FIXTURES)
def test_date_candidate_fixtures(doc: str, lang: str, ref_date: str | None, exp_iso: str, exp_tf: str) -> None:
    cands = extract_date_candidates(doc, language=lang, reference_date=ref_date)
    matched = [c for c in cands if c.normalized_value == exp_iso and c.transform == exp_tf]
    assert matched, f"Expected {exp_iso} ({exp_tf}) in {cands} for {doc!r}"
    for c in matched:
        assert doc[c.char_start : c.char_end] == c.surface


@pytest.mark.parametrize("ftype,ev,es,pv,ps,abstained,expected", STRICT_MATCHER_FIXTURES)
def test_strict_matcher_fixtures(
    ftype: FieldType,
    ev: Any,
    es: ValueStatus,
    pv: Any,
    ps: ValueStatus,
    abstained: bool,
    expected: bool,
) -> None:
    spec = FieldSpec(name="f", type=ftype, enum=["approved", "rejected", "pending"] if ftype == FieldType.ENUM else None)
    lbl = FieldLabel(value=ev, status=es)
    assert strict_values_match(spec, lbl, pv, ps, abstained=abstained) is expected


# ---------------------------------------------------------------------------
# 2. Ambiguous Dates, Locale Ambiguity, Repeated Evidence, Unreachable Positives
# ---------------------------------------------------------------------------


def test_ambiguous_slash_date_flagged_not_silently_guessed() -> None:
    cands = extract_date_candidates("Contract date: 05/03/2026.", language="en")
    assert len(cands) == 2
    assert all(c.is_ambiguous for c in cands)
    assert {c.normalized_value for c in cands} == {"2026-05-03", "2026-03-05"}
    iso, err = normalize_target_date("05/03/2026")
    assert iso is None and err is not None and "ambiguous" in err


def test_ambiguous_locale_number_emits_alt() -> None:
    cands = extract_number_candidates("Amount: 1,234.", language="en")
    assert any(c.is_ambiguous for c in cands)
    assert {c.normalized_value for c in cands} == {"1234", "1.234"}


def test_repeated_evidence_and_no_gold_injection_on_unreachable() -> None:
    doc = "Vendor: Acme Corp. Reminder: Acme Corp approved 100 USD (earlier 100 USD)."
    fields = {
        "vendor": FieldSpec(name="vendor", type=FieldType.TEXT, instructions="Vendor name"),
        "derived_sum": FieldSpec(name="derived_sum", type=FieldType.NUMBER, instructions="Sum of 100 and 50"),
    }
    labels = {
        "vendor": FieldLabel(value="Acme Corp", status=ValueStatus.PRESENT),
        "derived_sum": FieldLabel(value=150, status=ValueStatus.PRESENT),
    }
    rec = _make_record(doc, fields, labels)
    ex = compile_targets(rec, tokenizer=None)
    by_name = {ft.field_name: ft for ft in ex.field_targets}
    assert len(by_name["vendor"].gold_span_pairs) == 2
    assert by_name["vendor"].reach_status == "reachable_direct"
    assert by_name["derived_sum"].gold_candidate_indices == []
    assert by_name["derived_sum"].injected_train_positive is False
    assert by_name["derived_sum"].reach_status == "non_extractive_derived"


def test_unicode_offsets_and_token_alignment() -> None:
    doc = "Fatura nº 123: Café São Paulo ☕ — R$ 1.234,56."
    rec = _make_record(
        doc,
        {"city": FieldSpec(name="city", type=FieldType.TEXT, instructions="City")},
        {"city": FieldLabel(value="São Paulo", status=ValueStatus.PRESENT)},
        language="pt",
    )
    ex = compile_targets(rec, tokenizer=None)
    ft = ex.field_targets[0]
    assert ft.gold_span_pairs
    ts, te = ft.gold_span_pairs[0]
    c0, c1 = ex.doc_offsets[ts][0], ex.doc_offsets[te][1]
    assert doc[c0:c1] == "São Paulo"
    assert char_span_to_token_span(5, 2, ex.doc_offsets, ex.doc_mask) is None


def test_schema_compilation_dependencies_and_unsupported_fields() -> None:
    fields = {
        "a": FieldSpec(name="a", type=FieldType.NUMBER, constraints={"depends_on": ["b"]}),
        "b": FieldSpec(name="b", type=FieldType.NUMBER, constraints={"depends_on": ["a"]}),
        "c": FieldSpec(name="c", type=FieldType.NUMBER, constraints={"depends_on": ["missing_op"]}),
        "items": FieldSpec(name="items", type=FieldType.LIST, instructions="Line items"),
        "forecast_q4": FieldSpec(name="forecast_q4", type=FieldType.FORECAST, instructions="Q4 forecast"),
    }
    compiled = compile_schema(fields)
    assert "a" in compiled.dependency_errors and "cyclic" in compiled.dependency_errors["a"]
    assert "b" in compiled.dependency_errors and "cyclic" in compiled.dependency_errors["b"]
    assert "c" in compiled.dependency_errors and "unresolved" in compiled.dependency_errors["c"]
    assert compiled.by_name["items"].supported is False
    assert compiled.by_name["forecast_q4"].supported is False

    res = assemble(compiled, {})
    assert res.assembly_valid is False
    assert res.trace.generated_tokens == 0
    assert res.trace.unsupported_fields == 2


def test_empty_document_and_deterministic_control() -> None:
    fields = {
        "vendor": FieldSpec(name="vendor", type=FieldType.TEXT, instructions="Vendor"),
        "amount": FieldSpec(name="amount", type=FieldType.NUMBER, instructions="Amount"),
        "paid": FieldSpec(name="paid", type=FieldType.BOOLEAN, instructions="Paid?"),
        "status": FieldSpec(name="status", type=FieldType.ENUM, enum=["open", "closed"]),
        "items": FieldSpec(name="items", type=FieldType.LIST, instructions="Items"),
    }
    res = extract_deterministic_candidate_control("", fields)
    assert res.trace.generated_tokens == 0
    assert res.fields["items"].status == ValueStatus.UNSUPPORTED
    assert res.fields["amount"].status == ValueStatus.EXPLICIT_NULL


def test_false_versus_absent_decoding() -> None:
    spec = FieldSpec(name="is_paid", type=FieldType.BOOLEAN, instructions="Whether paid")
    compiled = compile_schema({"is_paid": spec})
    cf = compiled.by_name["is_paid"]
    fr_false = score_and_normalize(
        ScoredFieldOutputs(obs_probs=(0.9, 0.05, 0.05), obs_pred=int(ObservabilityClass.OBSERVED), bool_prob_true=0.1),
        cf,
        "Status: unpaid",
        [(0, 6)],
    )
    fr_absent = score_and_normalize(
        ScoredFieldOutputs(obs_probs=(0.1, 0.85, 0.05), obs_pred=int(ObservabilityClass.ABSENT), bool_prob_true=0.1),
        cf,
        "No payment mention",
        [(0, 2)],
    )
    assert fr_false.status == ValueStatus.PRESENT and fr_false.value is False
    assert fr_absent.status == ValueStatus.EXPLICIT_NULL and fr_absent.value is None


def test_schema_order_independence_of_compiled_ids() -> None:
    f1 = {
        "vendor": FieldSpec(name="vendor", type=FieldType.TEXT, instructions="Vendor"),
        "total": FieldSpec(name="total", type=FieldType.NUMBER, instructions="Total", unit="USD"),
    }
    f2 = {
        "total": FieldSpec(name="total", type=FieldType.NUMBER, instructions="Total", unit="USD"),
        "vendor": FieldSpec(name="vendor", type=FieldType.TEXT, instructions="Vendor"),
    }
    c1 = compile_schema(f1)
    c2 = compile_schema(f2)
    assert c1.schema_id == c2.schema_id
    assert c1.by_name["vendor"].field_id == c2.by_name["vendor"].field_id
    assert c1.by_name["vendor"].query_text == c2.by_name["vendor"].query_text


def test_final_test_split_isolation() -> None:
    dev_path = Path("data/v5/dev_canonical.parquet")
    if dev_path.exists():
        rows = read_dev_records(dev_path)
        assert all(r.split != SplitName.TEST for r in rows)
        with pytest.raises((PermissionError, ValueError)):
            read_dev_records(dev_path, splits=("test",))


def test_sentencepiece_double_period_trimming() -> None:
    spec = FieldSpec(name="insurer", type=FieldType.TEXT, instructions="Primary insurer")
    cf = compile_schema({"insurer": spec}).by_name["insurer"]
    doc = "Primary insurer: Vortex Freight Ltd.. Active."
    offsets = [(0, 0), (0, 16), (17, 35), (35, 37)]
    fr = score_and_normalize(
        ScoredFieldOutputs(obs_probs=(0.95, 0.03, 0.02), obs_pred=0, span_best_pair=(2, 3), span_best_prob=0.9),
        cf,
        doc,
        offsets,
    )
    assert fr.value == "Vortex Freight Ltd."
    assert fr.evidence_spans[0].text == "Vortex Freight Ltd."
    assert doc[fr.evidence_spans[0].start : fr.evidence_spans[0].end] == "Vortex Freight Ltd."


def test_normalize_target_number_rejects_bool() -> None:
    val, err = normalize_target_number(True)
    assert val is None and err == "boolean_not_number"


# ---------------------------------------------------------------------------
# 3. PyTorch Architecture A Model Contract & Invariance Tests
# ---------------------------------------------------------------------------


def _build_tiny_model():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    import torch.nn as nn

    from clairlet.models.system1 import System1Config, System1ExtractorModel

    class TinyEncoder(nn.Module):
        def __init__(self, vocab_size: int = 32000, hidden: int = 64) -> None:
            super().__init__()
            self.config = SimpleNamespace(model_type="modernbert", hidden_size=hidden)
            self.emb = nn.Embedding(vocab_size, hidden, padding_idx=0)
            self.norm = nn.LayerNorm(hidden)
            self.proj = nn.Linear(hidden, hidden)

        def get_input_embeddings(self) -> nn.Embedding:
            return self.emb

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            output_hidden_states: bool = False,
        ) -> Any:
            # Strict elementwise + masked mean context so padding never leaks into valid tokens
            h = self.emb(input_ids)
            m = attention_mask.unsqueeze(-1).to(h.dtype)
            mean_ctx = (h * m).sum(dim=1, keepdim=True) / m.sum(dim=1, keepdim=True).clamp(min=1.0)
            out1 = self.norm(self.proj(h + 0.05 * mean_ctx)) * m
            out2 = self.norm(self.proj(out1 + 0.08 * mean_ctx)) * m
            out3 = self.norm(self.proj(out2 + 0.10 * mean_ctx)) * m
            out4 = self.norm(self.proj(h + 0.1 * mean_ctx)) * m
            if output_hidden_states:
                return SimpleNamespace(last_hidden_state=out4, hidden_states=(h * m, out1, out2, out3, out4))
            return SimpleNamespace(last_hidden_state=out4)

    torch.manual_seed(42)
    cfg = System1Config(
        backbone_model_id="tiny-test",
        backbone_revision="v0",
        backbone_hidden_size=64,
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_schema_layers=2,
        n_cross_layers=2,
        max_query_len=32,
        max_span_width=16,
        dropout=0.0,
        span_edge_dim=16,
    )
    return System1ExtractorModel(backbone=TinyEncoder(), config=cfg).eval()


def _build_tiny_v2_model() -> Any:
    import torch

    from clairlet.models.system1 import System1Config, System1ExtractorModel

    base = _build_tiny_model()
    torch.manual_seed(43)
    cfg = System1Config(
        backbone_model_id="tiny-test-v2",
        backbone_revision="v2",
        backbone_hidden_size=64,
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_schema_layers=2,
        n_cross_layers=4,
        max_query_len=32,
        max_span_width=16,
        dropout=0.0,
        span_edge_dim=16,
        use_backbone_query_encoder=True,
        use_multilayer_memory=True,
        use_table_pos_features=True,
        use_schema_conditioned_span=True,
        use_enum_lexical_features=True,
        use_rich_obs_features=True,
    )
    return System1ExtractorModel(backbone=base.backbone, config=cfg).eval()


def test_torch_field_order_and_neighbor_independence() -> None:
    torch = pytest.importorskip("torch")
    model = _build_tiny_model()
    doc = "Invoice #42 from Acme Corp for USD 1,250.50 dated 2025-04-30. Status: approved. Paid: yes."
    f_a = FieldSpec(name="vendor", type=FieldType.TEXT, instructions="Vendor name")
    f_b = FieldSpec(name="amount", type=FieldType.NUMBER, instructions="Invoice amount")
    f_c = FieldSpec(name="due_date", type=FieldType.DATE, instructions="Invoice date")
    f_d = FieldSpec(name="status", type=FieldType.ENUM, enum=["approved", "rejected", "pending"])
    f_e = FieldSpec(name="is_paid", type=FieldType.BOOLEAN, instructions="Whether paid")

    rec_base = _make_record(doc, {"vendor": f_a, "amount": f_b, "status": f_d}, {})
    rec_reord = _make_record(doc, {"status": f_d, "vendor": f_a, "amount": f_b}, {})
    rec_added = _make_record(doc, {"due_date": f_c, "vendor": f_a, "is_paid": f_e, "amount": f_b, "status": f_d}, {})
    rec_single = _make_record(doc, {"vendor": f_a}, {})

    with torch.inference_mode():
        _, s_base = model(collate_typed([compile_targets(rec_base, None)]))
        _, s_reord = model(collate_typed([compile_targets(rec_reord, None)]))
        _, s_added = model(collate_typed([compile_targets(rec_added, None)]))
        _, s_single = model(collate_typed([compile_targets(rec_single, None)]))

    # Vendor is idx 0 in base, idx 1 in reord, idx 1 in added, idx 0 in single
    torch.testing.assert_close(s_base.obs_logits[0, 0], s_reord.obs_logits[0, 1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_base.obs_logits[0, 0], s_added.obs_logits[0, 1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_base.obs_logits[0, 0], s_single.obs_logits[0, 0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_base.span_band_logits[0, 0], s_reord.span_band_logits[0, 1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_base.span_band_logits[0, 0], s_added.span_band_logits[0, 1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_base.span_band_logits[0, 0], s_single.span_band_logits[0, 0], atol=1e-5, rtol=1e-5)
    # Amount is idx 1 in base, idx 2 in reord, idx 3 in added
    torch.testing.assert_close(s_base.number_cand_logits[0, 1], s_reord.number_cand_logits[0, 2], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_base.number_cand_logits[0, 1], s_added.number_cand_logits[0, 3], atol=1e-5, rtol=1e-5)


def test_torch_enum_option_permutation_equivariance() -> None:
    torch = pytest.importorskip("torch")
    model = _build_tiny_model()
    doc = "Application decision: approved by board."
    opts1 = ["approved", "rejected", "pending"]
    opts2 = ["pending", "approved", "rejected"]
    rec1 = _make_record(doc, {"decision": FieldSpec(name="decision", type=FieldType.ENUM, enum=opts1)}, {})
    rec2 = _make_record(doc, {"decision": FieldSpec(name="decision", type=FieldType.ENUM, enum=opts2)}, {})

    with torch.inference_mode():
        _, s1 = model(collate_typed([compile_targets(rec1, None)]))
        _, s2 = model(collate_typed([compile_targets(rec2, None)]))

    # approved: idx 0 in opts1 == idx 1 in opts2; rejected: 1 == 2; pending: 2 == 0
    torch.testing.assert_close(s1.enum_logits[0, 0, 0], s2.enum_logits[0, 0, 1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s1.enum_logits[0, 0, 1], s2.enum_logits[0, 0, 2], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s1.enum_logits[0, 0, 2], s2.enum_logits[0, 0, 0], atol=1e-5, rtol=1e-5)


def test_torch_padding_mask_invariance_and_loss_gradients() -> None:
    torch = pytest.importorskip("torch")
    from clairlet.models.system1 import typed_loss

    model = _build_tiny_model()
    short_doc = "Draft 100 USD on 2025-04-01. Total: 500 USD on 2025-04-30. Approved."
    long_doc = " ".join(["filler"] * 40) + " Total: 900 USD on 2025-05-01. Rejected."
    fields = {
        "amount": FieldSpec(name="amount", type=FieldType.NUMBER, instructions="Amount"),
        "date": FieldSpec(name="date", type=FieldType.DATE, instructions="Date"),
        "status": FieldSpec(name="status", type=FieldType.ENUM, enum=["Approved", "Rejected"]),
        "paid": FieldSpec(name="paid", type=FieldType.BOOLEAN, instructions="Paid"),
        "note": FieldSpec(name="note", type=FieldType.TEXT, instructions="Note"),
    }
    labels = {
        "amount": FieldLabel(value=500, status=ValueStatus.PRESENT),
        "date": FieldLabel(value="2025-04-30", status=ValueStatus.PRESENT),
        "status": FieldLabel(value="Approved", status=ValueStatus.PRESENT),
        "paid": FieldLabel(value=True, status=ValueStatus.PRESENT),
        "note": FieldLabel(value="Approved.", status=ValueStatus.PRESENT),
    }
    ex_short = compile_targets(_make_record(short_doc, fields, labels), None)
    ex_long = compile_targets(_make_record(long_doc, fields, {}), None)

    with torch.inference_mode():
        _, s_single = model(collate_typed([ex_short]))
        _, s_padded = model(collate_typed([ex_short, ex_long]))

    torch.testing.assert_close(s_single.obs_logits[0], s_padded.obs_logits[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_single.bool_logits[0], s_padded.bool_logits[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_single.enum_logits[0], s_padded.enum_logits[0], atol=1e-5, rtol=1e-5)

    # Verify non-zero finite gradients into all native heads
    model.train()
    batch = collate_typed([ex_short])
    _, scores = model(batch)
    bd = typed_loss(scores, batch)
    assert bd.active_counts == {"obs": 5, "text": 1, "number": 1, "date": 1, "bool": 1, "enum": 1}
    bd.total.backward()
    for head_name, mod in [
        ("obs_head", model.obs_head),
        ("span_q_start", model.span_q_start),
        ("num_cand_scorer", model.num_cand_scorer),
        ("date_cand_scorer", model.date_cand_scorer),
        ("bool_head", model.bool_head),
        ("enum_scorer", model.enum_scorer),
        ("schema_encoder", model.schema_encoder),
    ]:
        gnorm = sum(p.grad.abs().sum().item() for p in mod.parameters() if p.grad is not None)
        assert gnorm > 0.0 and torch.isfinite(torch.tensor(gnorm)), f"Zero/non-finite grad in {head_name}"


def test_torch_shared_backbone_query_encoder_order_independence() -> None:
    torch = pytest.importorskip("torch")
    model = _build_tiny_model()
    model.config.use_backbone_query_encoder = True
    doc = "Invoice #42 from Acme Corp for USD 1,250.50 dated 2025-04-30. Status: approved."
    f_a = FieldSpec(name="vendor", type=FieldType.TEXT, instructions="Vendor name")
    f_b = FieldSpec(name="amount", type=FieldType.NUMBER, instructions="Invoice amount")
    f_c = FieldSpec(name="status", type=FieldType.ENUM, enum=["approved", "rejected"])

    rec1 = _make_record(doc, {"vendor": f_a, "amount": f_b, "status": f_c}, {})
    rec2 = _make_record(doc, {"status": f_c, "vendor": f_a}, {})
    with torch.inference_mode():
        _, s1 = model(collate_typed([compile_targets(rec1, None)]))
        _, s2 = model(collate_typed([compile_targets(rec2, None)]))
    torch.testing.assert_close(s1.obs_logits[0, 0], s2.obs_logits[0, 1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s1.span_band_logits[0, 0], s2.span_band_logits[0, 1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s1.enum_logits[0, 2], s2.enum_logits[0, 0], atol=1e-5, rtol=1e-5)


def test_torch_end_to_end_extract_zero_generated_tokens() -> None:
    pytest.importorskip("torch")
    from clairlet.runtime.system1 import extract

    model = _build_tiny_model()
    doc = "Vendor: Acme Corp. Amount: USD 1,250.50. Date: 2025-04-30."
    fields = {
        "vendor": FieldSpec(name="vendor", type=FieldType.TEXT, instructions="Vendor"),
        "amount": FieldSpec(name="amount", type=FieldType.NUMBER, instructions="Amount"),
        "due": FieldSpec(name="due", type=FieldType.DATE, instructions="Date"),
        "items": FieldSpec(name="items", type=FieldType.LIST, instructions="Unsupported list"),
    }
    res = extract(model, None, doc, fields, device="cpu", use_amp_bf16=False)
    assert res.trace.generated_tokens == 0
    assert res.trace.document_encoder_passes == 1
    assert res.trace.document_windows == 1
    assert res.trace.supported_fields == 3
    assert res.trace.unsupported_fields == 1
    assert res.fields["items"].status == ValueStatus.UNSUPPORTED


def test_enum_lexical_features_and_table_pos_features() -> None:
    doc = "| Field | Value |\n| Status | Not approved; currently pending |"
    fields = {
        "status": FieldSpec(name="status", type=FieldType.ENUM, enum=["approved", "pending", "rejected"]),
    }
    ex = compile_targets(_make_record(doc, fields, {}), None)
    assert len(ex.doc_table_pos) == len(ex.doc_ids)
    assert all(len(row) == 4 for row in ex.doc_table_pos)
    # Enum lexical features: [exact, norm, overlap, count_log, last_rel_pos, near_negation]
    lex = ex.field_targets[0].option_lex_feats
    assert len(lex) == 3
    # "approved" matches but is negated ("Not approved")
    assert lex[0][0] == 1.0 and lex[0][5] == 1.0
    # "pending" matches and is NOT negated
    assert lex[1][0] == 1.0 and lex[1][5] == 0.0
    # "rejected" does not appear
    assert lex[2][0] == 0.0 and lex[2][1] == 0.0


def test_torch_arch_a_v2_invariances_and_gradients() -> None:
    torch = pytest.importorskip("torch")
    from clairlet.models.system1 import typed_loss
    from clairlet.runtime.system1 import extract

    model = _build_tiny_v2_model()
    doc = (
        "| Key | Value |\n"
        "| Vendor | Acme Corp |\n"
        "| Amount | USD 1,250.50 |\n"
        "| Date | 2025-04-30 |\n"
        "| Status | Not rejected; approved |\n"
        "| Paid | yes |\n"
    )
    f_a = FieldSpec(name="vendor", type=FieldType.TEXT, instructions="Vendor name")
    f_b = FieldSpec(name="amount", type=FieldType.NUMBER, instructions="Invoice amount")
    f_c = FieldSpec(name="due_date", type=FieldType.DATE, instructions="Invoice date")
    f_d = FieldSpec(name="status", type=FieldType.ENUM, enum=["approved", "rejected", "pending"])
    f_d_perm = FieldSpec(name="status", type=FieldType.ENUM, enum=["pending", "approved", "rejected"])
    f_e = FieldSpec(name="is_paid", type=FieldType.BOOLEAN, instructions="Whether paid")

    rec_base = _make_record(doc, {"vendor": f_a, "amount": f_b, "status": f_d}, {})
    rec_reord = _make_record(doc, {"status": f_d_perm, "vendor": f_a, "amount": f_b}, {})
    rec_added = _make_record(doc, {"due_date": f_c, "vendor": f_a, "is_paid": f_e, "amount": f_b, "status": f_d}, {})
    long_doc = doc + " " + " ".join(["padding"] * 30)
    ex_base = compile_targets(rec_base, None)
    ex_long = compile_targets(_make_record(long_doc, {"vendor": f_a, "amount": f_b, "status": f_d}, {}), None)

    with torch.inference_mode():
        _, s_base = model(collate_typed([ex_base]))
        _, s_reord = model(collate_typed([compile_targets(rec_reord, None)]))
        _, s_added = model(collate_typed([compile_targets(rec_added, None)]))
        _, s_padded = model(collate_typed([ex_base, ex_long]))

    # Field-order + neighbor independence across ALL v2 heads (FiLM+Conv1d span, rich obs, lex enum)
    torch.testing.assert_close(s_base.obs_logits[0, 0], s_reord.obs_logits[0, 1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_base.obs_logits[0, 0], s_added.obs_logits[0, 1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_base.span_band_logits[0, 0], s_reord.span_band_logits[0, 1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_base.span_band_logits[0, 0], s_added.span_band_logits[0, 1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_base.number_cand_logits[0, 1], s_reord.number_cand_logits[0, 2], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_base.number_cand_logits[0, 1], s_added.number_cand_logits[0, 3], atol=1e-5, rtol=1e-5)

    # Enum option permutation equivariance (including per-option lexical features)
    torch.testing.assert_close(s_base.enum_logits[0, 2, 0], s_reord.enum_logits[0, 0, 1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_base.enum_logits[0, 2, 1], s_reord.enum_logits[0, 0, 2], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_base.enum_logits[0, 2, 2], s_reord.enum_logits[0, 0, 0], atol=1e-5, rtol=1e-5)

    # Batch-padding invariance (verifying FiLM + depthwise Conv1d + rich obs masking)
    t_len = len(ex_base.doc_ids)
    torch.testing.assert_close(s_base.obs_logits[0], s_padded.obs_logits[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_base.enum_logits[0], s_padded.enum_logits[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        s_base.span_band_logits[0, 0, :t_len], s_padded.span_band_logits[0, 0, :t_len], atol=1e-5, rtol=1e-5
    )

    # End-to-end runtime extract still enforces zero generated tokens & 1 doc pass
    res = extract(model, None, doc, {"vendor": f_a, "amount": f_b, "status": f_d}, device="cpu", use_amp_bf16=False)
    assert res.trace.generated_tokens == 0
    assert res.trace.document_encoder_passes == 1
    assert res.assembly_valid

    # Gradients into EVERY new v2 parameter + obs_class_weights
    model.train()
    labels = {
        "vendor": FieldLabel(value="Acme Corp", status=ValueStatus.PRESENT),
        "amount": FieldLabel(value=1250.5, status=ValueStatus.PRESENT),
        "due_date": FieldLabel(value="2025-04-30", status=ValueStatus.PRESENT),
        "status": FieldLabel(value="approved", status=ValueStatus.PRESENT),
        "is_paid": FieldLabel(value=None, status=ValueStatus.EXPLICIT_NULL),
    }
    ex_tr = compile_targets(
        _make_record(doc, {"vendor": f_a, "amount": f_b, "due_date": f_c, "status": f_d, "is_paid": f_e}, labels),
        None,
    )
    batch = collate_typed([ex_tr])
    _, scores = model(batch)
    bd = typed_loss(scores, batch, obs_class_weights=(1.0, 2.2, 2.0))
    bd.total.backward()
    for name, mod_or_param in [
        ("layer_mix_logits", model.layer_mix_logits),
        ("table_pos_proj", model.table_pos_proj),
        ("span_film", model.span_film),
        ("span_anchor_q", model.span_anchor_q),
        ("span_anchor_gate", model.span_anchor_gate),
        ("span_local_dw", model.span_local_dw),
        ("span_local_dw4", model.span_local_dw4),
        ("span_local_dw12", model.span_local_dw12),
        ("span_local_pw", model.span_local_pw),
        ("span_cond_start", model.span_cond_start),
        ("span_cond_end", model.span_cond_end),
        ("enum_lex_proj", model.enum_lex_proj),
        ("enum_lex_gate", model.enum_lex_gate),
        ("obs_head", model.obs_head),
    ]:
        if isinstance(mod_or_param, torch.nn.Parameter):
            gnorm = float(mod_or_param.grad.abs().sum().item()) if mod_or_param.grad is not None else 0.0
        else:
            gnorm = sum(p.grad.abs().sum().item() for p in mod_or_param.parameters() if p.grad is not None)
        assert gnorm > 0.0 and torch.isfinite(torch.tensor(gnorm)), f"Zero/non-finite grad in v2 {name}"
