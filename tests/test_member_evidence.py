import json

from clairlet.runtime.member_evidence import (
    DeterministicOperationSupport,
    LabeledBundleSupport,
    MemberContract,
    MemberOccurrence,
    NormalizationSupport,
    SourceCitation,
    SpanSupport,
    legacy_flat_offset_coverage,
    member_contract_from_dict,
    member_contract_to_dict,
    score_member_evidence,
)


def citation(row: str, occurrence: str, text: str, document: str) -> SourceCitation:
    start = document.index(text)
    return SourceCitation(row, occurrence, start, start + len(text), text)


def member(value: object, support: object, occurrence: str) -> MemberOccurrence:
    return MemberOccurrence(occurrence, value, support)  # type: ignore[arg-type]


def test_missing_member_is_incomplete_even_when_another_member_is_supported() -> None:
    doc = "alpha; beta"
    first = SpanSupport(citation("row", "left", "alpha", doc))
    second = SpanSupport(citation("row", "right", "beta", doc))
    gold = MemberContract("row", (member("alpha", first, "g1"), member("beta", second, "g2")), False)
    pred = MemberContract("row", (member("alpha", first, "p1"),), False)
    score = score_member_evidence(gold, pred, {"row": doc})
    assert (score.matched_members, score.missing_members, score.support_complete) == (1, 1, False)


def test_swapped_and_wrong_row_citations_are_not_value_certified() -> None:
    doc = "red; blue"
    red = SpanSupport(citation("row", "red-occ", "red", doc))
    blue = SpanSupport(citation("row", "blue-occ", "blue", doc))
    gold = MemberContract("row", (member("red", red, "g1"), member("blue", blue, "g2")), True)
    swapped = MemberContract("row", (member("red", blue, "p1"), member("blue", red, "p2")), True)
    score = score_member_evidence(gold, swapped, {"row": doc})
    assert score.matched_members == 0
    assert score.extra_citations == 2
    assert not score.support_complete

    same_text = "red"
    wrong_row = SpanSupport(citation("other-row", "other-red", same_text, same_text))
    row_gold = MemberContract("row", (member("red", red, "gold-red"),), True)
    wrong = MemberContract("row", (member("red", wrong_row, "pred-red"),), True)
    wrong_score = score_member_evidence(row_gold, wrong, {"row": same_text, "other-row": same_text})
    assert wrong_score.matched_members == 0
    assert wrong_score.wrong_row_citations == 1
    assert not wrong_score.support_complete


def test_duplicate_values_keep_distinct_source_occurrences() -> None:
    doc = "key, key"
    first = SpanSupport(citation("row", "first-key", "key", doc))
    second_pos = doc.rindex("key")
    second = SpanSupport(SourceCitation("row", "second-key", second_pos, second_pos + 3, "key"))
    gold = MemberContract("row", (member("key", first, "gold-1"), member("key", second, "gold-2")), False)
    predicted = MemberContract("row", (member("key", second, "pred-2"), member("key", first, "pred-1")), False)
    score = score_member_evidence(gold, predicted, {"row": doc})
    assert score.matched_members == 2
    assert score.occurrence_recall == 1.0
    assert score.support_complete


def test_reused_source_occurrence_cannot_support_two_duplicate_members() -> None:
    doc = "key"
    same = SpanSupport(citation("row", "single-key", "key", doc))
    for ordered in (True, False):
        gold = MemberContract(
            "row", (member("key", same, "gold-1"), member("key", same, "gold-2")), ordered
        )
        predicted = MemberContract(
            "row", (member("key", same, "pred-1"), member("key", same, "pred-2")), ordered
        )
        score = score_member_evidence(gold, predicted, {"row": doc})
        assert score.reused_citations == 1
        assert score.matched_members == 1
        assert not score.support_complete


def test_extra_citation_is_reported_separately() -> None:
    doc = "one two"
    one = SpanSupport(citation("row", "one-occ", "one", doc))
    two = citation("row", "two-occ", "two", doc)
    pred_support = LabeledBundleSupport("combined", (one.citation, two), " ")
    gold = MemberContract("row", (member("one", one, "g"),), True)
    pred = MemberContract("row", (member("one two", pred_support, "p"),), True)
    score = score_member_evidence(gold, pred, {"row": doc})
    assert score.extra_citations == 2
    assert score.missing_members == 1
    assert not score.support_complete


def test_alternate_span_support_can_be_accepted_without_string_only_matching() -> None:
    doc = "a key and another key and last key"
    first = SpanSupport(citation("row", "first", "key", doc))
    pos = doc.rindex("key")
    alternate = SpanSupport(SourceCitation("row", "alternate", pos, pos + 3, "key"))
    gold_member = MemberOccurrence("g", "key", first, (alternate,))
    gold = MemberContract("row", (gold_member,), True)
    pred = MemberContract("row", (member("key", alternate, "p"),), True)
    assert score_member_evidence(gold, pred, {"row": doc}).support_complete
    last = doc.rindex("key")
    unaccepted = SpanSupport(SourceCitation("row", "unaccepted", last, last + 3, "key"))
    wrong = MemberContract("row", (member("key", unaccepted, "p"),), True)
    assert not score_member_evidence(gold, wrong, {"row": doc}).support_complete


def test_deterministic_operation_support_must_replay() -> None:
    doc = "7 and 5"
    seven = citation("row", "seven", "7", doc)
    five = citation("row", "five", "5", doc)
    good = DeterministicOperationSupport("sum", (seven, five), (7, 5), 12)
    gold = MemberContract("row", (member(12, good, "g"),), True)
    assert score_member_evidence(gold, gold, {"row": doc}).support_complete
    bad = DeterministicOperationSupport("sum", (seven, five), (7, 5), 13)
    predicted = MemberContract("row", (member(13, bad, "p"),), True)
    score = score_member_evidence(gold, predicted, {"row": doc})
    assert not score.emitted_support_complete
    assert not score.support_complete


def test_direct_span_cannot_claim_a_different_member_value() -> None:
    doc = "source says twelve"
    citation_record = citation("row", "twelve", "twelve", doc)
    support = SpanSupport(citation_record)
    gold = MemberContract("row", (member("twelve", support, "g"),), True)
    mismatched = MemberContract("row", (member("13", support, "p"),), True)
    score = score_member_evidence(gold, mismatched, {"row": doc})
    assert not score.emitted_support_complete
    assert not score.support_complete


def test_normalization_whitelist_replays_and_rejects_unknown_rules() -> None:
    doc = "  Ｔwelve  "
    citation_record = citation("row", "wide-twelve", "Ｔwelve", doc)
    support = NormalizationSupport(
        "nfkc_whitespace_casefold_v1", (citation_record,), "twelve", raw_joiner=""
    )
    gold = MemberContract("row", (member("twelve", support, "g"),), True)
    assert score_member_evidence(gold, gold, {"row": doc}).support_complete

    unknown = NormalizationSupport("custom_casefold", (citation_record,), "twelve")
    prediction = MemberContract("row", (member("twelve", unknown, "p"),), True)
    score = score_member_evidence(gold, prediction, {"row": doc})
    assert not score.emitted_support_complete
    assert not score.support_complete

    incorrect_claim = NormalizationSupport(
        "nfkc_whitespace_casefold_v1", (citation_record,), "eleven"
    )
    prediction = MemberContract("row", (member("eleven", incorrect_claim, "p"),), True)
    score = score_member_evidence(gold, prediction, {"row": doc})
    assert not score.emitted_support_complete
    assert not score.support_complete


def test_ordered_policy_mismatch_is_exposed_and_fails_matching() -> None:
    doc = "item"
    support = SpanSupport(citation("row", "item", "item", doc))
    ordered = MemberContract("row", (member("item", support, "g"),), True)
    unordered = MemberContract("row", (member("item", support, "p"),), False)
    score = score_member_evidence(ordered, unordered, {"row": doc})
    assert not score.policy_match
    assert score.matched_members == 0
    assert not score.support_complete


def test_ordered_alignment_and_unordered_matching_policies() -> None:
    doc = "A; B"
    a = SpanSupport(citation("row", "a", "A", doc))
    b = SpanSupport(citation("row", "b", "B", doc))
    gold = MemberContract("row", (member("A", a, "g-a"), member("B", b, "g-b")), True)
    reverse = MemberContract("row", (member("B", b, "p-b"), member("A", a, "p-a")), True)
    assert score_member_evidence(gold, reverse, {"row": doc}).matched_members == 0
    unordered_gold = MemberContract("row", gold.members, False)
    unordered_reverse = MemberContract("row", reverse.members, False)
    assert score_member_evidence(unordered_gold, unordered_reverse, {"row": doc}).support_complete


def test_normalization_support_and_legacy_metric_name() -> None:
    doc = "TWELVE"
    citation_record = citation("row", "twelve", "TWELVE", doc)
    support = NormalizationSupport(
        "nfkc_whitespace_casefold_v1", (citation_record,), "twelve"
    )
    gold = MemberContract("row", (member("twelve", support, "g"),), True)
    pred = MemberContract("row", (member("twelve", support, "p"),), True)
    score = score_member_evidence(
        gold, pred, {"row": doc}, gold_offsets={(0, 6)}, predicted_offsets={(0, 6), (0, 3)}
    )
    assert score.support_complete
    assert score.legacy_flat_offset_coverage is True
    assert legacy_flat_offset_coverage({(0, 6)}, {(0, 6)}) is True


def test_member_contract_json_round_trip_preserves_occurrences_and_supports() -> None:
    doc = "key, key, Ｔwelve"
    first = SpanSupport(citation("row", "key-first", "key", doc))
    second_pos = doc.index("key", doc.index("key") + 1)
    second_citation = SourceCitation("row", "key-second", second_pos, second_pos + 3, "key")
    second = SpanSupport(second_citation)
    normalized_citation = citation("row", "wide-twelve", "Ｔwelve", doc)
    normalized = NormalizationSupport(
        "nfkc_whitespace_casefold_v1", (normalized_citation,), "twelve"
    )
    contract = MemberContract(
        "row",
        (
            MemberOccurrence("member-1", "key", first, (second,)),
            MemberOccurrence("member-2", "key", second),
            MemberOccurrence("member-3", "twelve", normalized),
        ),
        False,
    )

    payload = json.loads(json.dumps(member_contract_to_dict(contract)))
    restored = member_contract_from_dict(payload)
    assert restored == contract
    assert [item.normalized_value for item in restored.members] == ["key", "key", "twelve"]
    assert restored.members[0].support.citation.occurrence_id == "key-first"  # type: ignore[union-attr]
    assert restored.members[1].support.citation.occurrence_id == "key-second"  # type: ignore[union-attr]
    assert restored.members[0].accepted_supports == (second,)
