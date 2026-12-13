"""Property-based metamorphic operators and counterfactual-group auditor for Phase 19 QA.

Metamorphic invariants verified:
1. Reordering irrelevant sentences/facts does not alter the target.
2. Changing an unrelated person's/entity's date or amount does not alter the requested field.
3. Changing a confirmed numeric amount updates the target accurately.
4. Adding a list member updates the corresponding list target in order.
5. Flipping boolean polarity (`false` <-> `true`) affects only dependent boolean targets.
6. Counterfactual group integrity: every `counterfactual_group` stays inside a single
   partition, has matched base/perturbed pairs, changes every declared `changed` field,
   and preserves every declared `invariant` field identically.
"""

from __future__ import annotations

import copy
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from clairlet.data_factory.schema import (
    EvidenceSpanRecord,
    Phase19SlotRecord,
    infer_observability_state,
)

# Extractor callable signature: (document_text, field_name, field_spec) -> (expected_status, expected_value)
SlotExtractorFn = Callable[[str, str, dict[str, Any]], tuple[str, Any]]

BOOLEAN_FLIP_PAIRS: tuple[tuple[str, str], ...] = (
    ("yes", "no"),
    ("true", "false"),
    ("enabled", "disabled"),
    ("required", "not required"),
    ("approved", "denied"),
    ("active", "inactive"),
    ("included", "excluded"),
    ("waived", "not waived"),
    ("sim", "não"),
    ("habilitado", "desabilitado"),
    ("obrigatório", "não obrigatório"),
    ("ativo", "inativo"),
)

CHANGED_DELTA_LABELS: frozenset[str] = frozenset(
    {
        "changed",
        "value_update",
        "polarity_flip",
        "present_to_missing",
        "missing_to_present",
        "list_add",
        "list_remove",
        "date_update",
        "amount_update",
    }
)

INVARIANT_DELTA_LABELS: frozenset[str] = frozenset(
    {
        "invariant",
        "unchanged",
        "distractor_only",
        "reorder_only",
    }
)


def _to_slot_dict(record: Phase19SlotRecord | dict[str, Any]) -> dict[str, Any]:
    if isinstance(record, Phase19SlotRecord):
        return record.to_slot_dict()
    return copy.deepcopy(dict(record))


def _shift_evidence_spans(spans: list[dict[str, Any]], delta: int) -> list[dict[str, Any]]:
    shifted: list[dict[str, Any]] = []
    for sp in spans:
        item = dict(sp)
        item["start"] = int(item["start"]) + delta
        item["end"] = int(item["end"]) + delta
        shifted.append(item)
    return shifted


def _replace_span_in_doc(
    doc: str,
    start: int,
    end: int,
    replacement: str,
    spans: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """Replace `doc[start:end]` with `replacement` and adjust all evidence span offsets."""
    new_doc = doc[:start] + replacement + doc[end:]
    delta = len(replacement) - (end - start)
    new_spans: list[dict[str, Any]] = []
    for sp in spans:
        s = int(sp["start"])
        e = int(sp["end"])
        item = dict(sp)
        if s == start and e == end:
            item["end"] = start + len(replacement)
            item["text"] = replacement
        elif e <= start:
            pass
        elif s >= end:
            item["start"] = s + delta
            item["end"] = e + delta
        else:
            # Span encloses or overlaps the replaced sub-slice
            item["end"] = max(s, e + delta)
            item["text"] = new_doc[item["start"] : item["end"]]
        new_spans.append(item)
    return new_doc, new_spans


# ---------------------------------------------------------------------------
# 1. Irrelevant sentence / fact reordering (target invariance)
# ---------------------------------------------------------------------------


def apply_irrelevant_fact_reorder(
    record: Phase19SlotRecord | dict[str, Any],
    irrelevant_sentences: Sequence[str],
    *,
    prepend_before_doc: bool = True,
) -> dict[str, Any]:
    """Attach reordered irrelevant background sentences while keeping target identical."""
    row = _to_slot_dict(record)
    clean_sents = [s.strip() for s in irrelevant_sentences if s and s.strip()]
    if not clean_sents:
        return row

    reversed_block = " ".join(reversed(clean_sents))
    doc = str(row["document_text"])
    spans = list(row.get("evidence_spans") or [])

    if prepend_before_doc:
        prefix = reversed_block + "\n"
        row["document_text"] = prefix + doc
        row["evidence_spans"] = _shift_evidence_spans(spans, len(prefix))
    else:
        row["document_text"] = doc + "\n" + reversed_block

    # Prompt/completion cache must be invalidated after document perturbation
    row["prompt"] = None
    row["completion_no_eos"] = None
    row["completion"] = None
    return row


def check_irrelevant_reorder_invariance(
    record: Phase19SlotRecord | dict[str, Any],
    irrelevant_sentences: Sequence[str],
    *,
    extractor_fn: SlotExtractorFn | None = None,
) -> tuple[bool, list[str]]:
    """Verify reordering irrelevant sentences leaves the slot target invariant and spans valid."""
    base = _to_slot_dict(record)
    perturbed_pre = apply_irrelevant_fact_reorder(base, irrelevant_sentences, prepend_before_doc=True)
    perturbed_post = apply_irrelevant_fact_reorder(base, irrelevant_sentences, prepend_before_doc=False)

    errors: list[str] = []
    for label, cand in (("prepend", perturbed_pre), ("append", perturbed_post)):
        if (cand["expected_status"], cand["expected_value"]) != (
            base["expected_status"],
            base["expected_value"],
        ):
            errors.append(f"irrelevant_reorder_target_mutated:{label}")
        doc = cand["document_text"]
        for idx, sp in enumerate(cand.get("evidence_spans") or []):
            if doc[sp["start"] : sp["end"]] != sp["text"]:
                errors.append(f"irrelevant_reorder_span_mismatch:{label}:{idx}")
        if extractor_fn is not None:
            st, val = extractor_fn(doc, cand["field_name"], cand.get("field_spec") or {})
            if (st, val) != (base["expected_status"], base["expected_value"]):
                errors.append(f"irrelevant_reorder_extractor_changed:{label}:got={(st, val)!r}")
    return (not errors), errors


# ---------------------------------------------------------------------------
# 2. Unrelated person/entity date or amount perturbation (target invariance)
# ---------------------------------------------------------------------------


def apply_unrelated_entity_perturbation(
    record: Phase19SlotRecord | dict[str, Any],
    *,
    unrelated_entity: str,
    old_fact: str,
    new_fact: str,
) -> dict[str, Any]:
    """Perturb a date/amount belonging to an unrelated entity outside all evidence spans."""
    row = _to_slot_dict(record)
    doc = str(row["document_text"])
    spans = list(row.get("evidence_spans") or [])
    protected_ranges = [(int(sp["start"]), int(sp["end"])) for sp in spans]

    # Try replacing an existing unrelated mention outside protected evidence spans
    replaced = False
    if unrelated_entity in doc and old_fact in doc:
        entity_pos = doc.find(unrelated_entity)
        fact_pos = doc.find(old_fact, entity_pos)
        if fact_pos != -1:
            fact_end = fact_pos + len(old_fact)
            overlaps_evidence = any(
                not (fact_end <= s or fact_pos >= e) for s, e in protected_ranges
            )
            if not overlaps_evidence:
                new_doc, new_spans = _replace_span_in_doc(doc, fact_pos, fact_end, new_fact, spans)
                row["document_text"] = new_doc
                row["evidence_spans"] = new_spans
                replaced = True

    if not replaced:
        # Append an explicit unrelated-entity distractor note containing the perturbed fact
        note = f"\nNote (unrelated record): {unrelated_entity} logged {new_fact}."
        row["document_text"] = doc + note

    row["prompt"] = None
    row["completion_no_eos"] = None
    row["completion"] = None
    return row


def check_unrelated_entity_invariance(
    record: Phase19SlotRecord | dict[str, Any],
    *,
    unrelated_entity: str,
    old_fact: str,
    new_fact: str,
    extractor_fn: SlotExtractorFn | None = None,
) -> tuple[bool, list[str]]:
    """Verify perturbing an unrelated entity's date/amount does not alter the target."""
    base = _to_slot_dict(record)
    perturbed = apply_unrelated_entity_perturbation(
        base,
        unrelated_entity=unrelated_entity,
        old_fact=old_fact,
        new_fact=new_fact,
    )
    errors: list[str] = []
    if (perturbed["expected_status"], perturbed["expected_value"]) != (
        base["expected_status"],
        base["expected_value"],
    ):
        errors.append("unrelated_entity_target_mutated")
    doc = perturbed["document_text"]
    for idx, sp in enumerate(perturbed.get("evidence_spans") or []):
        if doc[sp["start"] : sp["end"]] != sp["text"]:
            errors.append(f"unrelated_entity_span_mismatch:{idx}")
    if extractor_fn is not None:
        st, val = extractor_fn(doc, perturbed["field_name"], perturbed.get("field_spec") or {})
        if (st, val) != (base["expected_status"], base["expected_value"]):
            errors.append(f"unrelated_entity_extractor_changed:got={(st, val)!r}")
    return (not errors), errors


# ---------------------------------------------------------------------------
# 3. Confirmed numeric amount update (accurate target sensitivity)
# ---------------------------------------------------------------------------


def apply_confirmed_amount_update(
    record: Phase19SlotRecord | dict[str, Any],
    *,
    new_amount: int | float,
    formatted_surface: str | None = None,
) -> dict[str, Any]:
    """Update a confirmed numeric amount at its evidence span and update target accurately."""
    row = _to_slot_dict(record)
    if row.get("field_type") != "number" or row.get("expected_status") != "present":
        raise ValueError("apply_confirmed_amount_update requires a present number record")

    doc = str(row["document_text"])
    spans = list(row.get("evidence_spans") or [])
    if not spans:
        raise ValueError("apply_confirmed_amount_update requires at least one evidence span")

    sp0 = spans[0]
    s, e = int(sp0["start"]), int(sp0["end"])
    old_span_text = doc[s:e]

    if formatted_surface is not None:
        replacement = formatted_surface
    else:
        num_str = f"{new_amount:.2f}" if isinstance(new_amount, float) and not new_amount.is_integer() else str(new_amount)
        # Preserve currency prefix/suffix around digits if present in span
        num_match = re.search(r"-?\d+(?:[.,]\d+)*", old_span_text)
        if num_match:
            replacement = old_span_text[: num_match.start()] + num_str + old_span_text[num_match.end() :]
        else:
            replacement = num_str

    new_doc, new_spans = _replace_span_in_doc(doc, s, e, replacement, spans)
    row["document_text"] = new_doc
    row["evidence_spans"] = new_spans
    row["expected_value"] = new_amount
    row["observability_state"] = infer_observability_state(
        field_type="number",
        expected_status="present",
        expected_value=new_amount,
    )
    row["prompt"] = None
    row["completion_no_eos"] = None
    row["completion"] = None
    return row


def check_confirmed_amount_sensitivity(
    record: Phase19SlotRecord | dict[str, Any],
    *,
    new_amount: int | float,
    formatted_surface: str | None = None,
    extractor_fn: SlotExtractorFn | None = None,
) -> tuple[bool, list[str]]:
    """Verify changing a confirmed amount updates the target accurately and preserves span replay."""
    base = _to_slot_dict(record)
    perturbed = apply_confirmed_amount_update(
        base,
        new_amount=new_amount,
        formatted_surface=formatted_surface,
    )
    errors: list[str] = []
    if perturbed["expected_value"] != new_amount:
        errors.append(f"confirmed_amount_target_wrong:expected={new_amount},got={perturbed['expected_value']}")
    if base["expected_value"] != new_amount and perturbed["document_text"] == base["document_text"]:
        errors.append("confirmed_amount_document_unchanged")
    doc = perturbed["document_text"]
    for idx, sp in enumerate(perturbed.get("evidence_spans") or []):
        if doc[sp["start"] : sp["end"]] != sp["text"]:
            errors.append(f"confirmed_amount_span_mismatch:{idx}")
    if extractor_fn is not None:
        st, val = extractor_fn(doc, perturbed["field_name"], perturbed.get("field_spec") or {})
        if st != "present" or val != new_amount:
            errors.append(f"confirmed_amount_extractor_mismatch:expected={new_amount},got={(st, val)!r}")
    return (not errors), errors


# ---------------------------------------------------------------------------
# 4. List member addition (ordered list target update)
# ---------------------------------------------------------------------------


def apply_list_member_addition(
    record: Phase19SlotRecord | dict[str, Any],
    *,
    new_member: str,
    delimiter: str = ", ",
) -> dict[str, Any]:
    """Append a new list member immediately after the last list evidence span (or document list)."""
    row = _to_slot_dict(record)
    if row.get("field_type") != "list" or row.get("expected_status") != "present":
        raise ValueError("apply_list_member_addition requires a present list record")
    if not isinstance(row.get("expected_value"), list):
        raise ValueError("expected_value must be a list")

    doc = str(row["document_text"])
    spans = list(row.get("evidence_spans") or [])
    insertion = f"{delimiter}{new_member}"

    if spans:
        last_end = max(int(sp["end"]) for sp in spans)
        insert_pos = last_end
        new_doc = doc[:insert_pos] + insertion + doc[insert_pos:]
        new_span_start = insert_pos + len(delimiter)
        new_span_end = new_span_start + len(new_member)
        new_spans = list(spans)
        new_spans.append(
            EvidenceSpanRecord(
                start=new_span_start,
                end=new_span_end,
                text=new_member,
            ).model_dump(mode="json")
        )
    else:
        new_doc = doc + insertion
        new_span_start = len(doc) + len(delimiter)
        new_span_end = new_span_start + len(new_member)
        new_spans = [
            EvidenceSpanRecord(
                start=new_span_start,
                end=new_span_end,
                text=new_member,
            ).model_dump(mode="json")
        ]

    row["document_text"] = new_doc
    row["evidence_spans"] = new_spans
    row["expected_value"] = [*row["expected_value"], new_member]
    row["prompt"] = None
    row["completion_no_eos"] = None
    row["completion"] = None
    return row


def check_list_addition_sensitivity(
    record: Phase19SlotRecord | dict[str, Any],
    *,
    new_member: str,
    delimiter: str = ", ",
    extractor_fn: SlotExtractorFn | None = None,
) -> tuple[bool, list[str]]:
    """Verify appending a list member updates the list target in order."""
    base = _to_slot_dict(record)
    perturbed = apply_list_member_addition(base, new_member=new_member, delimiter=delimiter)
    errors: list[str] = []
    expected_list = [*base["expected_value"], new_member]
    if perturbed["expected_value"] != expected_list:
        errors.append("list_addition_target_order_mismatch")
    doc = perturbed["document_text"]
    for idx, sp in enumerate(perturbed.get("evidence_spans") or []):
        if doc[sp["start"] : sp["end"]] != sp["text"]:
            errors.append(f"list_addition_span_mismatch:{idx}")
    if extractor_fn is not None:
        st, val = extractor_fn(doc, perturbed["field_name"], perturbed.get("field_spec") or {})
        if st != "present" or val != expected_list:
            errors.append(f"list_addition_extractor_mismatch:expected={expected_list!r},got={(st, val)!r}")
    return (not errors), errors


# ---------------------------------------------------------------------------
# 5. Boolean polarity flip (flips dependent boolean target only)
# ---------------------------------------------------------------------------


def _flip_polarity_surface(surface: str) -> str | None:
    stripped = surface.strip()
    lower = stripped.casefold()
    for pos, neg in BOOLEAN_FLIP_PAIRS:
        if lower == pos:
            return neg.upper() if stripped.isupper() else (neg.capitalize() if stripped[:1].isupper() else neg)
        if lower == neg:
            return pos.upper() if stripped.isupper() else (pos.capitalize() if stripped[:1].isupper() else pos)
    return None


def apply_boolean_polarity_flip(
    record: Phase19SlotRecord | dict[str, Any],
    *,
    replacement_surface: str | None = None,
) -> dict[str, Any]:
    """Flip an explicit boolean evidence phrase (`true` <-> `false`) and invert target polarity."""
    row = _to_slot_dict(record)
    if row.get("field_type") != "boolean" or row.get("expected_status") != "present":
        raise ValueError("apply_boolean_polarity_flip requires a present boolean record")
    if not isinstance(row.get("expected_value"), bool):
        raise ValueError("expected_value must be a bool")

    doc = str(row["document_text"])
    spans = list(row.get("evidence_spans") or [])
    if not spans:
        raise ValueError("apply_boolean_polarity_flip requires at least one evidence span")

    sp0 = spans[0]
    s, e = int(sp0["start"]), int(sp0["end"])
    old_surface = doc[s:e]
    flipped_surface = replacement_surface or _flip_polarity_surface(old_surface)
    if flipped_surface is None:
        flipped_surface = "no" if row["expected_value"] else "yes"

    new_doc, new_spans = _replace_span_in_doc(doc, s, e, flipped_surface, spans)
    new_val = not bool(row["expected_value"])
    row["document_text"] = new_doc
    row["evidence_spans"] = new_spans
    row["expected_value"] = new_val
    row["observability_state"] = infer_observability_state(
        field_type="boolean",
        expected_status="present",
        expected_value=new_val,
    )
    row["prompt"] = None
    row["completion_no_eos"] = None
    row["completion"] = None
    return row


def check_boolean_polarity_flip(
    dependent_record: Phase19SlotRecord | dict[str, Any],
    *,
    independent_records: Sequence[Phase19SlotRecord | dict[str, Any]] = (),
    replacement_surface: str | None = None,
    extractor_fn: SlotExtractorFn | None = None,
) -> tuple[bool, list[str]]:
    """Verify flipping boolean polarity inverts dependent boolean target and preserves independent targets."""
    base = _to_slot_dict(dependent_record)
    flipped = apply_boolean_polarity_flip(base, replacement_surface=replacement_surface)
    errors: list[str] = []

    if flipped["expected_value"] is not (not base["expected_value"]):
        errors.append("boolean_polarity_not_flipped")
    if flipped["document_text"] == base["document_text"]:
        errors.append("boolean_polarity_document_unchanged")

    new_doc = flipped["document_text"]
    for idx, sp in enumerate(flipped.get("evidence_spans") or []):
        if new_doc[sp["start"] : sp["end"]] != sp["text"]:
            errors.append(f"boolean_polarity_span_mismatch:{idx}")

    if extractor_fn is not None:
        st, val = extractor_fn(new_doc, flipped["field_name"], flipped.get("field_spec") or {})
        if st != "present" or val is not (not base["expected_value"]):
            errors.append(
                f"boolean_polarity_extractor_mismatch:expected={not base['expected_value']},got={(st, val)!r}"
            )
        for ind in independent_records:
            ind_dict = _to_slot_dict(ind)
            ist, ival = extractor_fn(new_doc, ind_dict["field_name"], ind_dict.get("field_spec") or {})
            if (ist, ival) != (ind_dict["expected_status"], ind_dict["expected_value"]):
                errors.append(
                    f"boolean_polarity_affected_independent_field:{ind_dict['field_name']}"
                )

    return (not errors), errors


# ---------------------------------------------------------------------------
# 6. Counterfactual group consistency auditor
# ---------------------------------------------------------------------------


def _infer_cf_role(row: dict[str, Any]) -> str:
    role = str(row.get("counterfactual_role") or "none").strip().lower()
    if role and role != "none":
        return role
    rid = str(row.get("record_id", ""))
    if "::" in rid:
        suffix = rid.rsplit("::", 1)[1].strip().lower()
        if suffix == "base":
            return "base"
        return f"perturbed:{suffix}"
    prov = row.get("provenance") or {}
    if prov.get("cf_role"):
        return str(prov["cf_role"]).strip().lower()
    return "unknown"


def _infer_expected_delta(row: dict[str, Any], field_name: str) -> str:
    delta = str(row.get("counterfactual_expected_delta") or "none").strip().lower()
    if delta and delta != "none":
        return delta
    prov = row.get("provenance") or {}
    changed_fields = set(prov.get("changed_fields") or [])
    invariant_fields = set(prov.get("invariant_fields") or [])
    if field_name in changed_fields:
        return "changed"
    if field_name in invariant_fields:
        return "invariant"
    return "unspecified"


@dataclass
class CounterfactualAuditReport:
    """Audit result across all `counterfactual_group` clusters in one or more datasets."""

    total_cf_rows: int = 0
    total_groups: int = 0
    valid_groups: int = 0
    invalid_groups: int = 0
    groups_crossing_partitions: dict[str, list[str]] = field(default_factory=dict)
    violation_counts: dict[str, int] = field(default_factory=dict)
    sample_violations: list[dict[str, Any]] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.invalid_groups == 0 and not self.groups_crossing_partitions

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "total_cf_rows": self.total_cf_rows,
            "total_groups": self.total_groups,
            "valid_groups": self.valid_groups,
            "invalid_groups": self.invalid_groups,
            "groups_crossing_partitions_count": len(self.groups_crossing_partitions),
            "sample_groups_crossing_partitions": dict(
                list(self.groups_crossing_partitions.items())[:25]
            ),
            "violation_counts": dict(sorted(self.violation_counts.items())),
            "sample_violations": list(self.sample_violations),
        }


def audit_counterfactual_groups(
    records: Iterable[Phase19SlotRecord | dict[str, Any]],
    *,
    partition_tag_fn: Callable[[dict[str, Any]], str] | None = None,
    max_sample_violations: int = 25,
) -> CounterfactualAuditReport:
    """Audit counterfactual pair integrity and single-partition containment across records.

    Verifies for every `counterfactual_group`:
    - All rows in the group live in the exact same partition (`partition_role` / `partition_tag_fn`).
    - Group contains matched base and perturbed members.
    - Perturbed documents actually differ from the base document text.
    - Every field declared `changed` (or `polarity_flip` / `value_update` / `present_to_missing` /
      `missing_to_present`) genuinely changed `(expected_status, expected_value)` from base.
    - Every field declared `invariant` kept `(expected_status, expected_value)` identical to base.
    """
    groups: dict[str, list[tuple[dict[str, Any], str]]] = {}
    report = CounterfactualAuditReport()

    for raw in records:
        row = raw.to_slot_dict() if isinstance(raw, Phase19SlotRecord) else dict(raw)
        prov = row.get("provenance") or {}
        gid = row.get("counterfactual_group") or prov.get("cf_group") or prov.get("cf_group_id")
        if not gid:
            continue
        gid_str = str(gid)
        part = partition_tag_fn(row) if partition_tag_fn is not None else str(row.get("partition_role", "train"))
        groups.setdefault(gid_str, []).append((row, part))
        report.total_cf_rows += 1

    report.total_groups = len(groups)
    viol_counter: Counter[str] = Counter()

    for gid, items in sorted(groups.items()):
        group_viols: list[str] = []
        parts = sorted({p for _, p in items})
        if len(parts) > 1:
            report.groups_crossing_partitions[gid] = parts
            group_viols.append(f"counterfactual_group_crosses_partitions:{parts}")

        base_rows: list[dict[str, Any]] = []
        perturbed_rows: list[dict[str, Any]] = []
        for row, _ in items:
            role = _infer_cf_role(row)
            if role == "base":
                base_rows.append(row)
            else:
                perturbed_rows.append(row)

        if not base_rows and not perturbed_rows:
            group_viols.append("empty_counterfactual_group")
        elif not base_rows:
            group_viols.append("missing_base_member_in_group")
        elif not perturbed_rows:
            group_viols.append("missing_perturbed_member_in_group")
        else:
            # Index base slots by field_name
            base_by_field: dict[str, dict[str, Any]] = {
                str(r["field_name"]): r for r in base_rows
            }
            for prow in perturbed_rows:
                fname = str(prow["field_name"])
                brow = base_by_field.get(fname)
                if brow is None:
                    # Matched pair only required when base has same field
                    continue
                b_doc = str(brow.get("document_text", ""))
                p_doc = str(prow.get("document_text", ""))
                if b_doc and p_doc and b_doc == p_doc:
                    group_viols.append(f"noop_perturbed_document:{fname}")

                b_target = (brow.get("expected_status"), brow.get("expected_value"))
                p_target = (prow.get("expected_status"), prow.get("expected_value"))
                delta = _infer_expected_delta(prow, fname)

                if delta in CHANGED_DELTA_LABELS:
                    if b_target == p_target:
                        group_viols.append(f"declared_changed_field_did_not_change:{fname}:{delta}")
                    elif delta == "polarity_flip":
                        if not (
                            isinstance(brow.get("expected_value"), bool)
                            and isinstance(prow.get("expected_value"), bool)
                            and brow.get("expected_value") is (not prow.get("expected_value"))
                        ):
                            group_viols.append(f"polarity_flip_invalid_values:{fname}")
                    elif delta == "present_to_missing":
                        if not (brow.get("expected_status") == "present" and prow.get("expected_status") == "missing"):
                            group_viols.append(f"present_to_missing_invalid_transition:{fname}")
                    elif delta == "missing_to_present":
                        if not (brow.get("expected_status") == "missing" and prow.get("expected_status") == "present"):
                            group_viols.append(f"missing_to_present_invalid_transition:{fname}")
                elif delta in INVARIANT_DELTA_LABELS:
                    if b_target != p_target:
                        group_viols.append(f"declared_invariant_field_changed:{fname}:{delta}")

        if group_viols:
            report.invalid_groups += 1
            for v in group_viols:
                viol_counter[v.split(":", 1)[0]] += 1
            if len(report.sample_violations) < max_sample_violations:
                report.sample_violations.append(
                    {
                        "counterfactual_group": gid,
                        "partitions": parts,
                        "row_count": len(items),
                        "violations": group_viols,
                    }
                )
        else:
            report.valid_groups += 1

    report.violation_counts = dict(viol_counter)
    return report
