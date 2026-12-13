"""Executable source-span counterfactuals and P7-D corrective minimal-pair generators.

Includes the executable solver ported from Clairlet-Surgery (`research/surgery/counterfactuals/pairs.py`,
commit `0a44005`) plus verified minimal-pair generators targeting list enumeration, exclusions,
ordering, deduplication, conditional selection, nested objects, similar entities, superseded
corrections, missing-vs-present fields, and EN/PT multilingual pairs.
"""

from __future__ import annotations

import random
import re
from datetime import date, timedelta
from typing import Any

from clairlet.schemas.canonical import (
    CanonicalRecord,
    Difficulty,
    FieldLabel,
    FieldSpec,
    FieldType,
    SourceSpan,
    SplitName,
    ValueStatus,
    VerificationTier,
)


def solve_counterfactual_text(text: str, entity: str) -> dict[str, tuple[Any, tuple[int, int] | None]]:
    """Deterministic source-span solver ported from Surgery (`counterfactuals/pairs.py`)."""
    result: dict[str, tuple[Any, tuple[int, int] | None]] = {}
    for key, pattern, convert in [
        ("quantity", r"quantity (\d+)", int),
        ("date", r"date ([\d-]+)", str),
        ("approved", r"approved (yes|no)", lambda x: x == "yes"),
    ]:
        matches = list(re.finditer(rf"(?m)^{re.escape(entity)} (?:current|corrected) {pattern}\.$", text))
        result[key] = (convert(matches[-1][1]), matches[-1].span(1)) if matches else (None, None)
    return result


def generate_counterfactual_group(seed: int) -> list[dict[str, Any]]:
    """Emit 8 paired counterfactual variants with exact source spans and invariant/changed field lists."""
    rng = random.Random(seed)
    n = rng.randrange(1, 90)
    d = date(2028, 1, 1) + timedelta(days=rng.randrange(300))
    text = f"Alpha current quantity {n}.\nAlpha current date {d}.\nAlpha current approved yes."
    alt = f"Beta current quantity {n + 1}."
    variants = [
        ("original", text, "Alpha"),
        ("absence", text.split("\n", 1)[1], "Alpha"),
        ("correction", text + f"\nAlpha corrected quantity {n + 2}.", "Alpha"),
        ("negation", text.replace("yes.", "no."), "Alpha"),
        ("number", text.replace(f"quantity {n}.", f"quantity {n + 3}."), "Alpha"),
        ("date", text.replace(str(d), str(d + timedelta(days=1))), "Alpha"),
        ("distractor", text + "\n" + alt, "Alpha"),
        ("query", text + "\n" + alt, "Beta"),
    ]
    baseline = solve_counterfactual_text(text, "Alpha")
    rows: list[dict[str, Any]] = []
    for kind, doc, entity in variants:
        expected = solve_counterfactual_text(doc, entity)
        changed = [k for k, v in expected.items() if v[0] != baseline[k][0]]
        rows.append(
            {
                "group": seed,
                "kind": kind,
                "text": doc,
                "entity": entity,
                "answers": expected,
                "change": changed,
                "invariant": sorted(set(expected) - set(changed)),
            }
        )
    return rows


def counterfactual_rows_to_canonical_records(
    rows: list[dict[str, Any]],
    *,
    split: SplitName = SplitName.TRAIN,
    id_prefix: str = "surgery_cf",
) -> list[CanonicalRecord]:
    """Convert Surgery counterfactual rows into verified CanonicalRecord objects."""
    records: list[CanonicalRecord] = []
    for row in rows:
        entity = row["entity"]
        doc = row["text"]
        ans = row["answers"]
        fields = {
            "target_quantity": FieldSpec(name="target_quantity", type=FieldType.NUMBER, integer=True, instructions=f"Latest quantity for {entity}"),
            "effective_date": FieldSpec(name="effective_date", type=FieldType.DATE, instructions=f"Date for {entity}"),
            "is_approved": FieldSpec(name="is_approved", type=FieldType.BOOLEAN, instructions=f"Approval flag for {entity}"),
        }
        key_map = {"quantity": "target_quantity", "date": "effective_date", "approved": "is_approved"}
        labels: dict[str, FieldLabel] = {}
        for src_k, fname in key_map.items():
            val, span = ans[src_k]
            if val is None:
                labels[fname] = FieldLabel(value=None, status=ValueStatus.MISSING)
            else:
                ev = [SourceSpan(start=span[0], end=span[1], text=doc[span[0] : span[1]])] if span else []
                labels[fname] = FieldLabel(value=val, status=ValueStatus.PRESENT, evidence_spans=ev)
        rid = f"{id_prefix}::g{row['group']}::{row['kind']}"
        records.append(
            CanonicalRecord(
                record_id=rid,
                document_id=f"doc_{id_prefix}_{row['group']}_{row['kind']}",
                source_dataset="clairlet/counterfactual-pairs",
                source_record_id=rid,
                source_revision="phase7-surgery-v1",
                source_license="Apache-2.0",
                language="en",
                split=split,
                difficulty=Difficulty.HARD,
                verification_tier=VerificationTier.GOLD,
                document_text=doc,
                fields=fields,
                original_labels=labels,
                split_group_id=f"{id_prefix}_g{row['group']}",
                generation_config={"group": row["group"], "variant_kind": row["kind"], "change": row["change"], "invariant": row["invariant"]},
            )
        )
    return records


_ITEMS_EN = [
    "HDMI Adapter", "USB-C Dock", "NVMe Enclosure", "Patch Cable", "Surge Strip",
    "Desk Lamp", "Thermal Paste", "Ethernet Switch", "SD Reader", "Keycap Set",
]
_ITEMS_PT = [
    "Adaptador HDMI", "Cabo USB-C", "Filtro de Linha", "Switch Gigabit", "Suporte Articulado",
    "Leitor SD", "Pasta Termica", "Cabo de Rede", "Hub USB", "Limpador de Contatos",
]
_VENDORS = ["Northwind Logistics", "Serra Alta Systems", "BlueRiver Labs", "LusoTech Supply", "Harborline Freight"]
_STATUSES = ["active", "pending", "cancelled", "completed"]


def _make_record(
    rid: str,
    group_id: str,
    variant: str,
    lang: str,
    doc: str,
    fields: dict[str, FieldSpec],
    labels: dict[str, FieldLabel],
    category: str,
    split: SplitName,
) -> CanonicalRecord:
    return CanonicalRecord(
        record_id=rid,
        document_id=f"doc_{rid}",
        source_dataset="clairlet/p7d-corrective-cf",
        source_record_id=rid,
        source_revision="p7d-v1",
        source_license="Apache-2.0",
        language=lang,
        split=split,
        difficulty=Difficulty.HARD,
        verification_tier=VerificationTier.GOLD,
        document_text=doc,
        fields=fields,
        original_labels=labels,
        split_group_id=group_id,
        generation_config={"group": group_id, "variant_kind": variant, "category": category},
    )


def generate_p7d_counterfactual_suite(
    *,
    num_groups: int = 40,
    seed_offset: int = 91000,
    split: SplitName = SplitName.TRAIN,
) -> list[CanonicalRecord]:
    """Generate deterministic minimal-pair CanonicalRecords targeting Phase 7 list & edge failure modes.

    Emits 8 variants per group (total = 8 * num_groups records):
    1. list_enumeration (complete ordered list with duplicate collapse + invariant scalar)
    2. list_exclusion (cancelled/excluded item dropped while active kept in order)
    3. conditional_selection (threshold filter on numeric values)
    4. superseded_correction (amendment overrides earlier list/date while vendor stays invariant)
    5. nested_object (structured summary + ordered item codes)
    6. similar_entities (Primary vs Backup entity disambiguation)
    7. missing_vs_present (explicit missingness of excluded/conditional list or date)
    8. multilingual_pt (Portuguese phrasing for exclusions, deduplication & dates)
    """
    records: list[CanonicalRecord] = []
    for g in range(num_groups):
        rng = random.Random(seed_offset + g)
        gid = f"p7d_{seed_offset + g}"
        vendor = rng.choice(_VENDORS)
        order_id = f"PO-{4100 + g}"
        ship_date = (date(2027, 2, 1) + timedelta(days=rng.randrange(250))).isoformat()
        amended_date = (date(2027, 2, 1) + timedelta(days=rng.randrange(250, 320))).isoformat()

        chosen = rng.sample(_ITEMS_EN, 5)
        prices = [rng.randint(15, 220) for _ in range(4)]

        # 1. Complete list enumeration + deduplication
        dup_item = chosen[1]
        doc1 = (
            f"Purchase Memo {order_id}\n"
            f"Vendor: {vendor}\n"
            f"Requested delivery date: {ship_date}\n"
            f"Approved line items (in order): {chosen[0]}, {chosen[1]}, {chosen[2]}, {dup_item}, {chosen[3]}.\n"
            f"Priority flag: true"
        )
        f1 = {
            "order_id": FieldSpec(name="order_id", type=FieldType.TEXT, instructions="Purchase order identifier"),
            "vendor": FieldSpec(name="vendor", type=FieldType.TEXT, instructions="Vendor organization name"),
            "delivery_date": FieldSpec(name="delivery_date", type=FieldType.DATE, instructions="Requested delivery date"),
            "approved_items": FieldSpec(name="approved_items", type=FieldType.LIST, instructions="Ordered unique list of approved line items"),
            "is_priority": FieldSpec(name="is_priority", type=FieldType.BOOLEAN, instructions="Whether order is priority"),
        }
        l1 = {
            "order_id": FieldLabel(value=order_id, status=ValueStatus.PRESENT),
            "vendor": FieldLabel(value=vendor, status=ValueStatus.PRESENT),
            "delivery_date": FieldLabel(value=ship_date, status=ValueStatus.PRESENT),
            "approved_items": FieldLabel(value=[chosen[0], chosen[1], chosen[2], chosen[3]], status=ValueStatus.PRESENT),
            "is_priority": FieldLabel(value=True, status=ValueStatus.PRESENT),
        }
        records.append(_make_record(f"p7d::{gid}::enum_dedup", gid, "list_enumeration_dedup", "en", doc1, f1, l1, "list_enumeration", split))

        # 2. Minimal-pair exclusion: one item marked cancelled, same order & vendor
        doc2 = (
            f"Purchase Memo {order_id}\n"
            f"Vendor: {vendor}\n"
            f"Requested delivery date: {ship_date}\n"
            f"Line items: {chosen[0]} (confirmed), {chosen[1]} (cancelled), {chosen[2]} (confirmed), {chosen[3]} (confirmed).\n"
            f"Priority flag: true"
        )
        f2 = {
            **f1,
            "approved_items": FieldSpec(name="approved_items", type=FieldType.LIST, instructions="Ordered list of confirmed (non-cancelled) items only"),
        }
        l2 = {
            **l1,
            "approved_items": FieldLabel(value=[chosen[0], chosen[2], chosen[3]], status=ValueStatus.PRESENT),
        }
        records.append(_make_record(f"p7d::{gid}::exclusion", gid, "list_exclusion", "en", doc2, f2, l2, "list_exclusion", split))

        # 3. Conditional threshold filter + ordering
        thresh = 80
        kept = [it for it, pr in zip(chosen[:4], prices, strict=True) if pr >= thresh]
        lines = "\n".join(f"- {it}: USD {pr}" for it, pr in zip(chosen[:4], prices, strict=True))
        doc3 = f"Expense Audit {order_id} ({vendor})\nItems billed:\n{lines}\nAudit threshold: USD {thresh}"
        f3 = {
            "vendor": FieldSpec(name="vendor", type=FieldType.TEXT, instructions="Vendor name"),
            "high_value_items": FieldSpec(name="high_value_items", type=FieldType.LIST, instructions="Item names with price >= USD 80 in document order"),
            "highest_price": FieldSpec(name="highest_price", type=FieldType.NUMBER, integer=True, instructions="Maximum single-item USD price"),
        }
        l3 = {
            "vendor": FieldLabel(value=vendor, status=ValueStatus.PRESENT),
            "high_value_items": FieldLabel(
                value=kept,
                status=ValueStatus.PRESENT if kept else ValueStatus.EMPTY,
            ),
            "highest_price": FieldLabel(value=max(prices), status=ValueStatus.PRESENT),
        }
        records.append(_make_record(f"p7d::{gid}::conditional", gid, "conditional_selection", "en", doc3, f3, l3, "conditional_selection", split))

        # 4. Superseded date + list correction (invariant vendor)
        doc4 = (
            f"Initial Notice {order_id}\nVendor: {vendor}\nScheduled date: {ship_date}\n"
            f"Deliverables: {chosen[0]}, {chosen[1]}.\n"
            f"Amendment Notice {order_id}\nAmended scheduled date: {amended_date}\n"
            f"Updated deliverables (replacing initial list): {chosen[2]}, {chosen[3]}, {chosen[4]}."
        )
        f4 = {
            "vendor": FieldSpec(name="vendor", type=FieldType.TEXT, instructions="Vendor name"),
            "final_date": FieldSpec(name="final_date", type=FieldType.DATE, instructions="Final amended scheduled date"),
            "final_deliverables": FieldSpec(name="final_deliverables", type=FieldType.LIST, instructions="Latest amended list of deliverables"),
        }
        l4 = {
            "vendor": FieldLabel(value=vendor, status=ValueStatus.PRESENT),
            "final_date": FieldLabel(value=amended_date, status=ValueStatus.PRESENT),
            "final_deliverables": FieldLabel(value=[chosen[2], chosen[3], chosen[4]], status=ValueStatus.PRESENT),
        }
        records.append(_make_record(f"p7d::{gid}::superseded", gid, "superseded_correction", "en", doc4, f4, l4, "superseded_information", split))

        # 5. Nested object + list
        doc5 = (
            f"Shipment Manifest {order_id}\nCarrier: {vendor}\nDispatch Date: {ship_date}\n"
            f"Status: {_STATUSES[g % 4]}\nPackages: {chosen[0]}, {chosen[2]}."
        )
        f5 = {
            "dispatch_summary": FieldSpec(name="dispatch_summary", type=FieldType.OBJECT, instructions="Object with keys carrier, date, status"),
            "packages": FieldSpec(name="packages", type=FieldType.LIST, instructions="Ordered list of package names"),
        }
        l5 = {
            "dispatch_summary": FieldLabel(
                value={"carrier": vendor, "date": ship_date, "status": _STATUSES[g % 4]},
                status=ValueStatus.PRESENT,
            ),
            "packages": FieldLabel(value=[chosen[0], chosen[2]], status=ValueStatus.PRESENT),
        }
        records.append(_make_record(f"p7d::{gid}::nested_obj", gid, "nested_object", "en", doc5, f5, l5, "nested_objects", split))

        # 6. Similar entities distractor (Primary vs Secondary)
        doc6 = (
            f"Contract {order_id}\n"
            f"Primary Supplier: {vendor}\nPrimary Items: {chosen[0]}, {chosen[1]}\nPrimary Cutoff: {ship_date}\n"
            f"Backup Supplier: {chosen[4]} Corp\nBackup Items: {chosen[2]}, {chosen[3]}\nBackup Cutoff: {amended_date}"
        )
        f6 = {
            "primary_supplier": FieldSpec(name="primary_supplier", type=FieldType.TEXT, instructions="Primary Supplier name"),
            "primary_items": FieldSpec(name="primary_items", type=FieldType.LIST, instructions="Items assigned to Primary Supplier only"),
            "backup_cutoff": FieldSpec(name="backup_cutoff", type=FieldType.DATE, instructions="Cutoff date for Backup Supplier"),
        }
        l6 = {
            "primary_supplier": FieldLabel(value=vendor, status=ValueStatus.PRESENT),
            "primary_items": FieldLabel(value=[chosen[0], chosen[1]], status=ValueStatus.PRESENT),
            "backup_cutoff": FieldLabel(value=amended_date, status=ValueStatus.PRESENT),
        }
        records.append(_make_record(f"p7d::{gid}::similar_entities", gid, "similar_entities", "en", doc6, f6, l6, "similar_entities", split))

        # 7. Missing vs present discrimination (no urgent items, no cancellation date)
        doc7 = (
            f"Daily Intake {order_id}\nAccount: {vendor}\nStandard items queued: {chosen[0]}, {chosen[3]}.\n"
            f"Urgent escalation items: none stated.\nExpedite fee waived: false"
        )
        f7 = {
            "account": FieldSpec(name="account", type=FieldType.TEXT, instructions="Account name"),
            "standard_items": FieldSpec(name="standard_items", type=FieldType.LIST, instructions="Queued standard items"),
            "cancellation_date": FieldSpec(name="cancellation_date", type=FieldType.DATE, instructions="Cancellation date if mentioned"),
            "fee_waived": FieldSpec(name="fee_waived", type=FieldType.BOOLEAN, instructions="Whether expedite fee is waived"),
        }
        l7 = {
            "account": FieldLabel(value=vendor, status=ValueStatus.PRESENT),
            "standard_items": FieldLabel(value=[chosen[0], chosen[3]], status=ValueStatus.PRESENT),
            "cancellation_date": FieldLabel(value=None, status=ValueStatus.MISSING),
            "fee_waived": FieldLabel(value=False, status=ValueStatus.PRESENT),
        }
        records.append(_make_record(f"p7d::{gid}::missing_present", gid, "missing_vs_present", "en", doc7, f7, l7, "missing_vs_present", split))

        # 8. Multilingual PT enumeration + exclusion + dedup
        pt_items = rng.sample(_ITEMS_PT, 4)
        doc8 = (
            f"Pedido {order_id}\nFornecedor: {vendor}\nData prevista: {ship_date}\n"
            f"Itens ativos: {pt_items[0]}, {pt_items[1]}, {pt_items[0]} (duplicado), {pt_items[2]}.\n"
            f"Item removido por ruptura: {pt_items[3]}."
        )
        f8 = {
            "fornecedor": FieldSpec(name="fornecedor", type=FieldType.TEXT, instructions="Nome do fornecedor"),
            "data_prevista": FieldSpec(name="data_prevista", type=FieldType.DATE, instructions="Data prevista de entrega"),
            "itens_ativos": FieldSpec(name="itens_ativos", type=FieldType.LIST, instructions="Lista ordenada sem duplicados dos itens ativos"),
        }
        l8 = {
            "fornecedor": FieldLabel(value=vendor, status=ValueStatus.PRESENT),
            "data_prevista": FieldLabel(value=ship_date, status=ValueStatus.PRESENT),
            "itens_ativos": FieldLabel(value=[pt_items[0], pt_items[1], pt_items[2]], status=ValueStatus.PRESENT),
        }
        records.append(_make_record(f"p7d::{gid}::pt_list", gid, "multilingual_pt", "pt", doc8, f8, l8, "multilingual", split))

    return records
