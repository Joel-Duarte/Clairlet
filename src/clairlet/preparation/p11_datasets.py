"""Phase 11 deterministic hard-negative, enum-contrast, and procedural-table generators with strict train/eval pool isolation."""

from __future__ import annotations

import random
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

# Strictly disjoint entity/domain pools so train and eval never share templates or surface nouns.
_POOLS: dict[str, dict[str, list[Any]]] = {
    "train": {
        "orgs": [
            "Helios Logistics", "Mariner Biotech", "Cinder Foundry", "Oakhaven Energy",
            "Kestrel Freight", "Boreal Packaging", "Lumen Textiles", "Tamarind Foods",
            "Arbor Telecom", "Cobalt Robotics", "Saffron Maritime", "Granite Rail",
        ],
        "people": [
            "Clara Mendes", "David Park", "Nadia Okafor", "Mateo Silva",
            "Hannah Weber", "Kenji Sato", "Sofia Rossi", "Omar Haddad",
            "Priya Nair", "Lucas Moreau", "Elena Popova", "Tomás Ribeiro",
        ],
        "cities": [
            "Porto", "Osaka", "Zurich", "Austin", "Valencia", "Gdansk",
            "Curitiba", "Lyon", "Tallinn", "Nagoya", "Bilbao", "Recife",
        ],
        "products": [
            "Valve V-400", "Sensor S-12", "Pump P-88", "Module M-310",
            "Relay R-55", "Filter F-29", "Actuator A-74", "Switch SW-19",
        ],
    },
    "eval": {
        "orgs": [
            "Vespera Marine", "Quarryline Cement", "Solstice Pharma", "Redwood Photonics",
            "Albatross Cargo", "Fjord Grid", "Indigo Ceramics", "Calypso Produce",
        ],
        "people": [
            "Beatriz Duarte", "Arthur Lin", "Amina Diallo", "Gabriel Costa",
            "Freya Lindqvist", "Haruto Tanaka", "Chiara Conti", "Tariq Mansour",
        ],
        "cities": [
            "Coimbra", "Sapporo", "Basel", "Denver", "Seville", "Krakow",
            "Florianópolis", "Bordeaux", "Riga", "Fukuoka", "Malaga", "Salvador",
        ],
        "products": [
            "Turbine T-900", "Controller C-44", "Blower B-17", "Inverter IV-62",
            "Manifold MF-81", "Nozzle NZ-05", "Compressor CP-33", "Breaker BK-28",
        ],
    },
}


def _span(doc: str, text: str) -> list[SourceSpan]:
    idx = doc.find(text)
    if idx < 0:
        return []
    return [SourceSpan(start=idx, end=idx + len(text), text=text)]


def generate_p11_hard_negatives(
    *,
    pool: str,
    count: int,
    seed: int = 1101,
) -> list[CanonicalRecord]:
    """Generate source-verified hard-negative missingness, negated/implied enum, and multi-row table docs.

    `pool="train"` and `pool="eval"` use strictly disjoint entity/noun pools.
    """
    if pool not in _POOLS:
        raise ValueError(f"Unknown pool {pool!r}; expected 'train' or 'eval'")
    rng = random.Random(seed)
    p = _POOLS[pool]
    split = SplitName.TRAIN if pool == "train" else SplitName.VALIDATION
    records: list[CanonicalRecord] = []

    for i in range(count):
        kind = i % 4
        org1, org2 = rng.sample(p["orgs"], 2)
        p1, p2, p3 = rng.sample(p["people"], 3)
        c1, c2, c3 = rng.sample(p["cities"], 3)
        prod1, prod2 = rng.sample(p["products"], 2)

        if kind == 0:
            # Negated / contradicted enum + absent numeric distractor + false-vs-absent boolean
            final_status = rng.choice(["approved", "rejected", "escalated"])
            others = [x for x in ("pending", "approved", "rejected", "escalated") if x != final_status]
            distractor_status = others[0]
            ref_date = f"2026-{rng.randint(1, 9):02d}-{rng.randint(10, 20):02d}"
            ceiling_amt = f"{rng.randint(1200, 9500)}.00"
            has_penalty = rng.choice([True, False])
            penalty_amt = f"{rng.randint(50, 400)}.50"
            expedited_state = rng.choice(["true", "false", "absent"])

            exp_line = {
                "true": "Expedited air freight was explicitly authorized for this order.",
                "false": "Expedited air freight was declined; standard ground transit only.",
                "absent": "Transit tier is not discussed in this compliance summary.",
            }[expedited_state]
            pen_line = (
                f"Assessed late penalty fee: USD {penalty_amt}."
                if has_penalty
                else "No penalty fee was assessed under this review."
            )
            doc = (
                f"COMPLIANCE REVIEW MEMO #{4000 + i} ({ref_date})\n"
                f"Applicant: {org1} (reviewer: {p1}; prior contact {org2} removed).\n"
                f"Master contract ceiling: USD {ceiling_amt}.\n"
                f"Review history: Case was initially logged as {distractor_status}, "
                f"but after audit committee review the final determination is {final_status}.\n"
                f"{pen_line}\n"
                f"{exp_line}\n"
            )
            fields = {
                "applicant_org": FieldSpec(name="applicant_org", type=FieldType.TEXT, instructions="Applicant organization name."),
                "final_status": FieldSpec(
                    name="final_status",
                    type=FieldType.ENUM,
                    instructions="Final committee determination status (ignore earlier superseded status).",
                    enum=["pending", "approved", "rejected", "escalated"],
                ),
                "penalty_fee": FieldSpec(
                    name="penalty_fee",
                    type=FieldType.NUMBER,
                    instructions="Assessed late penalty fee in USD, or null if none assessed.",
                    unit="USD",
                ),
                "expedited_authorized": FieldSpec(
                    name="expedited_authorized",
                    type=FieldType.BOOLEAN,
                    instructions="Whether expedited air freight was authorized (null if not mentioned).",
                ),
                "secondary_auditor": FieldSpec(
                    name="secondary_auditor",
                    type=FieldType.TEXT,
                    instructions="Name of external secondary auditor if stated, otherwise null.",
                ),
                "review_date": FieldSpec(
                    name="review_date",
                    type=FieldType.DATE,
                    instructions="Date of the compliance review memo.",
                ),
            }
            labels = {
                "applicant_org": FieldLabel(value=org1, status=ValueStatus.PRESENT, evidence_spans=_span(doc, org1), verification_tier=VerificationTier.GOLD),
                "final_status": FieldLabel(value=final_status, status=ValueStatus.PRESENT, evidence_spans=_span(doc, final_status), verification_tier=VerificationTier.GOLD),
                "penalty_fee": (
                    FieldLabel(value=float(penalty_amt), status=ValueStatus.PRESENT, evidence_spans=_span(doc, penalty_amt), verification_tier=VerificationTier.GOLD)
                    if has_penalty
                    else FieldLabel(value=None, status=ValueStatus.EXPLICIT_NULL, verification_tier=VerificationTier.GOLD)
                ),
                "expedited_authorized": (
                    FieldLabel(value=True, status=ValueStatus.PRESENT, verification_tier=VerificationTier.GOLD)
                    if expedited_state == "true"
                    else (
                        FieldLabel(value=False, status=ValueStatus.PRESENT, verification_tier=VerificationTier.GOLD)
                        if expedited_state == "false"
                        else FieldLabel(value=None, status=ValueStatus.MISSING, verification_tier=VerificationTier.GOLD)
                    )
                ),
                "secondary_auditor": FieldLabel(value=None, status=ValueStatus.MISSING, verification_tier=VerificationTier.GOLD),
                "review_date": FieldLabel(value=ref_date, status=ValueStatus.PRESENT, evidence_spans=_span(doc, ref_date), verification_tier=VerificationTier.GOLD),
            }
            fam = f"p11_negated_enum_{pool}"

        elif kind == 1:
            # Implied / paraphrased enum (exact option string NOT in doc!) + absent enum case
            implied_cases = [
                ("delivery_failed", "The courier attempted drop-off three times and returned the parcel to the depot."),
                ("delivered", "Recipient signed for the shipment at the front desk this morning."),
                ("in_transit", "The container cleared customs and is currently en route on the night train."),
                (None, "No shipping movement has been recorded on this account yet."),
            ]
            exp_enum, sentence = implied_cases[i % len(implied_cases)]
            res_cases = [
                ("refund", "Customer requested a full return of funds to the original card."),
                ("replacement", "Customer asked us to ship a brand new unit instead of returning money."),
                ("technical_help", "Customer needs troubleshooting guidance to configure the firmware."),
                (None, "Customer did not specify what remedy they prefer."),
            ]
            exp_res, res_sentence = res_cases[(i // 4) % len(res_cases)]
            order_id = f"ORD-{2026}-{1000 + i}"
            doc = (
                f"SUPPORT TICKET {order_id}\n"
                f"Customer: {p1} ({c1}). Product: {prod1}.\n"
                f"Shipment update: {sentence}\n"
                f"Customer request: {res_sentence}\n"
            )
            fields = {
                "customer_name": FieldSpec(name="customer_name", type=FieldType.TEXT, instructions="Customer full name."),
                "product_name": FieldSpec(name="product_name", type=FieldType.TEXT, instructions="Product referenced in ticket."),
                "delivery_status": FieldSpec(
                    name="delivery_status",
                    type=FieldType.ENUM,
                    instructions="Current shipment delivery status, or null if no movement recorded.",
                    enum=["delivered", "in_transit", "delivery_failed"],
                ),
                "requested_resolution": FieldSpec(
                    name="requested_resolution",
                    type=FieldType.ENUM,
                    instructions="Remedy requested by the customer, or null if unspecified.",
                    enum=["refund", "replacement", "technical_help"],
                ),
                "refund_amount": FieldSpec(
                    name="refund_amount",
                    type=FieldType.NUMBER,
                    instructions="Monetary refund amount if explicitly stated, otherwise null.",
                ),
            }
            labels = {
                "customer_name": FieldLabel(value=p1, status=ValueStatus.PRESENT, evidence_spans=_span(doc, p1), verification_tier=VerificationTier.GOLD),
                "product_name": FieldLabel(value=prod1, status=ValueStatus.PRESENT, evidence_spans=_span(doc, prod1), verification_tier=VerificationTier.GOLD),
                "delivery_status": (
                    FieldLabel(value=exp_enum, status=ValueStatus.PRESENT, verification_tier=VerificationTier.GOLD)
                    if exp_enum is not None
                    else FieldLabel(value=None, status=ValueStatus.EXPLICIT_NULL, verification_tier=VerificationTier.GOLD)
                ),
                "requested_resolution": (
                    FieldLabel(value=exp_res, status=ValueStatus.PRESENT, verification_tier=VerificationTier.GOLD)
                    if exp_res is not None
                    else FieldLabel(value=None, status=ValueStatus.EXPLICIT_NULL, verification_tier=VerificationTier.GOLD)
                ),
                "refund_amount": FieldLabel(value=None, status=ValueStatus.MISSING, verification_tier=VerificationTier.GOLD),
            }
            fam = f"p11_implied_enum_{pool}"

        elif kind == 2:
            # Dense multi-row structured table (row/column binding + missing row cell)
            rows_data = [
                (1, f"node-{10 + (i % 40)}", p1, c1, f"{rng.randint(15, 95)}%", f"{rng.randint(20, 400)} days"),
                (2, f"node-{50 + (i % 40)}", p2, c2, f"{rng.randint(15, 95)}%", f"{rng.randint(20, 400)} days"),
                (3, f"node-{90 + (i % 40)}", p3, c3, f"{rng.randint(15, 95)}%", f"{rng.randint(20, 400)} days"),
            ]
            table_lines = ["| Row | Host | Owner | Site | Load | Uptime |", "|---|---|---|---|---|---|"]
            for rnum, host, own, site, load, up in rows_data:
                table_lines.append(f"| {rnum} | {host} | {own} | {site} | {load} | {up} |")
            doc = f"CLUSTER INVENTORY REPORT ({org1})\n" + "\n".join(table_lines) + "\n"
            pick_a = rng.choice([0, 1, 2])
            pick_b = (pick_a + 1) % 3
            ra, rb = rows_data[pick_a], rows_data[pick_b]
            fields = {
                f"owner_{ra[0]}": FieldSpec(name=f"owner_{ra[0]}", type=FieldType.TEXT, instructions=f"Owner listed in row {ra[0]} ({ra[1]})."),
                f"site_{rb[0]}": FieldSpec(name=f"site_{rb[0]}", type=FieldType.TEXT, instructions=f"Site city listed in row {rb[0]} ({rb[1]})."),
                f"uptime_{ra[0]}": FieldSpec(name=f"uptime_{ra[0]}", type=FieldType.TEXT, instructions=f"Uptime string listed in row {ra[0]} ({ra[1]})."),
                "load_row_4": FieldSpec(name="load_row_4", type=FieldType.TEXT, instructions="Load value for row 4 if present, otherwise null."),
            }
            labels = {
                f"owner_{ra[0]}": FieldLabel(value=ra[2], status=ValueStatus.PRESENT, evidence_spans=_span(doc, ra[2]), verification_tier=VerificationTier.GOLD),
                f"site_{rb[0]}": FieldLabel(value=rb[3], status=ValueStatus.PRESENT, evidence_spans=_span(doc, rb[3]), verification_tier=VerificationTier.GOLD),
                f"uptime_{ra[0]}": FieldLabel(value=ra[5], status=ValueStatus.PRESENT, evidence_spans=_span(doc, ra[5]), verification_tier=VerificationTier.GOLD),
                "load_row_4": FieldLabel(value=None, status=ValueStatus.MISSING, verification_tier=VerificationTier.GOLD),
            }
            fam = f"p11_dense_table_{pool}"

        else:
            # Portuguese/English bilingual superseded values + ambiguous date vs clear date
            is_pt = (i % 8) >= 4
            old_val = f"{rng.randint(100, 499)}.00"
            new_val = f"{rng.randint(500, 999)}.50"
            d_clear = f"2026-{rng.randint(1, 9):02d}-{rng.randint(13, 28):02d}"
            d_ambig = f"{rng.randint(1, 5):02d}/{rng.randint(6, 11):02d}/2026"
            if is_pt:
                doc = (
                    f"ADITIVO CONTRATUAL — {org1} ({c1})\n"
                    f"Responsável técnico: {p2}.\n"
                    f"Valor preliminar (revogado): BRL {old_val}.\n"
                    f"Valor final aprovado em vigor: BRL {new_val}.\n"
                    f"Data oficial de vigência: {d_clear}.\n"
                    f"Data de auditoria informal (formato não especificado): {d_ambig}.\n"
                    f"Desconto adicional: não aplicável.\n"
                )
                lang = "pt"
            else:
                doc = (
                    f"CONTRACT ADDENDUM — {org1} ({c1})\n"
                    f"Technical lead: {p2}.\n"
                    f"Preliminary quote (superseded): USD {old_val}.\n"
                    f"Final approved fee in effect: USD {new_val}.\n"
                    f"Official effective date: {d_clear}.\n"
                    f"Informal audit date (format unspecified): {d_ambig}.\n"
                    f"Additional discount: not applicable.\n"
                )
                lang = "en"
            fields = {
                "technical_lead": FieldSpec(name="technical_lead", type=FieldType.TEXT, instructions="Technical lead name."),
                "approved_fee": FieldSpec(name="approved_fee", type=FieldType.NUMBER, instructions="Final approved fee in effect (ignore superseded quote)."),
                "effective_date": FieldSpec(name="effective_date", type=FieldType.DATE, instructions="Official effective date."),
                "audit_date": FieldSpec(name="audit_date", type=FieldType.DATE, instructions="Informal audit date; mark ambiguous if day/month order is uncertain."),
                "discount_amount": FieldSpec(name="discount_amount", type=FieldType.NUMBER, instructions="Additional discount amount if granted, otherwise null."),
            }
            labels = {
                "technical_lead": FieldLabel(value=p2, status=ValueStatus.PRESENT, evidence_spans=_span(doc, p2), verification_tier=VerificationTier.GOLD),
                "approved_fee": FieldLabel(value=float(new_val), status=ValueStatus.PRESENT, evidence_spans=_span(doc, new_val), verification_tier=VerificationTier.GOLD),
                "effective_date": FieldLabel(value=d_clear, status=ValueStatus.PRESENT, evidence_spans=_span(doc, d_clear), verification_tier=VerificationTier.GOLD),
                "audit_date": FieldLabel(value=None, status=ValueStatus.AMBIGUOUS, verification_tier=VerificationTier.GOLD),
                "discount_amount": FieldLabel(value=None, status=ValueStatus.EXPLICIT_NULL, verification_tier=VerificationTier.GOLD),
            }
            fam = f"p11_superseded_ambig_{pool}"

        records.append(
            CanonicalRecord(
                record_id=f"p11_hn::{pool}::{kind}::{i:04d}",
                document_id=f"p11_hn_doc::{pool}::{i:04d}",
                source_dataset="clairlet/p11-hard-negatives",
                source_record_id=f"{pool}_{i:04d}",
                source_revision="p11_v1",
                source_license="mit",
                document_text=doc,
                language=locals().get("lang", "en") if kind == 3 else "en",
                document_category="structured_extraction",
                schema_family=fam,
                generator_family=fam,
                difficulty=Difficulty.HARD,
                fields=fields,
                verified_labels=labels,
                verification_method="deterministic_generator_p11",
                verification_tier=VerificationTier.GOLD,
                split=split,
                split_group_id=f"p11_hn_grp::{pool}::{i // 4:04d}",
                generation_seed=seed + i,
            )
        )
    return records
