"""Verified multilingual lexicons, locale formatters, and synthetic entity pools for Forge v2.

All languages (`en`, `pt`, `es`, `fr`, `de`) use deterministically constructed,
manually verified phrases, labels, units, and locale formatting conventions.
All entity names, organizations, codes, and IDs are strictly fictional (zero real PII).
"""

from __future__ import annotations

import datetime as dt
import random
from dataclasses import dataclass
from typing import Any

SUPPORTED_LANGUAGES: tuple[str, ...] = ("en", "pt", "es", "fr", "de")

LANGUAGE_WEIGHTS: dict[str, float] = {
    "en": 0.52,
    "pt": 0.14,
    "es": 0.12,
    "fr": 0.11,
    "de": 0.11,
}

# Verified full and abbreviated month names (1-indexed)
MONTH_NAMES: dict[str, tuple[str, ...]] = {
    "en": (
        "", "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ),
    "pt": (
        "", "janeiro", "fevereiro", "março", "abril", "maio", "junho",
        "julho", "agosto", "setembro", "outubro", "novembro", "dezembro",
    ),
    "es": (
        "", "enero", "febrero", "marzo", "abril", "mayo", "junio",
        "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
    ),
    "fr": (
        "", "janvier", "février", "mars", "avril", "mai", "juin",
        "juillet", "août", "septembre", "octobre", "novembre", "décembre",
    ),
    "de": (
        "", "Januar", "Februar", "März", "April", "Mai", "Juni",
        "Juli", "August", "September", "Oktober", "November", "Dezember",
    ),
}

MONTH_ABBR: dict[str, tuple[str, ...]] = {
    "en": ("", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"),
    "pt": ("", "jan.", "fev.", "mar.", "abr.", "mai.", "jun.", "jul.", "ago.", "set.", "out.", "nov.", "dez."),
    "es": ("", "ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"),
    "fr": ("", "janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."),
    "de": ("", "Jan.", "Feb.", "März", "Apr.", "Mai", "Juni", "Juli", "Aug.", "Sept.", "Okt.", "Nov.", "Dez."),
}

# Strictly fictional person names per language/region (zero real PII)
FICTIONAL_FIRST_NAMES: dict[str, tuple[str, ...]] = {
    "en": (
        "Rowan", "Tessa", "Caleb", "Maren", "Gideon", "Nadia", "Kieran", "Sloane",
        "Darius", "Linnea", "Callum", "Priya", "Malik", "Freya", "Owen", "Selene",
        "Corbin", "Amina", "Alden", "Keiko", "Declan", "Zara", "Tobias", "Naomi",
    ),
    "pt": (
        "Caio", "Beatriz", "Henrique", "Lívia", "Matheus", "Clarice", "Rafael", "Marina",
        "Tiago", "Helena", "Gustavo", "Camila", "Renato", "Isabela", "Bruno", "Letícia",
        "Fábio", "Natália", "Danilo", "Raquel", "Vitor", "Aline", "Sérgio", "Débora",
    ),
    "es": (
        "Mateo", "Lucía", "Alonso", "Valeria", "Diego", "Carmen", "Javier", "Sofía",
        "Esteban", "Paula", "Rodrigo", "Elena", "Ignacio", "Nuria", "Andrés", "Beatriz",
        "Sergio", "Claudia", "Marcos", "Irene", "Tomás", "Marta", "Héctor", "Rocío",
    ),
    "fr": (
        "Bastien", "Camille", "Mathieu", "Claire", "Julien", "Manon", "Romain", "Chloé",
        "Théo", "Audrey", "Sébastien", "Élise", "Nicolas", "Pauline", "Adrien", "Margaux",
        "Quentin", "Amélie", "Florian", "Céline", "Damien", "Lucie", "Maxime", "Noémie",
    ),
    "de": (
        "Lukas", "Hannah", "Felix", "Katrin", "Jonas", "Miriam", "Niklas", "Anja",
        "Moritz", "Sabine", "Tobias", "Klara", "Philipp", "Nadine", "Stefan", "Petra",
        "Dominik", "Svenja", "Bastian", "Heike", "Fabian", "Tanja", "Henrik", "Jana",
    ),
}

FICTIONAL_LAST_NAMES: dict[str, tuple[str, ...]] = {
    "en": (
        "Aldridge", "Bramwell", "Calloway", "Dunstan", "Ellington", "Fairfax", "Garrick", "Halstead",
        "Ironside", "Kensington", "Langford", "Mercer", "Northwood", "Oakhurst", "Pendleton", "Redmond",
        "Sinclair", "Thornton", "Vance", "Whitmore", "Ashford", "Bellingham", "Craven", "Delaney",
    ),
    "pt": (
        "Vasconcelos", "Taveira", "Bittencourt", "Albuquerque", "Nogueira", "Peixoto", "Pacheco", "Meireles",
        "Siqueira", "Mendonça", "Cavalcanti", "Azevedo", "Barreto", "Furtado", "Valente", "Queiroz",
        "Pimenta", "Resende", "Lacerda", "Coelho", "Pinheiro", "Macedo", "Brandão", "Carneiro",
    ),
    "es": (
        "Salgado", "Mendoza", "Valverde", "Carrasco", "Delgado", "Montoya", "Hidalgo", "Serrano",
        "Paredes", "Navarro", "Cifuentes", "Roldán", "Alvarado", "Benítez", "Castañeda", "Escobar",
        "Gallego", "Ibarra", "Lozano", "Márquez", "Naranjo", "Osorio", "Quintana", "Zamora",
    ),
    "fr": (
        "Delacroix", "Beaumont", "Chevalier", "Fontaine", "Gauthier", "Lemaire", "Marchand", "Perrot",
        "Roussel", "Vasseur", "Blanchard", "Caron", "Deschamps", "Fabre", "Girard", "Huet",
        "Lacroix", "Meunier", "Noël", "Perrin", "Renault", "Tessier", "Vallet", "Vidal",
    ),
    "de": (
        "Breitenbach", "Lindner", "Kästner", "Reinhardt", "Schaefer", "Böttcher", "Falkenberg", "Gruber",
        "Hartmann", "Jäger", "Köhler", "Lehmann", "Neumann", "Pfeiffer", "Richter", "Seidel",
        "Tiedemann", "Ullrich", "Vogel", "Weidner", "Ziegler", "Albrecht", "Brandt", "Dietrich",
    ),
}

FICTIONAL_ORG_PREFIXES: tuple[str, ...] = (
    "Nordvik", "Solara", "Veralis", "Kestrel", "Alvorada", "Brisa", "Helios", "Cinderbrook",
    "Meridian", "Orbis", "Caldera", "Trellis", "Veridian", "Aurelia", "Boreal", "Caspian",
    "Lumina", "Halcyon", "Stratos", "Cobalt", "Quarry", "Vanguard", "Saffron", "Opaline",
)

FICTIONAL_ORG_SECTORS: dict[str, tuple[str, ...]] = {
    "en": ("Logistics", "Telemetry", "BioSystems", "Freight", "Cloudworks", "Supply", "Energy", "Dynamics"),
    "pt": ("Logística", "Telemetria", "BioSistemas", "Cargas", "Soluções", "Suprimentos", "Energia", "Engenharia"),
    "es": ("Logística", "Telemetría", "BioSistemas", "Fletes", "Soluciones", "Suministros", "Energía", "Ingeniería"),
    "fr": ("Logistique", "Télémétrie", "BioSystèmes", "Fret", "Solutions", "Fournitures", "Énergie", "Ingénierie"),
    "de": ("Logistik", "Telemetrie", "BioSysteme", "Fracht", "Systeme", "Versorgung", "Energie", "Technik"),
}

ORG_LEGAL_SUFFIX: dict[str, tuple[str, ...]] = {
    "en": ("Corp.", "LLC", "Inc.", "Ltd."),
    "pt": ("Ltda.", "S.A.", "Comércio Ltda.", "Serviços S.A."),
    "es": ("S.L.", "S.A.", "S.A.U.", "Servicios S.L."),
    "fr": ("SAS", "SARL", "SA", "EURL"),
    "de": ("GmbH", "AG", "KG", "GmbH & Co. KG"),
}

FICTIONAL_HUBS: dict[str, tuple[str, ...]] = {
    "en": ("Northgate Hub", "Port Veridian", "Westfield Depot", "Cedar Annex", "Harbor Terminal B", "Ridgeway Plant"),
    "pt": ("Centro Atlântico", "Terminal Alvorada", "Galpão Sul 4", "Unidade Horizonte", "Polo Serra", "Porto Claro"),
    "es": ("Centro Levante", "Terminal Sierra", "Almacén Norte 3", "Planta Mirador", "Polo Bahía", "Puerto Sol"),
    "fr": ("Pôle Nord-Est", "Terminal Lumière", "Entrepôt Loire 2", "Site Belvédère", "Centre Azur", "Port Mistral"),
    "de": ("Standort Nordwerk", "Terminal Rheinblick", "Lager Süd 5", "Werk Bergfeld", "Zentrum Alster", "Hafen Ost"),
}

DEFAULT_CURRENCY_BY_LANG: dict[str, tuple[str, ...]] = {
    "en": ("USD", "GBP", "EUR", "CAD"),
    "pt": ("BRL", "EUR", "USD"),
    "es": ("EUR", "USD", "MXN"),
    "fr": ("EUR", "CHF", "CAD"),
    "de": ("EUR", "CHF", "USD"),
}

CURRENCY_SYMBOLS: dict[str, str] = {
    "USD": "$",
    "EUR": "€",
    "BRL": "R$",
    "GBP": "£",
    "CHF": "CHF ",
    "CAD": "CA$",
    "MXN": "MX$",
}

# Verified localized product catalog (item_key -> lang -> localized name)
PRODUCT_CATALOG: tuple[dict[str, str], ...] = (
    {
        "code": "TRM", "category": "electronics",
        "en": "Thermal Relay Module", "pt": "Módulo Relé Térmico",
        "es": "Módulo Relé Térmico", "fr": "Module Relais Thermique", "de": "Thermorelais-Modul",
    },
    {
        "code": "OFS", "category": "sensors",
        "en": "Optical Flow Sensor", "pt": "Sensor de Fluxo Óptico",
        "es": "Sensor de Flujo Óptico", "fr": "Capteur de Flux Optique", "de": "Optischer Durchflusssensor",
    },
    {
        "code": "CVK", "category": "industrial",
        "en": "Cryo Valve Kit", "pt": "Kit de Válvula Criogênica",
        "es": "Kit de Válvula Criogénica", "fr": "Kit de Vanne Cryogénique", "de": "Kryoventil-Satz",
    },
    {
        "code": "MBP", "category": "power",
        "en": "Modular Battery Pack", "pt": "Pacote de Bateria Modular",
        "es": "Paquete de Batería Modular", "fr": "Bloc Batterie Modulaire", "de": "Modulares Batteriepaket",
    },
    {
        "code": "PGS", "category": "mechanical",
        "en": "Precision Gasket Set", "pt": "Conjunto de Juntas de Precisão",
        "es": "Juego de Juntas de Precisión", "fr": "Jeu de Joints de Précision", "de": "Präzisionsdichtungssatz",
    },
    {
        "code": "ACD", "category": "acoustics",
        "en": "Acoustic Dampener Unit", "pt": "Unidade Amortecedora Acústica",
        "es": "Unidad Amortiguadora Acústica", "fr": "Unité d'Amortissement Acoustique", "de": "Akustikdämpfer-Einheit",
    },
    {
        "code": "FPA", "category": "networking",
        "en": "Fiber Patch Assembly", "pt": "Conjunto de Fibra Óptica",
        "es": "Ensamble de Fibra Óptica", "fr": "Cordon Fibre Optique", "de": "Glasfaser-Patchbaugruppe",
    },
    {
        "code": "CFC", "category": "filtration",
        "en": "Carbon Filter Cartridge", "pt": "Cartucho de Filtro de Carbono",
        "es": "Cartucho de Filtro de Carbón", "fr": "Cartouche Filtrante Carbone", "de": "Aktivkohle-Filterkartusche",
    },
    {
        "code": "HYL", "category": "hydraulics",
        "en": "Hydraulic Coupler Assembly", "pt": "Acoplador Hidráulico",
        "es": "Acoplador Hidráulico", "fr": "Coupleur Hydraulique", "de": "Hydraulikkupplung",
    },
    {
        "code": "DLM", "category": "telemetry",
        "en": "Diagnostic Logger Module", "pt": "Módulo Registrador de Diagnóstico",
        "es": "Módulo Registrador de Diagnóstico", "fr": "Module Enregistreur de Diagnostic", "de": "Diagnose-Datenlogger",
    },
)

ROLE_LABELS: dict[str, dict[str, str]] = {
    "requester": {
        "en": "Requester", "pt": "Solicitante", "es": "Solicitante", "fr": "Demandeur", "de": "Antragsteller",
    },
    "approver": {
        "en": "Approving Officer", "pt": "Diretor Aprovador", "es": "Director Aprobador",
        "fr": "Responsable d'Approbation", "de": "Freigabeberechtigter",
    },
    "auditor": {
        "en": "Lead Auditor", "pt": "Auditor Líder", "es": "Auditor Principal",
        "fr": "Auditeur Principal", "de": "Leitender Prüfer",
    },
    "vendor_rep": {
        "en": "Vendor Representative", "pt": "Representante do Fornecedor", "es": "Representante del Proveedor",
        "fr": "Représentant Fournisseur", "de": "Lieferantenvertreter",
    },
    "coordinator": {
        "en": "Operations Coordinator", "pt": "Coordenador Operacional", "es": "Coordinador de Operaciones",
        "fr": "Coordinateur des Opérations", "de": "Betriebskoordinator",
    },
    "witness": {
        "en": "Compliance Witness", "pt": "Testemunha de Conformidade", "es": "Testigo de Cumplimiento",
        "fr": "Témoin de Conformité", "de": "Prüfzeuge",
    },
    "clinician": {
        "en": "Attending Clinician", "pt": "Clínico Responsável", "es": "Médico Responsable",
        "fr": "Clinicien Référent", "de": "Behandelnder Arzt",
    },
    "traveler": {
        "en": "Primary Traveler", "pt": "Viajante Principal", "es": "Viajero Principal",
        "fr": "Voyageur Principal", "de": "Hauptreisender",
    },
}

# Verified localized genre titles & labels for all 18 document genres
GENRE_HEADERS: dict[str, dict[str, str]] = {
    "email": {
        "en": "INTERNAL CORRESPONDENCE", "pt": "CORRESPONDÊNCIA ELETRÔNICA",
        "es": "CORRESPONDENCIA ELECTRÓNICA", "fr": "COURRIER ÉLECTRONIQUE", "de": "E-MAIL-KORRESPONDENZ",
    },
    "receipt": {
        "en": "TRANSACTION RECEIPT", "pt": "RECIBO DE TRANSAÇÃO",
        "es": "RECIBO DE TRANSACCIÓN", "fr": "REÇU DE TRANSACTION", "de": "ZAHLUNGSBELEG",
    },
    "invoice": {
        "en": "COMMERCIAL INVOICE", "pt": "FATURA COMERCIAL",
        "es": "FACTURA COMERCIAL", "fr": "FACTURE COMMERCIALE", "de": "HANDELSRECHNUNG",
    },
    "purchase_order": {
        "en": "PURCHASE ORDER", "pt": "ORDEM DE COMPRA",
        "es": "ORDEN DE COMPRA", "fr": "BON DE COMMANDE", "de": "BESTELLAUFTRAG",
    },
    "booking_confirmation": {
        "en": "BOOKING CONFIRMATION", "pt": "CONFIRMAÇÃO DE RESERVA",
        "es": "CONFIRMACIÓN DE RESERVA", "fr": "CONFIRMATION DE RÉSERVATION", "de": "BUCHUNGSBESTÄTIGUNG",
    },
    "travel_itinerary": {
        "en": "TRAVEL ITINERARY", "pt": "ITINERÁRIO DE VIAGEM",
        "es": "ITINERARIO DE VIAJE", "fr": "ITINÉRAIRE DE VOYAGE", "de": "REISEPLAN",
    },
    "contract": {
        "en": "SERVICE AGREEMENT", "pt": "CONTRATO DE PRESTAÇÃO",
        "es": "CONTRATO DE SERVICIOS", "fr": "CONTRAT DE PRESTATION", "de": "DIENSTLEISTUNGSVERTRAG",
    },
    "administrative_document": {
        "en": "ADMINISTRATIVE FILING", "pt": "PROCESSO ADMINISTRATIVO",
        "es": "EXPEDIENTE ADMINISTRATIVO", "fr": "DOSSIER ADMINISTRATIF", "de": "VERWALTUNGSBESCHEID",
    },
    "technical_spec": {
        "en": "TECHNICAL SPECIFICATION", "pt": "ESPECIFICAÇÃO TÉCNICA",
        "es": "ESPECIFICACIÓN TÉCNICA", "fr": "SPÉCIFICATION TECHNIQUE", "de": "TECHNISCHE SPEZIFIKATION",
    },
    "medical_fictional_record": {
        "en": "SYNTHETIC CLINICAL RECORD", "pt": "REGISTRO CLÍNICO FICTÍCIO",
        "es": "REGISTRO CLÍNICO FICTICIO", "fr": "DOSSIER CLINIQUE FICTIF", "de": "FIKTIVE KLINIKAKTE",
    },
    "operational_report": {
        "en": "OPERATIONAL STATUS REPORT", "pt": "RELATÓRIO OPERACIONAL",
        "es": "INFORME OPERATIVO", "fr": "RAPPORT OPÉRATIONNEL", "de": "BETRIEBSBERICHT",
    },
    "support_conversation": {
        "en": "SUPPORT TICKET TRANSCRIPT", "pt": "TRANSCRIÇÃO DE SUPORTE",
        "es": "TRANSCRIPCIÓN DE SOPORTE", "fr": "TRANSCRIPTION DE SUPPORT", "de": "SUPPORT-PROTOKOLL",
    },
    "meeting_notes": {
        "en": "MEETING MINUTES", "pt": "ATA DE REUNIÃO",
        "es": "ACTA DE REUNIÓN", "fr": "COMPTE RENDU DE RÉUNION", "de": "SITZUNGSPROTOKOLL",
    },
    "incident_report": {
        "en": "INCIDENT REPORT", "pt": "RELATÓRIO DE INCIDENTE",
        "es": "INFORME DE INCIDENTE", "fr": "RAPPORT D'INCIDENT", "de": "VORFALLSBERICHT",
    },
    "financial_table": {
        "en": "FINANCIAL SCHEDULE", "pt": "QUADRO FINANCEIRO",
        "es": "CUADRO FINANCIERO", "fr": "TABLEAU FINANCIER", "de": "FINANZÜBERSICHT",
    },
    "inventory_record": {
        "en": "INVENTORY MANIFEST", "pt": "REGISTRO DE INVENTÁRIO",
        "es": "REGISTRO DE INVENTARIO", "fr": "INVENTAIRE DE STOCK", "de": "BESTANDSVERZEICHNIS",
    },
    "plain_prose": {
        "en": "NARRATIVE BRIEFING", "pt": "NOTA INFORMATIVA",
        "es": "NOTA INFORMATIVA", "fr": "NOTE DE SYNTHÈSE", "de": "SACHVERHALTSDARSTELLUNG",
    },
    "markdown_kv": {
        "en": "STRUCTURED RECORD", "pt": "REGISTRO ESTRUTURADO",
        "es": "REGISTRO ESTRUCTURADO", "fr": "FICHE STRUCTURÉE", "de": "STRUKTURIERTER DATENSATZ",
    },
}

SECTION_TITLES: dict[str, dict[str, str]] = {
    "header": {
        "en": "Document Overview", "pt": "Resumo do Documento", "es": "Resumen del Documento",
        "fr": "Aperçu du Document", "de": "Dokumentübersicht",
    },
    "parties": {
        "en": "Parties & Personnel", "pt": "Partes e Responsáveis", "es": "Partes y Responsables",
        "fr": "Parties et Intervenants", "de": "Beteiligte und Personal",
    },
    "timeline": {
        "en": "Schedule & Dates", "pt": "Cronograma e Datas", "es": "Calendario y Fechas",
        "fr": "Calendrier et Dates", "de": "Zeitplan und Termine",
    },
    "financials": {
        "en": "Financial Details", "pt": "Detalhes Financeiros", "es": "Detalles Financieros",
        "fr": "Détails Financiers", "de": "Finanzangaben",
    },
    "items": {
        "en": "Line Items & Inventory", "pt": "Itens e Inventário", "es": "Artículos e Inventario",
        "fr": "Articles et Inventaire", "de": "Positionen und Bestand",
    },
    "clauses": {
        "en": "Authorizations & Conditions", "pt": "Autorizações e Condições", "es": "Autorizaciones y Condiciones",
        "fr": "Autorisations et Conditions", "de": "Freigaben und Bedingungen",
    },
    "amendments": {
        "en": "Amendments & Superseding Notices", "pt": "Aditivos e Retificações",
        "es": "Enmiendas y Rectificaciones", "fr": "Avenants et Rectificatifs",
        "de": "Nachträge und Änderungsmitteilungen",
    },
    "metrics": {
        "en": "Measurements & SLA Windows", "pt": "Medições e Prazos de SLA",
        "es": "Mediciones y Ventanas SLA", "fr": "Mesures et Délais SLA",
        "de": "Messwerte und SLA-Fenster",
    },
    "notes": {
        "en": "Additional Notes & Audit Log", "pt": "Notas Adicionais e Auditoria",
        "es": "Notas Adicionales y Auditoría", "fr": "Notes Complémentaires et Audit",
        "de": "Zusätzliche Hinweise und Protokoll",
    },
}


@dataclass(frozen=True)
class LangPhrasePack:
    """Verified deterministic phrases for one language."""

    lang: str
    ref_date_label: str
    doc_id_label: str
    buyer_label: str
    vendor_label: str
    site_label: str
    superseded_tag: str
    superseding_tag: str
    precedence_rule: str
    yes_words: tuple[str, ...]
    no_words: tuple[str, ...]
    waived_phrases: tuple[str, ...]
    required_phrases: tuple[str, ...]
    unless_word: str
    except_word: str
    and_word: str
    explicit_null_phrases: tuple[str, ...]
    explicit_empty_phrases: tuple[str, ...]
    ambiguous_intro: str
    zero_note: str
    not_recorded_distractor: str
    greeting: str
    closing: str
    agent_label: str
    customer_label: str
    supervisor_label: str
    article_word: str
    attendees_label: str


LANG_PACKS: dict[str, LangPhrasePack] = {
    "en": LangPhrasePack(
        lang="en",
        ref_date_label="Reference Date",
        doc_id_label="Document Reference",
        buyer_label="Client Organization",
        vendor_label="Counterparty Organization",
        site_label="Assigned Site",
        superseded_tag="SUPERSEDED",
        superseding_tag="ACTIVE AMENDMENT",
        precedence_rule="Precedence Rule: Any signed amendment or revision notice supersedes earlier draft entries.",
        yes_words=("approved", "authorized", "confirmed", "granted"),
        no_words=("denied", "rejected", "revoked", "not authorized"),
        waived_phrases=("not required", "waived in full", "exempt from inspection", "explicitly excluded"),
        required_phrases=("mandatory", "strictly required", "must be completed", "obligatory"),
        unless_word="unless",
        except_word="except when",
        and_word="and",
        explicit_null_phrases=("N/A (explicitly marked null)", "None stated (explicitly null)", "Not applicable (null)"),
        explicit_empty_phrases=("[] (explicitly empty list)", "None — empty set recorded", "Empty (0 entries recorded)"),
        ambiguous_intro="Unresolved discrepancy without precedence order:",
        zero_note="explicitly zero",
        not_recorded_distractor="Adjacent department figures were logged separately for archival reference.",
        greeting="Hello team,",
        closing="Regards,",
        agent_label="Support Agent",
        customer_label="Account Contact",
        supervisor_label="Duty Supervisor",
        article_word="Section",
        attendees_label="Participants",
    ),
    "pt": LangPhrasePack(
        lang="pt",
        ref_date_label="Data de Referência",
        doc_id_label="Referência do Documento",
        buyer_label="Organização Contratante",
        vendor_label="Organização Contraparte",
        site_label="Unidade Designada",
        superseded_tag="REVOGADO",
        superseding_tag="ADITIVO VIGENTE",
        precedence_rule="Regra de Precedência: Qualquer aditivo assinado ou comunicado retificador prevalece sobre registros anteriores.",
        yes_words=("aprovado", "autorizado", "confirmado", "deferido"),
        no_words=("negado", "rejeitado", "revogado", "não autorizado"),
        waived_phrases=("não exigido", "dispensado integralmente", "isento de inspeção", "explicitamente excluído"),
        required_phrases=("obrigatório", "estritamente exigido", "deve ser cumprido", "mandatório"),
        unless_word="salvo se",
        except_word="exceto quando",
        and_word="e",
        explicit_null_phrases=("N/A (explicitamente nulo)", "Não aplicável (nulo)", "Sem valor atribuído (nulo)"),
        explicit_empty_phrases=("[] (lista explicitamente vazia)", "Nenhum — conjunto vazio registrado", "Vazio (0 itens registrados)"),
        ambiguous_intro="Divergência não resolvida sem regra de precedência:",
        zero_note="explicitamente zero",
        not_recorded_distractor="Valores de departamentos adjacentes foram arquivados apenas para referência histórica.",
        greeting="Prezados,",
        closing="Atenciosamente,",
        agent_label="Analista de Suporte",
        customer_label="Contato da Conta",
        supervisor_label="Supervisor de Plantão",
        article_word="Cláusula",
        attendees_label="Participantes",
    ),
    "es": LangPhrasePack(
        lang="es",
        ref_date_label="Fecha de Referencia",
        doc_id_label="Referencia del Documento",
        buyer_label="Organización Solicitante",
        vendor_label="Organización Contraparte",
        site_label="Sede Asignada",
        superseded_tag="ANULADO",
        superseding_tag="ENMIENDA VIGENTE",
        precedence_rule="Regla de Precedencia: Toda enmienda firmada o nota rectificativa prevalece sobre borradores previos.",
        yes_words=("aprobado", "autorizado", "confirmado", "concedido"),
        no_words=("denegado", "rechazado", "revocado", "no autorizado"),
        waived_phrases=("no requerido", "exento por completo", "dispensado de inspección", "explícitamente excluido"),
        required_phrases=("obligatorio", "estrictamente requerido", "debe completarse", "exigible"),
        unless_word="salvo que",
        except_word="excepto cuando",
        and_word="y",
        explicit_null_phrases=("N/A (explícitamente nulo)", "No aplicable (nulo)", "Sin valor asignado (nulo)"),
        explicit_empty_phrases=("[] (lista explícitamente vacía)", "Ninguno — conjunto vacío registrado", "Vacío (0 elementos registrados)"),
        ambiguous_intro="Discrepancia no resuelta sin orden de precedencia:",
        zero_note="explícitamente cero",
        not_recorded_distractor="Las cifras de departamentos adyacentes se archivaron únicamente como referencia.",
        greeting="Estimado equipo,",
        closing="Saludos cordiales,",
        agent_label="Agente de Soporte",
        customer_label="Contacto de Cuenta",
        supervisor_label="Supervisor de Turno",
        article_word="Cláusula",
        attendees_label="Asistentes",
    ),
    "fr": LangPhrasePack(
        lang="fr",
        ref_date_label="Date de Référence",
        doc_id_label="Référence du Document",
        buyer_label="Organisation Cliente",
        vendor_label="Organisation Partenaire",
        site_label="Site Assigné",
        superseded_tag="REMPLACÉ",
        superseding_tag="AVENANT EN VIGUEUR",
        precedence_rule="Règle de Priorité : Tout avenant signé ou avis rectificatif prévaut sur les mentions antérieures.",
        yes_words=("approuvé", "autorisé", "confirmé", "accordé"),
        no_words=("refusé", "rejeté", "révoqué", "non autorisé"),
        waived_phrases=("non requis", "entièrement dispensé", "exempté d'inspection", "explicitement exclu"),
        required_phrases=("obligatoire", "strictement requis", "doit être effectué", "exigé"),
        unless_word="sauf si",
        except_word="excepté lorsque",
        and_word="et",
        explicit_null_phrases=("S/O (explicitement nul)", "Non applicable (nul)", "Aucune valeur attribuée (nul)"),
        explicit_empty_phrases=("[] (liste explicitement vide)", "Aucun — ensemble vide enregistré", "Vide (0 entrées enregistrées)"),
        ambiguous_intro="Divergence non résolue sans règle de priorité :",
        zero_note="explicitement zéro",
        not_recorded_distractor="Les chiffres des services voisins ont été consignés uniquement à titre d'archive.",
        greeting="Bonjour à tous,",
        closing="Cordialement,",
        agent_label="Agent Support",
        customer_label="Contact Compte",
        supervisor_label="Superviseur de Permanence",
        article_word="Article",
        attendees_label="Participants",
    ),
    "de": LangPhrasePack(
        lang="de",
        ref_date_label="Referenzdatum",
        doc_id_label="Dokumentreferenz",
        buyer_label="Auftraggeber",
        vendor_label="Vertragspartner",
        site_label="Zugewiesener Standort",
        superseded_tag="ÜBERHOLT",
        superseding_tag="GÜLTIGER NACHTRAG",
        precedence_rule="Vorrangregel: Jeder unterzeichnete Nachtrag oder Berichtigungsbescheid ersetzt frühere Entwürfe.",
        yes_words=("genehmigt", "freigegeben", "bestätigt", "bewilligt"),
        no_words=("abgelehnt", "verweigert", "widerrufen", "nicht genehmigt"),
        waived_phrases=("nicht erforderlich", "vollständig erlassen", "von der Prüfung befreit", "ausdrücklich ausgeschlossen"),
        required_phrases=("verpflichtend", "zwingend erforderlich", "muss durchgeführt werden", "obligatorisch"),
        unless_word="sofern nicht",
        except_word="außer wenn",
        and_word="und",
        explicit_null_phrases=("k. A. (ausdrücklich null)", "Nicht zutreffend (null)", "Kein Wert festgelegt (null)"),
        explicit_empty_phrases=("[] (ausdrücklich leere Liste)", "Keine — leere Menge erfasst", "Leer (0 Einträge erfasst)"),
        ambiguous_intro="Ungeklärter Widerspruch ohne Vorrangregel:",
        zero_note="ausdrücklich null",
        not_recorded_distractor="Kennzahlen benachbarter Abteilungen wurden lediglich zu Archivzwecken protokolliert.",
        greeting="Guten Tag,",
        closing="Mit freundlichen Grüßen,",
        agent_label="Support-Mitarbeiter",
        customer_label="Kundenkontakt",
        supervisor_label="Schichtleiter",
        article_word="Abschnitt",
        attendees_label="Teilnehmer",
    ),
}

# Verified localized duration unit words (singular, plural)
DURATION_UNIT_WORDS: dict[str, dict[str, tuple[str, str]]] = {
    "en": {
        "years": ("year", "years"),
        "months": ("month", "months"),
        "weeks": ("week", "weeks"),
        "days": ("day", "days"),
        "hours": ("hour", "hours"),
        "minutes": ("minute", "minutes"),
        "seconds": ("second", "seconds"),
    },
    "pt": {
        "years": ("ano", "anos"),
        "months": ("mês", "meses"),
        "weeks": ("semana", "semanas"),
        "days": ("dia", "dias"),
        "hours": ("hora", "horas"),
        "minutes": ("minuto", "minutos"),
        "seconds": ("segundo", "segundos"),
    },
    "es": {
        "years": ("año", "años"),
        "months": ("mes", "meses"),
        "weeks": ("semana", "semanas"),
        "days": ("día", "días"),
        "hours": ("hora", "horas"),
        "minutes": ("minuto", "minutos"),
        "seconds": ("segundo", "segundos"),
    },
    "fr": {
        "years": ("an", "ans"),
        "months": ("mois", "mois"),
        "weeks": ("semaine", "semaines"),
        "days": ("jour", "jours"),
        "hours": ("heure", "heures"),
        "minutes": ("minute", "minutes"),
        "seconds": ("seconde", "secondes"),
    },
    "de": {
        "years": ("Jahr", "Jahre"),
        "months": ("Monat", "Monate"),
        "weeks": ("Woche", "Wochen"),
        "days": ("Tag", "Tage"),
        "hours": ("Stunde", "Stunden"),
        "minutes": ("Minute", "Minuten"),
        "seconds": ("Sekunde", "Sekunden"),
    },
}


def pick_language(rng: random.Random) -> str:
    """Deterministically sample a supported language according to `LANGUAGE_WEIGHTS`."""
    r = rng.random()
    acc = 0.0
    for lang in SUPPORTED_LANGUAGES:
        acc += LANGUAGE_WEIGHTS[lang]
        if r <= acc:
            return lang
    return "en"


def format_date_locale(d: dt.date, lang: str, style: int) -> str:
    """Format `d` deterministically in an unambiguous locale-authentic surface string."""
    m_full = MONTH_NAMES[lang][d.month]
    m_abbr = MONTH_ABBR[lang][d.month]
    mode = style % 5
    if mode == 0:
        return d.isoformat()
    if lang == "en":
        if mode == 1:
            return f"{m_full} {d.day}, {d.year}"
        if mode == 2:
            return f"{d.day} {m_full} {d.year}"
        if mode == 3:
            return f"{m_abbr} {d.day}, {d.year}"
        if d.day > 12:
            return f"{d.month:02d}/{d.day:02d}/{d.year} (MM/DD/YYYY)"
        return f"{m_full} {d.day:02d}, {d.year}"
    if lang == "pt":
        if mode == 1:
            return f"{d.day} de {m_full} de {d.year}"
        if mode == 2:
            return f"{d.day:02d} {m_abbr} {d.year}"
        if mode == 3 and d.day > 12:
            return f"{d.day:02d}/{d.month:02d}/{d.year}"
        if mode == 4:
            return f"{d.day:02d}/{d.month:02d}/{d.year} (DD/MM/AAAA)"
        return f"{d.day} de {m_full} de {d.year}"
    if lang == "es":
        if mode == 1:
            return f"{d.day} de {m_full} de {d.year}"
        if mode == 2:
            return f"{d.day:02d} {m_abbr} {d.year}"
        if mode == 3 and d.day > 12:
            return f"{d.day:02d}/{d.month:02d}/{d.year}"
        if mode == 4:
            return f"{d.day:02d}/{d.month:02d}/{d.year} (DD/MM/AAAA)"
        return f"{d.day} de {m_full} de {d.year}"
    if lang == "fr":
        if mode == 1:
            return f"{d.day} {m_full} {d.year}"
        if mode == 2:
            return f"{d.day:02d} {m_abbr} {d.year}"
        if mode == 3 and d.day > 12:
            return f"{d.day:02d}/{d.month:02d}/{d.year}"
        if mode == 4:
            return f"{d.day:02d}/{d.month:02d}/{d.year} (JJ/MM/AAAA)"
        return f"{d.day} {m_full} {d.year}"
    # German
    if mode == 1:
        return f"{d.day}. {m_full} {d.year}"
    if mode == 2:
        return f"{d.day}. {m_abbr} {d.year}"
    if mode == 3 and d.day > 12:
        return f"{d.day:02d}.{d.month:02d}.{d.year}"
    if mode == 4:
        return f"{d.day:02d}.{d.month:02d}.{d.year} (TT.MM.JJJJ)"
    return f"{d.day}. {m_full} {d.year}"


def format_time_locale(
    hour: int,
    minute: int,
    second: int | None,
    tz_offset: str | None,
    lang: str,
    style: int,
) -> tuple[str, str]:
    """Return `(surface_time, canonical_24h_iso_time)` deterministically."""
    sec_part = f":{second:02d}" if second is not None else ""
    tz_part = tz_offset or ""
    canonical = f"{hour:02d}:{minute:02d}{sec_part}{tz_part}"

    mode = style % 4
    if second is not None or tz_offset is not None:
        if mode == 0:
            return canonical, canonical
        if lang == "de" and tz_offset is None:
            return f"{hour:02d}:{minute:02d}{sec_part} Uhr", canonical
        if tz_offset is not None and mode == 2:
            return f"{hour:02d}:{minute:02d}{sec_part} UTC{tz_offset}", canonical
        return canonical, canonical

    if lang == "en" and mode in (1, 2):
        ampm = "AM" if hour < 12 else "PM"
        h12 = hour % 12
        if h12 == 0:
            h12 = 12
        return f"{h12}:{minute:02d} {ampm}", canonical
    if lang == "fr" and mode in (1, 2):
        return f"{hour:02d}h{minute:02d}", canonical
    if lang == "pt" and mode == 1:
        return f"{hour:02d}h{minute:02d}", canonical
    if lang == "de" and mode in (1, 2):
        return f"{hour:02d}:{minute:02d} Uhr", canonical
    if lang == "es" and mode == 1:
        return f"{hour:02d}:{minute:02d} h", canonical
    return canonical, canonical


def format_number_locale(
    val: int | float,
    lang: str,
    *,
    decimals: int | None = None,
    use_thousands: bool = True,
) -> str:
    """Format a finite number using locale-authentic decimal and thousands separators."""
    if isinstance(val, int) and (decimals is None or decimals == 0):
        raw = f"{val:,}" if use_thousands else str(val)
        if lang in ("pt", "es", "de"):
            return raw.replace(",", ".")
        if lang == "fr":
            return raw.replace(",", " ")
        return raw

    dec = 2 if decimals is None else decimals
    fmt = f"{float(val):,.{dec}f}" if use_thousands else f"{float(val):.{dec}f}"
    if lang == "en":
        return fmt
    if lang in ("pt", "es", "de"):
        # Swap `,` -> `.` and `.` -> `,`
        return fmt.replace(",", "_").replace(".", ",").replace("_", ".")
    # French: space thousands, comma decimal
    return fmt.replace(",", " ").replace(".", ",")


def format_currency_locale(
    val: float,
    currency: str,
    lang: str,
    style: int = 0,
) -> str:
    """Format a monetary amount with verified currency symbol/code and locale separators."""
    num_str = format_number_locale(val, lang, decimals=2, use_thousands=True)
    sym = CURRENCY_SYMBOLS.get(currency, f"{currency} ")
    mode = style % 3
    if mode == 0:
        return f"{currency} {num_str}"
    if mode == 1:
        if currency == "EUR" and lang in ("fr", "de", "es"):
            return f"{num_str} €"
        if sym.endswith(" "):
            return f"{sym}{num_str}"
        return f"{sym}{num_str}"
    return f"{num_str} {currency}"


def format_duration_locale(
    *,
    years: int = 0,
    months: int = 0,
    weeks: int = 0,
    days: int = 0,
    hours: int = 0,
    minutes: int = 0,
    seconds: int = 0,
    lang: str = "en",
    style: int = 0,
) -> tuple[str, str]:
    """Return `(surface_phrase, strict_iso8601_duration)` strictly obeying ISO 8601.

    Never mixes `W` with `Y/M/D/T`; exact zero renders to `"PT0S"`.
    """
    # Normalize strictly: weeks cannot combine with Y/M/D/T
    if weeks > 0 and any(v > 0 for v in (years, months, days, hours, minutes, seconds)):
        days += weeks * 7
        weeks = 0

    if all(v == 0 for v in (years, months, weeks, days, hours, minutes, seconds)):
        iso = "PT0S"
        zero_phrases = {
            "en": ("0 seconds (zero delay)", "0 minutes (no elapsed time)", "PT0S (zero)"),
            "pt": ("0 segundos (atraso zero)", "0 minutos (tempo decorrido zero)", "PT0S (zero)"),
            "es": ("0 segundos (retraso cero)", "0 minutos (tiempo transcurrido cero)", "PT0S (cero)"),
            "fr": ("0 seconde (délai nul)", "0 minute (aucun temps écoulé)", "PT0S (zéro)"),
            "de": ("0 Sekunden (keine Verzögerung)", "0 Minuten (Nullzeit)", "PT0S (Null)"),
        }
        return zero_phrases[lang][style % 3], iso

    if weeks > 0:
        iso = f"P{weeks}W"
    else:
        d_part = ""
        if years > 0:
            d_part += f"{years}Y"
        if months > 0:
            d_part += f"{months}M"
        if days > 0:
            d_part += f"{days}D"
        t_part = ""
        if hours > 0:
            t_part += f"{hours}H"
        if minutes > 0:
            t_part += f"{minutes}M"
        if seconds > 0:
            t_part += f"{seconds}S"
        iso = f"P{d_part}" + (f"T{t_part}" if t_part else "")

    if style % 4 == 3:
        return iso, iso

    unit_words = DURATION_UNIT_WORDS[lang]
    conn = LANG_PACKS[lang].and_word
    parts: list[str] = []
    for key, val in (
        ("years", years),
        ("months", months),
        ("weeks", weeks),
        ("days", days),
        ("hours", hours),
        ("minutes", minutes),
        ("seconds", seconds),
    ):
        if val > 0:
            word = unit_words[key][0] if val == 1 else unit_words[key][1]
            parts.append(f"{val} {word}")

    if len(parts) == 1:
        surface = parts[0]
    elif len(parts) == 2:
        surface = f"{parts[0]} {conn} {parts[1]}" if style % 2 == 0 else f"{parts[0]}, {parts[1]}"
    else:
        surface = ", ".join(parts[:-1]) + f" {conn} {parts[-1]}"
    return surface, iso


def random_fictional_name(rng: random.Random, lang: str, exclude: set[str] | None = None) -> str:
    """Sample a strictly fictional full name."""
    firsts = FICTIONAL_FIRST_NAMES[lang]
    lasts = FICTIONAL_LAST_NAMES[lang]
    for _ in range(25):
        candidate = f"{rng.choice(firsts)} {rng.choice(lasts)}"
        if not exclude or candidate not in exclude:
            return candidate
    return f"{rng.choice(firsts)} {rng.choice(lasts)}-{rng.randint(10, 99)}"


def random_fictional_org(rng: random.Random, lang: str, exclude: set[str] | None = None) -> str:
    """Sample a strictly fictional organization name."""
    sectors = FICTIONAL_ORG_SECTORS[lang]
    suffixes = ORG_LEGAL_SUFFIX[lang]
    for _ in range(25):
        candidate = f"{rng.choice(FICTIONAL_ORG_PREFIXES)} {rng.choice(sectors)} {rng.choice(suffixes)}"
        if not exclude or candidate not in exclude:
            return candidate
    return f"{rng.choice(FICTIONAL_ORG_PREFIXES)} {rng.choice(sectors)} {rng.randint(10, 99)} {rng.choice(suffixes)}"


def localize_product_name(item: dict[str, Any], lang: str) -> str:
    """Return verified localized product name."""
    return str(item.get(lang, item["en"]))
