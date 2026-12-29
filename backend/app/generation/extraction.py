"""Rule-grounded structured extraction for supported synthetic healthcare documents.

Design principles:
- Zero inference / zero hallucination: missing fields stay `None`.
- Every extracted field retains its verbatim `raw_span`, `document_id`,
  `document_name`, `page_number`, and character offsets.
- Strictly for information navigation & retrieval evaluation — never generates
  medical diagnoses, treatment recommendations, or dosing instructions.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

_ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_POLICY_CODE_RE = re.compile(r"\b(SYN-[A-Z]{2,5}-20\d{2}-\d{2}(?:-v\d+)?)\b")
_VERSION_RE = re.compile(r"\bVersion\s*[:#]?\s*([0-9]+(?:\.[0-9]+)?)\b", re.IGNORECASE)
_LAB_CSV_ROW_RE = re.compile(
    r"(?:collection_date:\s*(?P<date>20\d{2}-\d{2}-\d{2})\s*\|\s*)?"
    r"(?:panel:\s*(?P<panel>[^|\n]+?)\s*\|\s*)?"
    r"analyte:\s*(?P<analyte>[^|\n]+?)\s*\|\s*"
    r"result:\s*(?P<result>[^|\n]+?)\s*\|\s*"
    r"unit:\s*(?P<unit>[^|\n]+?)"
    r"(?:\s*\|\s*reference_range:\s*(?P<ref>[^|\n]+?))?"
    r"(?:\s*\|\s*flag:\s*(?P<flag>[A-Za-z]+))?(?=\n|$)",
    re.IGNORECASE,
)
_MED_LINE_RE = re.compile(
    r"^\s*\d+\.\s*(?P<name>[^-\n]+?)\s*[-–]\s*(?P<detail>[^\n]+)",
    re.MULTILINE,
)
_DOSAGE_RE = re.compile(r"\b(\d+(?:\.\d+)?\s*(?:mg|mcg|g|mL|units?|IU)(?:\s+(?:daily|twice daily|once daily|morning|evening|BID|QD|QHS))?)\b", re.IGNORECASE)
_REFERRING_RE = re.compile(r"Referring Service:\s*([^\n|]+)", re.IGNORECASE)
_TARGET_CLINIC_RE = re.compile(r"Target Clinic:\s*([^\n|]+)", re.IGNORECASE)
_REASON_REF_RE = re.compile(r"Reason for Referral[^:]*:\s*([^\n]+)", re.IGNORECASE)
_DAY_REQ_RE = re.compile(
    r"(?P<topic>prior authorization|appeals?|denied outpatient claims?|bridge supply|expedited review)[^.\n]{0,120}?(?P<qty>\d+)\s*(?P<unit>business days?|calendar days?|hours?|days?)",
    re.IGNORECASE,
)
_ADMISSION_RE = re.compile(r"Admission:\s*(20\d{2}-\d{2}-\d{2})", re.IGNORECASE)
_DISCHARGE_RE = re.compile(r"Discharge:\s*(20\d{2}-\d{2}-\d{2})", re.IGNORECASE)


@dataclass(frozen=True)
class ProvenanceSpan:
    document_id: str
    document_name: str
    page_number: int
    start_offset: int
    end_offset: int
    raw_span: str


@dataclass(frozen=True)
class ExtractedLabRecord:
    analyte: str
    value: str
    unit: str | None
    reference_range: str | None
    flag: str | None
    report_date: str | None
    panel: str | None
    provenance: ProvenanceSpan
    validation_warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ExtractedMedication:
    name: str
    documented_dosage: str | None
    documentation_note: str
    provenance: ProvenanceSpan


@dataclass(frozen=True)
class ExtractedPolicyRequirement:
    policy_code: str | None
    version: str | None
    topic: str
    requirement_value: int
    requirement_unit: str
    effective_date: str | None
    provenance: ProvenanceSpan


@dataclass
class StructuredDocumentExtraction:
    document_id: str
    document_name: str
    document_type: str
    report_dates: list[str] = field(default_factory=list)
    admission_date: str | None = None
    discharge_date: str | None = None
    policy_codes: list[str] = field(default_factory=list)
    policy_version: str | None = None
    labs: list[ExtractedLabRecord] = field(default_factory=list)
    medications: list[ExtractedMedication] = field(default_factory=list)
    referral_info: dict[str, str | None] = field(default_factory=dict)
    policy_requirements: list[ExtractedPolicyRequirement] = field(default_factory=list)
    limitations: list[str] = field(
        default_factory=lambda: [
            "Rule-based extraction supports only documented synthetic lab CSV rows, numbered medication lines, referral headers, and explicit numeric policy windows.",
            "Missing fields remain None; values are never inferred clinically.",
        ]
    )

    def to_dict(self) -> dict:
        return asdict(self)


def _validate_lab(value: str, unit: str | None) -> list[str]:
    warnings: list[str] = []
    try:
        float(value)
    except ValueError:
        warnings.append(f"Non-numeric lab value '{value}' preserved verbatim for manual review.")
    if not unit or not unit.strip():
        warnings.append("Measurement unit is missing from source document.")
    return warnings


def extract_from_pages(
    document_id: str,
    document_name: str,
    document_type: str,
    pages: list[tuple[int, str]],
) -> StructuredDocumentExtraction:
    """Extract structured facts strictly grounded in verbatim page text."""
    out = StructuredDocumentExtraction(
        document_id=document_id,
        document_name=document_name,
        document_type=document_type,
    )
    dates_seen: set[str] = set()
    codes_seen: set[str] = set()

    for page_num, text in pages:
        if not text:
            continue
        for dm in _ISO_DATE_RE.finditer(text):
            dates_seen.add(dm.group(1))
        for cm in _POLICY_CODE_RE.finditer(text):
            codes_seen.add(cm.group(1))
        if out.policy_version is None:
            vm = _VERSION_RE.search(text)
            if vm:
                out.policy_version = vm.group(1)
        if out.admission_date is None:
            am = _ADMISSION_RE.search(text)
            if am:
                out.admission_date = am.group(1)
        if out.discharge_date is None:
            dcm = _DISCHARGE_RE.search(text)
            if dcm:
                out.discharge_date = dcm.group(1)

        # Structured lab rows (from CSV extractor format)
        for lm in _LAB_CSV_ROW_RE.finditer(text):
            val = lm.group("result").strip()
            raw_unit = lm.group("unit").strip() if lm.group("unit") else ""
            unit = raw_unit if raw_unit else None
            out.labs.append(
                ExtractedLabRecord(
                    analyte=lm.group("analyte").strip(),
                    value=val,
                    unit=unit,
                    reference_range=lm.group("ref").strip() if lm.group("ref") else None,
                    flag=lm.group("flag").strip() if lm.group("flag") else None,
                    report_date=lm.group("date").strip() if lm.group("date") else None,
                    panel=lm.group("panel").strip() if lm.group("panel") else None,
                    provenance=ProvenanceSpan(
                        document_id=document_id,
                        document_name=document_name,
                        page_number=page_num,
                        start_offset=lm.start(),
                        end_offset=lm.end(),
                        raw_span=lm.group(0).strip(),
                    ),
                    validation_warnings=_validate_lab(val, unit),
                )
            )

        # Numbered medication summaries
        if document_type in {"prescription_summary", "medication_summary", "discharge_summary"}:
            for mm in _MED_LINE_RE.finditer(text):
                detail = mm.group("detail").strip()
                dose_match = _DOSAGE_RE.search(detail)
                # Avoid pulling follow-up instruction numbered lists as medications
                name = mm.group("name").strip()
                if any(kw in name.lower() for kw in ("medication", "template", "tablet", "capsule", "statin", "inhibitor", "diuretic")) or dose_match:
                    out.medications.append(
                        ExtractedMedication(
                            name=name,
                            documented_dosage=dose_match.group(1) if dose_match else None,
                            documentation_note=detail,
                            provenance=ProvenanceSpan(
                                document_id=document_id,
                                document_name=document_name,
                                page_number=page_num,
                                start_offset=mm.start(),
                                end_offset=mm.end(),
                                raw_span=mm.group(0).strip(),
                            ),
                        )
                    )

        # Referral headers
        if not out.referral_info:
            r1 = _REFERRING_RE.search(text)
            r2 = _TARGET_CLINIC_RE.search(text)
            r3 = _REASON_REF_RE.search(text)
            if r1 or r2 or r3:
                out.referral_info = {
                    "referring_service": r1.group(1).strip() if r1 else None,
                    "target_clinic": r2.group(1).strip() if r2 else None,
                    "reason": r3.group(1).strip() if r3 else None,
                }

        # Policy numeric administrative requirements
        eff_date = sorted(dates_seen)[0] if dates_seen else None
        pcode = sorted(codes_seen)[0] if codes_seen else None
        for pm in _DAY_REQ_RE.finditer(text):
            topic_norm = pm.group("topic").lower()
            if "appeal" in topic_norm or "denied" in topic_norm:
                topic_key = "appeal_window"
            elif "prior authorization" in topic_norm:
                topic_key = "prior_authorization_window"
            elif "expedited" in topic_norm:
                topic_key = "expedited_review_window"
            elif "bridge supply" in topic_norm:
                topic_key = "bridge_supply_window"
            else:
                topic_key = topic_norm
            out.policy_requirements.append(
                ExtractedPolicyRequirement(
                    policy_code=pcode,
                    version=out.policy_version,
                    topic=topic_key,
                    requirement_value=int(pm.group("qty")),
                    requirement_unit=re.sub(r"s$", "", pm.group("unit").lower()),
                    effective_date=eff_date,
                    provenance=ProvenanceSpan(
                        document_id=document_id,
                        document_name=document_name,
                        page_number=page_num,
                        start_offset=pm.start(),
                        end_offset=pm.end(),
                        raw_span=pm.group(0).strip(),
                    ),
                )
            )

    out.report_dates = sorted(dates_seen)
    out.policy_codes = sorted(codes_seen)
    return out
