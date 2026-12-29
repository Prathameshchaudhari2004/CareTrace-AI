"""Deterministic contradiction detection across retrieved healthcare documents.

Distinguishes:
- `contradiction`: conflicting values for the SAME test + SAME date, conflicting
  policy windows for the SAME administrative topic, or conflicting discharge dates
  for the SAME patient record.
- `change_over_time`: different values for the SAME test on DIFFERENT dates (normal
  clinical/serial trend — NOT reported as a contradiction!).

Never invents a resolution between conflicting sources.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass

from app.generation.extraction import StructuredDocumentExtraction


@dataclass(frozen=True)
class EvidenceConflict:
    conflict_type: str  # lab_value_same_date | policy_requirement | discharge_date
    key: str
    description: str
    sources: list[dict]
    clarification_prompt: str


@dataclass(frozen=True)
class TemporalChange:
    analyte: str
    observations: list[dict]


@dataclass(frozen=True)
class ConflictAnalysisResult:
    conflicts: list[EvidenceConflict]
    temporal_changes: list[TemporalChange]
    has_contradiction: bool
    limitations: str = (
        "Rule-based conflict detection covers structured lab analytes (same date), "
        "explicit numeric administrative policy windows, and discharge dates. "
        "Free-text semantic contradictions outside these patterns may not be detected."
    )

    def to_dict(self) -> dict:
        return asdict(self)


def detect_conflicts(extractions: list[StructuredDocumentExtraction]) -> ConflictAnalysisResult:
    conflicts: list[EvidenceConflict] = []
    temporal_changes: list[TemporalChange] = []

    # 1. Lab values: group by analyte; distinguish same-date contradiction vs cross-date trend
    by_analyte: dict[str, list[dict]] = defaultdict(list)
    for ex in extractions:
        for lab in ex.labs:
            by_analyte[lab.analyte.lower()].append({
                "analyte": lab.analyte,
                "value": lab.value,
                "unit": lab.unit,
                "report_date": lab.report_date,
                "document_id": ex.document_id,
                "document_name": ex.document_name,
                "page_number": lab.provenance.page_number,
                "raw_span": lab.provenance.raw_span,
            })

    for analyte_key, obs in by_analyte.items():
        if len(obs) < 2:
            continue
        by_date: dict[str | None, list[dict]] = defaultdict(list)
        for o in obs:
            by_date[o["report_date"]].append(o)

        for dt, same_date_obs in by_date.items():
            distinct_vals = {(o["value"], o["unit"]) for o in same_date_obs}
            if dt is not None and len(distinct_vals) > 1:
                summary = "; ".join(
                    f"{o['document_name']} (p.{o['page_number']}): {o['value']} {o['unit'] or ''}".strip()
                    for o in same_date_obs
                )
                conflicts.append(
                    EvidenceConflict(
                        conflict_type="lab_value_same_date",
                        key=f"{analyte_key}@{dt}",
                        description=f"Conflicting reported values for {same_date_obs[0]['analyte']} on {dt}: {summary}.",
                        sources=same_date_obs,
                        clarification_prompt=(
                            f"Two sources report different values for {same_date_obs[0]['analyte']} on {dt}. "
                            "Which document or addendum should be treated as authoritative?"
                        ),
                    )
                )

        # Cross-date observations with varying values -> record explicitly as change over time!
        dated_obs = sorted((o for o in obs if o["report_date"]), key=lambda x: x["report_date"])
        distinct_dates = {o["report_date"] for o in dated_obs}
        distinct_vals_all = {(o["value"], o["unit"]) for o in dated_obs}
        if len(distinct_dates) > 1 and len(distinct_vals_all) > 1:
            temporal_changes.append(
                TemporalChange(analyte=dated_obs[0]["analyte"], observations=dated_obs)
            )

    # 2. Policy administrative requirements: same topic, conflicting numeric window
    by_topic: dict[str, list[dict]] = defaultdict(list)
    for ex in extractions:
        for pr in ex.policy_requirements:
            by_topic[pr.topic].append({
                "topic": pr.topic,
                "value": pr.requirement_value,
                "unit": pr.requirement_unit,
                "policy_code": pr.policy_code,
                "version": pr.version,
                "effective_date": pr.effective_date,
                "document_id": ex.document_id,
                "document_name": ex.document_name,
                "page_number": pr.provenance.page_number,
                "raw_span": pr.provenance.raw_span,
            })

    for topic, items in by_topic.items():
        distinct = {(it["value"], it["unit"]) for it in items}
        if len(distinct) > 1:
            detail = "; ".join(
                f"{it['document_name']} (p.{it['page_number']}, v={it['version'] or 'unversioned'}, date={it['effective_date'] or 'unknown'}): {it['value']} {it['unit']}"
                for it in items
            )
            conflicts.append(
                EvidenceConflict(
                    conflict_type="policy_requirement",
                    key=topic,
                    description=f"Conflicting policy requirements for '{topic.replace('_', ' ')}': {detail}.",
                    sources=items,
                    clarification_prompt=(
                        f"Multiple policy versions state different '{topic.replace('_', ' ')}' values. "
                        "Specify the effective date or policy code you want to apply."
                    ),
                )
            )

    # 3. Discharge dates across documents in same retrieval scope
    discharge_entries = [
        {
            "discharge_date": ex.discharge_date,
            "document_id": ex.document_id,
            "document_name": ex.document_name,
            "page_number": 1,
        }
        for ex in extractions
        if ex.discharge_date is not None
    ]
    if len({d["discharge_date"] for d in discharge_entries}) > 1:
        detail = "; ".join(f"{d['document_name']}: {d['discharge_date']}" for d in discharge_entries)
        conflicts.append(
            EvidenceConflict(
                conflict_type="discharge_date",
                key="discharge_date",
                description=f"Conflicting discharge dates found across documents: {detail}.",
                sources=discharge_entries,
                clarification_prompt="Which discharge date/document version corresponds to the encounter you are asking about?",
            )
        )

    return ConflictAnalysisResult(
        conflicts=conflicts,
        temporal_changes=temporal_changes,
        has_contradiction=len(conflicts) > 0,
    )
