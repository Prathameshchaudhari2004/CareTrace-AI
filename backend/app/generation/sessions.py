"""Session-based conversational memory with strict scope isolation and expiration."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.entities import RagSession, RagSessionMessage

DEFAULT_SESSION_TTL_MINUTES = 120
DEFAULT_MAX_HISTORY_MESSAGES = 10

_PRONOUN_FOLLOWUP_RE = re.compile(
    r"\b(their|they|them|those|these|it|its|that report|this report|same document|the same|also|what about)\b",
    re.IGNORECASE,
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _ensure_aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def create_session(
    db: Session,
    collection_id: str | None = None,
    patient_scope: str | None = None,
    owner_scope: str = "local_user",
    ttl_minutes: int = DEFAULT_SESSION_TTL_MINUTES,
) -> RagSession:
    now = _utcnow()
    sess = RagSession(
        session_id=f"sess_{uuid.uuid4().hex[:16]}",
        collection_id=collection_id,
        patient_scope=patient_scope,
        owner_scope=owner_scope,
        created_at=now,
        updated_at=now,
        expires_at=now + timedelta(minutes=max(1, ttl_minutes)),
    )
    db.add(sess)
    db.commit()
    db.refresh(sess)
    return sess


def get_authorized_session(
    db: Session,
    session_id: str,
    owner_scope: str = "local_user",
    collection_id: str | None = None,
    patient_scope: str | None = None,
    clear_on_scope_change: bool = False,
) -> tuple[RagSession | None, str | None]:
    """Return (session, error_code) where error_code in {'not_found','expired','access_denied'}."""
    sess = db.get(RagSession, session_id)
    if sess is None:
        return None, "not_found"
    if sess.owner_scope != owner_scope:
        return None, "access_denied"
    if _ensure_aware(sess.expires_at) < _utcnow():
        return None, "expired"

    scope_mismatch = (
        (collection_id is not None and sess.collection_id is not None and sess.collection_id != collection_id)
        or (patient_scope is not None and sess.patient_scope is not None and sess.patient_scope != patient_scope)
    )
    if scope_mismatch:
        if clear_on_scope_change:
            reset_session_history(db, session_id, owner_scope=owner_scope)
            sess.collection_id = collection_id
            sess.patient_scope = patient_scope
            sess.updated_at = _utcnow()
            db.commit()
            db.refresh(sess)
        else:
            return None, "access_denied"
    return sess, None


def get_recent_messages(
    db: Session,
    session_id: str,
    max_messages: int = DEFAULT_MAX_HISTORY_MESSAGES,
) -> list[RagSessionMessage]:
    rows = db.execute(
        select(RagSessionMessage)
        .where(RagSessionMessage.session_id == session_id)
        .order_by(RagSessionMessage.id.desc())
        .limit(max_messages)
    ).scalars().all()
    return list(reversed(rows))


def append_message(
    db: Session,
    session_id: str,
    role: str,
    content: str,
    response_state: str | None = None,
    referenced_doc_ids: list[str] | None = None,
    extracted_entities: list[str] | None = None,
) -> RagSessionMessage:
    msg = RagSessionMessage(
        session_id=session_id,
        role=role,
        content=content,
        response_state=response_state,
        referenced_doc_ids_json=json.dumps(referenced_doc_ids or []),
        extracted_entities_json=json.dumps(extracted_entities or []),
    )
    db.add(msg)
    sess = db.get(RagSession, session_id)
    if sess is not None:
        sess.updated_at = _utcnow()
    db.commit()
    db.refresh(msg)
    return msg


def reset_session_history(db: Session, session_id: str, owner_scope: str = "local_user") -> bool:
    sess = db.get(RagSession, session_id)
    if sess is None or sess.owner_scope != owner_scope:
        return False
    db.query(RagSessionMessage).filter(RagSessionMessage.session_id == session_id).delete(synchronize_session="fetch")
    sess.updated_at = _utcnow()
    db.commit()
    return True


def delete_session(db: Session, session_id: str, owner_scope: str = "local_user") -> bool:
    sess = db.get(RagSession, session_id)
    if sess is None or sess.owner_scope != owner_scope:
        return False
    db.delete(sess)
    db.commit()
    return True


def resolve_followup_query(query: str, history: list[RagSessionMessage]) -> tuple[str, bool, str]:
    """Deterministically enrich pronoun/follow-up queries using recent session turn."""
    if not history or not _PRONOUN_FOLLOWUP_RE.search(query):
        return query, False, ""

    last_user = next((m for m in reversed(history) if m.role == "user"), None)
    last_asst = next((m for m in reversed(history) if m.role == "assistant"), None)
    context_bits: list[str] = []
    if last_user is not None:
        context_bits.append(last_user.content.strip())
    if last_asst is not None:
        entities = json.loads(last_asst.extracted_entities_json or "[]")
        if entities:
            context_bits.append(" ".join(entities[:8]))

    if not context_bits:
        return query, False, ""

    enriched = f"{query} | Prior context: {' ; '.join(context_bits)}"
    history_text = "\n".join(f"{m.role}: {m.content[:300]}" for m in history[-4:])
    return enriched, True, history_text
