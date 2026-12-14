from datetime import datetime, timezone

from sqlalchemy import BigInteger, DateTime, Index, String, Text, delete, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from api.db import SessionLocal, engine

DEFAULT_TITLE = "新会话"
PLACEHOLDER_TITLES = {DEFAULT_TITLE, "新分析"}
TITLE_LIMIT = 20


class Base(DeclarativeBase):
    pass


class AnalysisSessionRow(Base):
    __tablename__ = "product_analysis_session"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False, default=DEFAULT_TITLE)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)

    __table_args__ = (Index("idx_product_analysis_session_updated_at", "updated_at"),)


class AnalysisMessageRow(Base):
    __tablename__ = "product_analysis_message"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)

    __table_args__ = (Index("idx_product_analysis_message_session_id", "session_id"),)


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def ensure_product_analysis_tables() -> None:
    Base.metadata.create_all(engine)


def clean_messages(messages: list | None) -> list[dict[str, str]]:
    cleaned = []
    for item in messages or []:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str):
            continue
        text = content.strip()
        if not text:
            continue
        cleaned.append({"role": role, "content": text})
    return cleaned


def _title_from_messages(messages: list[dict[str, str]]) -> str | None:
    for item in messages:
        if item["role"] != "user":
            continue
        text = item["content"].replace("\n", " ").strip()
        if text:
            return text[:TITLE_LIMIT]
    return None


def _resolve_title(title: str | None, messages: list[dict[str, str]]) -> str:
    if isinstance(title, str) and title.strip():
        return title.strip()[:255]
    return _title_from_messages(messages) or DEFAULT_TITLE


def _public_message(row: AnalysisMessageRow) -> dict:
    return {
        "id": row.id,
        "role": row.role,
        "content": row.content,
        "created_at": row.created_at.isoformat(),
    }


def _messages_for(db, session_id: int) -> list[dict]:
    rows = db.scalars(
        select(AnalysisMessageRow)
        .where(AnalysisMessageRow.session_id == session_id)
        .order_by(AnalysisMessageRow.id)
    ).all()
    return [_public_message(row) for row in rows]


def _payload(row: AnalysisSessionRow, messages: list[dict]) -> dict:
    return {
        "id": row.id,
        "title": row.title,
        "created_at": row.created_at.isoformat(),
        "updated_at": row.updated_at.isoformat(),
        "messages": messages,
    }


def list_analysis_sessions() -> list[dict]:
    with SessionLocal() as db:
        rows = db.scalars(
            select(AnalysisSessionRow).order_by(AnalysisSessionRow.updated_at.desc())
        ).all()
        return [
            {
                "id": row.id,
                "title": row.title,
                "updated_at": row.updated_at.isoformat(),
            }
            for row in rows
        ]


def create_analysis_session(title: str | None = None, messages: list | None = None) -> dict:
    cleaned = clean_messages(messages)
    now = _now()
    row = AnalysisSessionRow(
        title=_resolve_title(title, cleaned),
        created_at=now,
        updated_at=now,
    )
    with SessionLocal() as db:
        db.add(row)
        db.flush()
        for item in cleaned:
            db.add(
                AnalysisMessageRow(
                    session_id=row.id,
                    role=item["role"],
                    content=item["content"],
                    created_at=now,
                )
            )
        db.commit()
        db.refresh(row)
        return _payload(row, _messages_for(db, row.id))


def get_analysis_session(session_id: int) -> dict | None:
    with SessionLocal() as db:
        row = db.get(AnalysisSessionRow, session_id)
        if row is None:
            return None
        return _payload(row, _messages_for(db, row.id))


def save_analysis_messages(session_id: int, messages: list) -> dict | None:
    cleaned = clean_messages(messages)
    now = _now()
    with SessionLocal() as db:
        row = db.get(AnalysisSessionRow, session_id)
        if row is None:
            return None
        if row.title in PLACEHOLDER_TITLES:
            derived = _title_from_messages(cleaned)
            if derived:
                row.title = derived
        row.updated_at = now
        db.execute(delete(AnalysisMessageRow).where(AnalysisMessageRow.session_id == session_id))
        for item in cleaned:
            db.add(
                AnalysisMessageRow(
                    session_id=session_id,
                    role=item["role"],
                    content=item["content"],
                    created_at=now,
                )
            )
        db.commit()
        db.refresh(row)
        return _payload(row, _messages_for(db, row.id))


def delete_analysis_session(session_id: int) -> bool:
    with SessionLocal() as db:
        row = db.get(AnalysisSessionRow, session_id)
        if row is None:
            return False
        db.execute(delete(AnalysisMessageRow).where(AnalysisMessageRow.session_id == session_id))
        db.delete(row)
        db.commit()
        return True
