"""Модель даних міні-ERP (SQLAlchemy). За замовчуванням SQLite, для PostgreSQL:
  set DATABASE_URL=postgresql+psycopg://user:pass@localhost:5432/erp
"""
import datetime as dt
import os

from sqlalchemy import JSON, Date, DateTime, Float, ForeignKey, Integer, String, create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

from aidocs import ROOT

DATABASE_URL = os.environ.get("DATABASE_URL", f"sqlite:///{(ROOT / 'erp' / 'erp.db').as_posix()}")
engine = create_engine(DATABASE_URL, future=True)
Session = sessionmaker(engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class Counterparty(Base):
    __tablename__ = "counterparties"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(300))
    edrpou: Mapped[str] = mapped_column(String(10), unique=True, index=True)
    iban: Mapped[str | None] = mapped_column(String(34), nullable=True)
    created_by_ai: Mapped[int] = mapped_column(Integer, default=0)      # 1 — додано автоматично під час розпізнавання
    verified: Mapped[int] = mapped_column(Integer, default=1)           # 0 — потребує перевірки оператором
    address: Mapped[str | None] = mapped_column(String(300), nullable=True)
    phone: Mapped[str | None] = mapped_column(String(40), nullable=True)


class Bank(Base):
    __tablename__ = "banks"
    id: Mapped[int] = mapped_column(primary_key=True)
    mfo: Mapped[str] = mapped_column(String(6), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(200))


class Product(Base):
    """Номенклатура: товари та послуги."""
    __tablename__ = "products"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(300), index=True)
    kind: Mapped[str] = mapped_column(String(16))            # товар | послуга
    unit: Mapped[str | None] = mapped_column(String(16))
    price_min: Mapped[float | None] = mapped_column(Float)
    price_max: Mapped[float | None] = mapped_column(Float)


class Document(Base):
    __tablename__ = "documents"
    id: Mapped[int] = mapped_column(primary_key=True)
    doc_type: Mapped[str | None] = mapped_column(String(32))
    number: Mapped[str | None] = mapped_column(String(64))
    date: Mapped[dt.date | None] = mapped_column(Date, nullable=True)
    supplier_id: Mapped[int | None] = mapped_column(ForeignKey("counterparties.id"), nullable=True)
    buyer_id: Mapped[int | None] = mapped_column(ForeignKey("counterparties.id"), nullable=True)
    total_without_vat: Mapped[float | None] = mapped_column(Float, nullable=True)
    vat: Mapped[float | None] = mapped_column(Float, nullable=True)
    total: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(16), default="draft")   # draft | posted
    image_path: Mapped[str | None] = mapped_column(String(300))
    ai_json: Mapped[dict | None] = mapped_column(JSON)
    review_flags: Mapped[list | None] = mapped_column(JSON)
    ai_latency_s: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=dt.datetime.now)
    supplier = relationship("Counterparty", foreign_keys=[supplier_id])
    buyer = relationship("Counterparty", foreign_keys=[buyer_id])
    items = relationship("DocumentItem", cascade="all, delete-orphan", order_by="DocumentItem.line")


class DocumentItem(Base):
    __tablename__ = "document_items"
    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id"))
    line: Mapped[int] = mapped_column(Integer)
    name: Mapped[str] = mapped_column(String(300))
    qty: Mapped[float | None] = mapped_column(Float)
    unit: Mapped[str | None] = mapped_column(String(32))
    price: Mapped[float | None] = mapped_column(Float)
    amount: Mapped[float | None] = mapped_column(Float)


# стовпці, додані після першої версії схеми: (таблиця, стовпець, SQL-тип і значення за замовчуванням)
_NEW_COLUMNS = [
    ("counterparties", "verified", "INTEGER DEFAULT 1"),
    ("counterparties", "address", "VARCHAR(300)"),
    ("counterparties", "phone", "VARCHAR(40)"),
]


def init_db():
    Base.metadata.create_all(engine)
    cols = {t: {c["name"] for c in inspect(engine).get_columns(t)} for t in {t for t, _, _ in _NEW_COLUMNS}}
    with engine.begin() as con:   # проста міграція наявної бази (SQLite / PostgreSQL)
        for table, col, ddl in _NEW_COLUMNS:
            if col not in cols[table]:
                con.execute(text(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}"))
