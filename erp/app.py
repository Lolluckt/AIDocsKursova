"""Міні-ERP із модулем AI Docs (середовище апробації).

Запуск:  .venv\\Scripts\\python -m uvicorn erp.app:app --port 8000
Змінні середовища:
  AIDOCS_ADAPTER  — шлях до LoRA-адаптера (за замовч. models/lora_r16_n1200)
  AIDOCS_ENGINE   — vlm (за замовч.) | baseline (без GPU)
  DATABASE_URL    — рядок підключення SQLAlchemy (PostgreSQL / SQLite)
  AIDOCS_PRELOAD  — 1: завантажити модель одразу під час старту сервера
"""
import datetime as dt
import io
import os
import threading
import time
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from aidocs import ROOT
from aidocs.robot import frame_quality, rectify
from aidocs.schema import DOC_TYPES
from aidocs.validation import coerce, review_flags
from erp.db import Counterparty, Document, DocumentItem, Session, init_db

UPLOADS = ROOT / "erp" / "uploads"
UPLOADS.mkdir(parents=True, exist_ok=True)
app = FastAPI(title="Міні-ERP + AI Docs")
app.mount("/uploads", StaticFiles(directory=UPLOADS), name="uploads")
init_db()

_engine, _lock = None, threading.Lock()


def engine():
    """Ледаче завантаження моделі (одна копія на процес)."""
    global _engine
    with _lock:
        if _engine is None:
            if os.environ.get("AIDOCS_ENGINE", "vlm") == "baseline":
                _engine = "baseline"
            else:
                from aidocs.vlm import VLMExtractor
                adapter = os.environ.get("AIDOCS_ADAPTER", str(ROOT / "models" / "lora_r16_n1200"))
                _engine = VLMExtractor(adapter=adapter if os.path.isdir(adapter) else None)
        return _engine


def model_ready():
    return _engine is not None


if os.environ.get("AIDOCS_PRELOAD") == "1":
    threading.Thread(target=engine, daemon=True).start()


def recognize(img: Image.Image):
    eng = engine()
    if eng == "baseline":
        from aidocs import baseline
        p = UPLOADS / f"tmp_{uuid.uuid4().hex}.png"
        img.save(p)
        doc, info = baseline.run(p, rectify_doc=False)
        p.unlink(missing_ok=True)
        return coerce(doc), {"latency": info["latency"], "review_flags": review_flags(coerce(doc))}
    with _lock:
        doc, info = eng.run_batch([img], validate_and_repair=True)[0]
    return doc, info


def upsert_counterparty(s, data, flags, key):
    code = (data or {}).get("edrpou")
    if not code:
        return None
    cp = s.query(Counterparty).filter_by(edrpou=code).one_or_none()
    if cp is None:
        cp = Counterparty(name=data.get("name") or "?", edrpou=code, iban=data.get("iban"), created_by_ai=1)
        s.add(cp)
        s.flush()
        flags.append(f"{key}.new_counterparty")
    elif data.get("iban") and cp.iban and cp.iban != data.get("iban"):
        flags.append(f"{key}.iban_differs_from_directory")
    return cp.id


def doc_to_dict(d: Document):
    return {
        "id": d.id, "doc_type": d.doc_type, "doc_type_name": DOC_TYPES.get(d.doc_type or "", "?"),
        "number": d.number, "date": d.date.isoformat() if d.date else None, "status": d.status,
        "supplier": d.supplier and {"id": d.supplier.id, "name": d.supplier.name, "edrpou": d.supplier.edrpou, "iban": d.supplier.iban},
        "buyer": d.buyer and {"id": d.buyer.id, "name": d.buyer.name, "edrpou": d.buyer.edrpou},
        "items": [{"line": i.line, "name": i.name, "qty": i.qty, "unit": i.unit, "price": i.price, "amount": i.amount} for i in d.items],
        "total_without_vat": d.total_without_vat, "vat": d.vat, "total": d.total,
        "review_flags": d.review_flags or [], "image": f"/uploads/{d.image_path}" if d.image_path else None,
        "ai_latency_s": d.ai_latency_s,
    }


@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(ROOT / "erp" / "static" / "index.html")


@app.get("/api/status")
def status():
    return {"model_ready": model_ready(), "engine": os.environ.get("AIDOCS_ENGINE", "vlm")}


@app.post("/api/robot/check")
async def robot_check(file: UploadFile = File(...)):
    """Оцінка кадру роботом: чи знайдено документ, чи достатня різкість."""
    img = Image.open(io.BytesIO(await file.read()))
    return frame_quality(img).__dict__


@app.post("/api/aidocs/recognize")
async def aidocs_recognize(file: UploadFile = File(...)):
    raw = await file.read()
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    q = frame_quality(img)
    img, found = rectify(img)
    name = f"{dt.datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}.jpg"
    img.save(UPLOADS / name, quality=92)
    t0 = time.perf_counter()
    doc, info = recognize(img)
    latency = time.perf_counter() - t0
    flags = list(info.get("review_flags", []))
    with Session() as s:
        d = Document(doc_type=doc["doc_type"], number=doc["number"], total_without_vat=doc["total_without_vat"],
                     vat=doc["vat"], total=doc["total"], image_path=name, ai_json=doc, ai_latency_s=latency)
        try:
            d.date = dt.date.fromisoformat(str(doc["date"])[:10])
        except (TypeError, ValueError):
            flags.append("date")
        d.supplier_id = upsert_counterparty(s, doc["supplier"], flags, "supplier")
        d.buyer_id = upsert_counterparty(s, doc["buyer"], flags, "buyer")
        for k, it in enumerate(doc["items"], 1):
            d.items.append(DocumentItem(line=k, name=str(it.get("name")), qty=it.get("qty"), unit=it.get("unit"),
                                        price=it.get("price"), amount=it.get("amount")))
        d.review_flags = sorted(set(flags))
        s.add(d)
        s.commit()
        s.refresh(d)
        res = doc_to_dict(d)
    res["robot"] = {**q.__dict__, "rectified": found}
    res["repaired"] = info.get("repaired", False)
    return res


@app.get("/api/documents")
def list_docs():
    with Session() as s:
        return [doc_to_dict(d) for d in s.query(Document).order_by(Document.id.desc()).limit(100)]


@app.get("/api/documents/{doc_id}")
def get_doc(doc_id: int):
    with Session() as s:
        d = s.get(Document, doc_id)
        if not d:
            raise HTTPException(404)
        return doc_to_dict(d)


class DocPatch(BaseModel):
    doc_type: str | None = None
    number: str | None = None
    date: str | None = None
    total_without_vat: float | None = None
    vat: float | None = None
    total: float | None = None
    clear_flags: bool = False


@app.put("/api/documents/{doc_id}")
def update_doc(doc_id: int, p: DocPatch):
    with Session() as s:
        d = s.get(Document, doc_id)
        if not d or d.status == "posted":
            raise HTTPException(400, "документ не знайдено або вже проведено")
        for k in ("doc_type", "number", "total_without_vat", "vat", "total"):
            v = getattr(p, k)
            if v is not None:
                setattr(d, k, v)
        if p.date:
            d.date = dt.date.fromisoformat(p.date)
        if p.clear_flags:
            d.review_flags = []
        s.commit()
        return doc_to_dict(d)


@app.post("/api/documents/{doc_id}/post")
def post_doc(doc_id: int):
    with Session() as s:
        d = s.get(Document, doc_id)
        if not d:
            raise HTTPException(404)
        blocking = [f for f in (d.review_flags or []) if not f.endswith("new_counterparty")]
        if blocking:
            raise HTTPException(409, f"потрібна перевірка полів: {', '.join(blocking)}")
        d.status = "posted"
        s.commit()
        return doc_to_dict(d)


@app.get("/api/counterparties")
def counterparties():
    with Session() as s:
        return [{"id": c.id, "name": c.name, "edrpou": c.edrpou, "iban": c.iban, "created_by_ai": c.created_by_ai}
                for c in s.query(Counterparty).order_by(Counterparty.name)]
