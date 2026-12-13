"""Міні-ERP із модулем AI Docs (середовище апробації).

Запуск:  .venv\\Scripts\\python -m uvicorn erp.app:app --port 8000
Змінні середовища:
  AIDOCS_ADAPTER  — шлях до LoRA-адаптера (за замовч. models/lora_r16_n1200)
  AIDOCS_ENGINE   — vlm (за замовч.) | baseline (без GPU)
  DATABASE_URL    — рядок підключення SQLAlchemy (PostgreSQL / SQLite)
  AIDOCS_PRELOAD  — 1: завантажити модель одразу під час старту сервера
  AIDOCS_DEMO     — 1: демо-режим (початковий довідник контрагентів, кнопка «Скинути демо»)
"""
import datetime as dt
import difflib
import io
import json
import os
import threading
import time
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

from aidocs import ROOT
from aidocs.robot import frame_quality, rectify
from aidocs.schema import DOC_TYPES
from aidocs.requisites import valid_iban
from aidocs.validation import checks, coerce, review_flags
from erp.db import Bank, Counterparty, Document, DocumentItem, Product, Session, init_db

UPLOADS = ROOT / "erp" / "uploads"
UPLOADS.mkdir(parents=True, exist_ok=True)
app = FastAPI(title="Міні-ERP + AI Docs")
app.mount("/uploads", StaticFiles(directory=UPLOADS), name="uploads")
init_db()

DEMO = os.environ.get("AIDOCS_DEMO") == "1"
DIRECTORY_SEED = ROOT / "erp" / "demo_directory.json"
OPERATOR_OK = "operator_confirmed"      # позначки зняті оператором (поля перевірено вручну)


def seed_directories(s, counterparties=DEMO):
    """Початкове наповнення довідників: банки й номенклатура — завжди (якщо порожні),
    контрагенти — у демо-режимі (імітація наявної ERP)."""
    data = json.loads(DIRECTORY_SEED.read_text(encoding="utf8"))
    if s.query(Bank).count() == 0:
        s.add_all(Bank(**b) for b in data["banks"])
    if s.query(Product).count() == 0:
        s.add_all(Product(**x) for x in data["products"])
    if counterparties and s.query(Counterparty).count() == 0:
        s.add_all(Counterparty(**c, created_by_ai=0, verified=1) for c in data["counterparties"])


with Session() as _s:
    seed_directories(_s)
    _s.commit()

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
        try:
            doc, info = baseline.run(p, rectify_doc=False)
        finally:
            p.unlink(missing_ok=True)
        return coerce(doc), {"latency": info["latency"], "review_flags": review_flags(coerce(doc))}
    with _lock:
        doc, info = eng.run_batch([img], validate_and_repair=True)[0]
    return doc, info


def clip(v, n):
    return None if v is None else str(v)[:n]


def read_image(raw: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(raw))
        return ImageOps.exif_transpose(img).convert("RGB")   # фото з телефона: врахувати орієнтацію EXIF
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(400, "файл не є зображенням")


def upsert_counterparty(s, data, flags, key):
    code = (data or {}).get("edrpou")
    if not code:
        return None
    if not (8 <= len(code) <= 10):          # не схоже на ЄДРПОУ/РНОКПП — у довідник не заносимо
        flags.append(f"{key}.edrpou")
        return None
    iban = data.get("iban")
    iban = iban if iban and valid_iban(iban) else None
    cp = s.query(Counterparty).filter_by(edrpou=code).one_or_none()
    if cp is None:   # немає в довіднику: заносимо як неперевіреного і попереджаємо оператора
        cp = Counterparty(name=clip(data.get("name") or "?", 300), edrpou=code, iban=iban, created_by_ai=1, verified=0)
        s.add(cp)
        s.flush()
        flags.append(f"{key}.new_counterparty")
    else:
        if not cp.verified:
            flags.append(f"{key}.unverified_counterparty")
        if iban and cp.iban and cp.iban != iban:
            flags.append(f"{key}.iban_differs_from_directory")
        elif iban and not cp.iban:
            cp.iban = iban
    return cp.id


def _norm_name(x):
    return " ".join(str(x or "").casefold().replace("’", "'").split())


def erp_checks(s, d: Document):
    """Звірка чернетки з довідниками ERP: контрагенти, банк за МФО з IBAN, номенклатура."""
    fl = set(d.review_flags or [])
    out = {"counterparties": [], "bank": None, "items": []}
    for key, role, cp in (("supplier", "Постачальник", d.supplier), ("buyer", "Покупець", d.buyer)):
        if cp is None:
            continue
        state = "new" if f"{key}.new_counterparty" in fl else ("unverified" if not cp.verified else "found")
        out["counterparties"].append({"role": role, "key": key, "id": cp.id, "name": cp.name, "edrpou": cp.edrpou,
                                      "state": state, "iban_differs": f"{key}.iban_differs_from_directory" in fl})
    iban = (d.ai_json or {}).get("supplier", {}).get("iban") if isinstance(d.ai_json, dict) else None
    if iban and valid_iban(iban):
        bank = s.query(Bank).filter_by(mfo=iban[4:10]).one_or_none()
        out["bank"] = {"mfo": iban[4:10], "name": bank.name if bank else None}
    products = s.query(Product).all()
    names = {_norm_name(p.name): p for p in products}
    for it in d.items:
        n = _norm_name(it.name)
        p = names.get(n)
        if p is None and names:
            best = difflib.get_close_matches(n, list(names), n=1, cutoff=0.9)
            p = names[best[0]] if best else None
        in_range = None
        if p and it.price is not None and p.price_min is not None:
            in_range = p.price_min <= it.price <= p.price_max
        out["items"].append({"line": it.line, "found": p is not None, "product": p.name if p else None,
                             "unit_ok": (p.unit == it.unit) if p else None, "price_in_range": in_range})
    return out


def doc_to_dict(d: Document, s=None):
    res = {
        "id": d.id, "doc_type": d.doc_type, "doc_type_name": DOC_TYPES.get(d.doc_type or "", "?"),
        "number": d.number, "date": d.date.isoformat() if d.date else None, "status": d.status,
        "supplier": d.supplier and {"id": d.supplier.id, "name": d.supplier.name, "edrpou": d.supplier.edrpou, "iban": d.supplier.iban},
        "buyer": d.buyer and {"id": d.buyer.id, "name": d.buyer.name, "edrpou": d.buyer.edrpou},
        "items": [{"line": i.line, "name": i.name, "qty": i.qty, "unit": i.unit, "price": i.price, "amount": i.amount} for i in d.items],
        "total_without_vat": d.total_without_vat, "vat": d.vat, "total": d.total,
        "review_flags": d.review_flags or [], "image": f"/uploads/{d.image_path}" if d.image_path else None,
        "ai_latency_s": d.ai_latency_s,
        "checks": checks(d.ai_json) if isinstance(d.ai_json, dict) else [],
    }
    if s is not None:
        res["erp_checks"] = erp_checks(s, d)
    return res


@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(ROOT / "erp" / "static" / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/status")
def status():
    return {"model_ready": model_ready(), "preload": os.environ.get("AIDOCS_PRELOAD") == "1",
            "engine": os.environ.get("AIDOCS_ENGINE", "vlm"), "demo": DEMO}


@app.post("/api/robot/check")
def robot_check(file: UploadFile = File(...)):
    """Оцінка кадру роботом: чи знайдено документ, чи достатня різкість."""
    return frame_quality(read_image(file.file.read())).__dict__


@app.post("/api/aidocs/recognize")
def aidocs_recognize(file: UploadFile = File(...)):
    img = read_image(file.file.read())
    q = frame_quality(img)
    img, found = rectify(img)
    name = f"{dt.datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}.jpg"
    img.save(UPLOADS / name, quality=92)
    t0 = time.perf_counter()
    doc, info = recognize(img)
    latency = time.perf_counter() - t0
    flags = sorted(set(info.get("review_flags", [])) | set(review_flags(doc)))   # валідацію ERP виконує завжди сам
    with Session() as s:
        d = Document(doc_type=clip(doc["doc_type"], 32), number=clip(doc["number"], 64), total_without_vat=doc["total_without_vat"],
                     vat=doc["vat"], total=doc["total"], image_path=name, ai_json=doc, ai_latency_s=latency)
        try:
            d.date = dt.date.fromisoformat(str(doc["date"])[:10])
        except (TypeError, ValueError):
            flags.append("date")
        d.supplier_id = upsert_counterparty(s, doc["supplier"], flags, "supplier")
        d.buyer_id = upsert_counterparty(s, doc["buyer"], flags, "buyer")
        for k, it in enumerate(doc["items"], 1):
            d.items.append(DocumentItem(line=k, name=clip(it.get("name") or "", 300), qty=it.get("qty"), unit=clip(it.get("unit"), 32),
                                        price=it.get("price"), amount=it.get("amount")))
        d.review_flags = sorted(set(flags))
        s.add(d)
        s.commit()
        s.refresh(d)
        res = doc_to_dict(d, s)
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
        return doc_to_dict(d, s)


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
        if not d:
            raise HTTPException(404, "документ не знайдено")
        if d.status == "posted":
            raise HTTPException(409, "документ уже проведено")
        if p.doc_type is not None and p.doc_type not in DOC_TYPES:
            raise HTTPException(400, "невідомий тип документа")
        for k in ("doc_type", "number", "total_without_vat", "vat", "total"):
            v = getattr(p, k)
            if v is not None:
                setattr(d, k, clip(v, 64) if isinstance(v, str) else v)
        if p.date:
            try:
                d.date = dt.date.fromisoformat(p.date)
            except ValueError:
                raise HTTPException(400, "дата має бути у форматі YYYY-MM-DD")
        if p.clear_flags:
            d.review_flags = [OPERATOR_OK]
        s.commit()
        return doc_to_dict(d, s)


@app.post("/api/documents/{doc_id}/post")
def post_doc(doc_id: int):
    with Session() as s:
        d = s.get(Document, doc_id)
        if not d:
            raise HTTPException(404)
        if d.status == "posted":
            raise HTTPException(409, "документ уже проведено")
        blocking = [f for f in (d.review_flags or []) if not f.endswith("_counterparty") and f != OPERATOR_OK]
        if blocking:
            raise HTTPException(409, f"потрібна перевірка полів: {', '.join(blocking)}")
        d.status = "posted"
        s.commit()
        return doc_to_dict(d, s)


@app.post("/api/documents/{doc_id}/unpost")
def unpost_doc(doc_id: int):
    """Скасування проведення: документ повертається в чернетку."""
    with Session() as s:
        d = s.get(Document, doc_id)
        if not d:
            raise HTTPException(404)
        d.status = "draft"
        s.commit()
        return doc_to_dict(d, s)


@app.delete("/api/documents/{doc_id}")
def delete_doc(doc_id: int):
    """Видалення чернетки (проведений документ спершу треба розпровести)."""
    with Session() as s:
        d = s.get(Document, doc_id)
        if not d:
            raise HTTPException(404)
        if d.status == "posted":
            raise HTTPException(409, "проведений документ не можна видалити — спершу скасуйте проведення")
        if d.image_path:
            (UPLOADS / d.image_path).unlink(missing_ok=True)
        s.delete(d)
        s.commit()
    return {"deleted": doc_id}


@app.post("/api/demo/reset")
def demo_reset():
    """Демо-режим: очистити журнал і повернути початковий довідник контрагентів."""
    if not DEMO:
        raise HTTPException(403, "доступно лише в демо-режимі (AIDOCS_DEMO=1)")
    with Session() as s:
        for d in s.query(Document).all():
            s.delete(d)
        s.flush()
        for model in (Counterparty, Bank, Product):
            s.query(model).delete()
        seed_directories(s, counterparties=True)
        s.commit()
    for f in UPLOADS.glob("*.jpg"):
        f.unlink(missing_ok=True)
    return {"reset": True}


@app.get("/api/counterparties")
def counterparties(q: str = "", unverified: bool = False):
    with Session() as s:
        banks = {b.mfo: b.name for b in s.query(Bank)}
        qry = s.query(Counterparty)
        if unverified:
            qry = qry.filter(Counterparty.verified == 0)
        out = []
        for c in qry.order_by(Counterparty.verified, Counterparty.name):
            if q and q.casefold() not in f"{c.name} {c.edrpou}".casefold():
                continue
            n_docs = s.query(Document).filter((Document.supplier_id == c.id) | (Document.buyer_id == c.id)).count()
            out.append({"id": c.id, "name": c.name, "edrpou": c.edrpou, "iban": c.iban,
                        "bank": banks.get(c.iban[4:10]) if c.iban else None, "address": c.address, "phone": c.phone,
                        "created_by_ai": c.created_by_ai, "verified": c.verified, "documents": n_docs})
        return out


class CounterpartyPatch(BaseModel):
    name: str | None = None
    iban: str | None = None
    verified: bool | None = None


@app.put("/api/counterparties/{cp_id}")
def update_counterparty(cp_id: int, p: CounterpartyPatch):
    with Session() as s:
        c = s.get(Counterparty, cp_id)
        if not c:
            raise HTTPException(404, "контрагента не знайдено")
        if p.name is not None:
            if not p.name.strip():
                raise HTTPException(400, "назва не може бути порожньою")
            c.name = clip(p.name.strip(), 300)
        if p.iban is not None:
            iban = "".join(p.iban.split()).upper()
            if iban and not valid_iban(iban):
                raise HTTPException(400, "IBAN не проходить перевірку контрольної суми")
            c.iban = iban or None
        if p.verified is not None:
            c.verified = int(p.verified)
        s.commit()
        return {"id": c.id, "name": c.name, "edrpou": c.edrpou, "iban": c.iban, "verified": c.verified}


@app.get("/api/banks")
def banks():
    with Session() as s:
        return [{"mfo": b.mfo, "name": b.name} for b in s.query(Bank).order_by(Bank.name)]


@app.get("/api/products")
def products():
    with Session() as s:
        return [{"id": x.id, "name": x.name, "kind": x.kind, "unit": x.unit, "price_min": x.price_min, "price_max": x.price_max}
                for x in s.query(Product).order_by(Product.kind, Product.name)]


@app.get("/api/directories/summary")
def directories_summary():
    with Session() as s:
        return {"counterparties": s.query(Counterparty).count(),
                "unverified": s.query(Counterparty).filter(Counterparty.verified == 0).count(),
                "banks": s.query(Bank).count(), "products": s.query(Product).count()}
