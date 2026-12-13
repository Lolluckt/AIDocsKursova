"""Базове рішення (baseline): Tesseract OCR + тип за ключовими словами +
реквізити регулярними виразами. Не використовує нейромережевих моделей розуміння
документа (лише LSTM-розпізнавач символів усередині Tesseract)."""
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from aidocs import TESSDATA
from aidocs.metrics import to_float
from aidocs.requisites import valid_iban, valid_tax_code
from aidocs.schema import empty_doc

_WIN_TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
TESSERACT = os.environ.get("TESSERACT_CMD") or (_WIN_TESSERACT if os.path.exists(_WIN_TESSERACT) else shutil.which("tesseract") or "tesseract")
TESSDATA_DIR = Path(os.environ.get("TESSDATA_DIR", TESSDATA))

MONTHS = ["січ", "лют", "берез", "квіт", "трав", "черв", "лип", "серп", "верес", "жовт", "листоп", "груд"]
SUP_LABELS = ["постачальник", "продавець", "виконавець", "вантажовідправник", "отримувач"]
BUY_LABELS = ["покупець", "платник", "одержувач", "замовник", "вантажоодержувач"]
TYPE_KEYS = [
    ("payment_order", ["платіжна інструкція", "платіжне доручення", "призначення платежу"]),
    ("ttn", ["товарно-транспортна", "вантажовідправник", "автомобільний перевізник"]),
    ("delivery_note", ["видаткова накладна", "видаткова"]),
    ("act", ["акт ", "здачі-приймання", "виконаних робіт", "надання послуг"]),
    ("invoice", ["рахунок", "рахунок-фактура"]),
]
MONEY = r"(\d{1,3}(?:[ \u00a0]?\d{3})*[,.]\d{2})"


def ocr(image_path, lang="ukr+eng", psm=4):
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "o"
        tessdata = ["--tessdata-dir", str(TESSDATA_DIR)] if (TESSDATA_DIR / "ukr.traineddata").exists() else []
        subprocess.run([TESSERACT, str(image_path), str(out), *tessdata, "-l", lang,
                        "--psm", str(psm)], capture_output=True, check=False)
        return (out.with_suffix(".txt")).read_text(encoding="utf8", errors="ignore")


def _norm(s):
    return s.lower().replace("’", "'").replace("`", "'")


def detect_type(text):
    t = _norm(text)
    head = t[:600]
    for dt_, keys in TYPE_KEYS:      # спершу — у заголовку
        if any(k in head for k in keys[:2]):
            return dt_
    for dt_, keys in TYPE_KEYS:
        if any(k in t for k in keys):
            return dt_
    return "invoice"


def _date(text):
    m = re.search(r"\b(\d{2})[./](\d{2})[./](20\d{2})\b", text)
    m2 = re.search(r"(\d{1,2})\W{0,2}\s+([а-яіїє]+)\s+(20\d{2})", _norm(text))
    cands = []
    if m:
        cands.append((m.start(), f"{m.group(3)}-{m.group(2)}-{m.group(1)}"))
    if m2:
        for k, mm in enumerate(MONTHS):
            if m2.group(2).startswith(mm):
                cands.append((m2.start(), f"{m2.group(3)}-{k + 1:02d}-{int(m2.group(1)):02d}"))
    return min(cands)[1] if cands else None


def _label_positions(low, labels):
    out = []
    for l in labels:
        for m in re.finditer(r"(?<![\w])" + re.escape(l) + r"(?![\w])", low):
            pre = low[max(0, m.start() - 6):m.start()]
            if "код" in pre or "від " in pre:
                continue
            out.append((m.start(), l))
    return sorted(out)


def _segment(text, labels_this, labels_other):
    low = _norm(text)
    pos = _label_positions(low, labels_this)
    if not pos:
        return ""
    start, lab = pos[0]
    others = [o for o, _ in _label_positions(low, labels_this + labels_other) if o > start + len(lab)]
    end = min(others) if others else len(text)
    return text[start + len(lab): min(end, start + 600)]


def _party(seg):
    res = {"name": None, "edrpou": None, "iban": None}
    s = seg.lstrip(" :\n")
    m = re.search(r"((?:ТОВ|ПП|ПрАТ|ФОП)\s+[^\n,]+)", s)
    if m:
        res["name"] = m.group(1).strip(" .,")
    for c in re.findall(r"(?<!\d)(\d{10}|\d{8})(?!\d)", s.replace(" ", "")):
        if valid_tax_code(c):
            res["edrpou"] = c
            break
    else:
        cs = re.findall(r"(?<!\d)(\d{8}|\d{10})(?!\d)", s)
        res["edrpou"] = cs[0] if cs else None
    m = re.search(r"[UV]A\s*[\dS]\s*\d[\d ]{25,40}", s.replace("\n", " "))
    if m:
        iban = "UA" + re.sub(r"\s", "", m.group(0))[2:29].replace("S", "5")
        res["iban"] = iban
    return res


def _amount_after(text, keys):
    low = _norm(text)
    for k in keys:
        i = low.find(k)
        if i >= 0:
            m = re.search(MONEY, text[i:i + 120])
            if m:
                return to_float(m.group(1))
    return None


def _items(text):
    items = []
    for line in text.splitlines():
        ms = list(re.finditer(MONEY, line))
        m0 = re.match(r"\s*(\d{1,2})[\s|.]+(.+)", line)
        if len(ms) >= 2 and m0:
            price, amount = to_float(ms[-2].group(1)), to_float(ms[-1].group(1))
            middle = line[m0.start(2): ms[-2].start()]
            qm = re.findall(r"(\d+(?:,\d{1,3})?)", middle)
            qty = to_float(qm[-1]) if qm else None
            name = re.split(r"\s{2,}|\s(?:шт|кг|м2|м3|м|л|уп|пл|год|посл|рейс|міс|мішок|відро|кан|пара|рул|т)\b", middle)[0]
            items.append({"name": name.strip(" |"), "qty": qty, "unit": None, "price": price, "amount": amount})
    return items


def extract(text):
    doc = empty_doc()
    doc["doc_type"] = detect_type(text)
    m = re.search(r"(?:№|N[eoº°2]|Ne)\s*([A-ZА-ЯІЇЄa-zа-яіїє0-9][\w\-/]*)", text)
    doc["number"] = m.group(1) if m else None
    doc["date"] = _date(text)
    sup = _party(_segment(text, SUP_LABELS, BUY_LABELS))
    buy = _party(_segment(text, BUY_LABELS, SUP_LABELS))
    doc["supplier"] = sup
    doc["buyer"] = {"name": buy["name"], "edrpou": buy["edrpou"]}
    if doc["doc_type"] == "ttn":
        doc["supplier"]["iban"] = None
    doc["total"] = _amount_after(text, ["всього з пдв", "усього до сплати", "всього до сплати", "сума:"])
    doc["vat"] = _amount_after(text, ["пдв 20%:", "пдв 20 %", "пдв:", "пдв 20%"]) or 0.0
    doc["total_without_vat"] = _amount_after(text, ["разом без пдв", "разом:"])
    if doc["total_without_vat"] is None and doc["total"] is not None:
        doc["total_without_vat"] = round(doc["total"] - (doc["vat"] or 0), 2)
    doc["items"] = [] if doc["doc_type"] == "payment_order" else _items(text)
    return doc


def run(image_path, rectify_doc=True):
    t0 = time.perf_counter()
    src = image_path
    if rectify_doc:
        from PIL import Image
        from aidocs.robot import rectify
        img, _ = rectify(Image.open(image_path))
        td = tempfile.mkdtemp()
        src = Path(td) / "r.png"
        img.convert("L").save(src)
    text = ocr(src)
    doc = extract(text)
    return doc, {"latency": time.perf_counter() - t0, "ocr_text": text}
