"""Шар валідації реквізитів, вилучених моделлю.

Перевірки: контрольні суми ЄДРПОУ/РНОКПП та IBAN, коректність дати,
арифметика позицій (кількість × ціна), сума позицій = сума без ПДВ,
ПДВ = 20 % (або 0), сума без ПДВ + ПДВ = всього.
За наявності помилок формується текст повторного запиту до моделі, а поля,
що лишилися сумнівними, позначаються для перевірки людиною.
"""
import datetime as dt
import json
import re

from aidocs.metrics import to_float
from aidocs.requisites import valid_iban, valid_tax_code
from aidocs.schema import DOC_TYPE_LIST, empty_doc

TOL = 0.02


def parse_json(text):
    """Витягує JSON-об'єкт із відповіді моделі (стійко до ```-огорож і зайвого тексту)."""
    if isinstance(text, dict):
        return text
    s = text.strip()
    s = re.sub(r"^```(?:json)?", "", s).strip()
    s = re.sub(r"```$", "", s).strip()
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j < 0:
        return None
    s = s[i:j + 1]
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        s2 = re.sub(r",\s*([}\]])", r"\1", s)
        try:
            return json.loads(s2)
        except json.JSONDecodeError:
            return None


def coerce(doc):
    """Приводить відповідь до схеми (відсутні ключі -> None, числа -> float)."""
    base = empty_doc()
    if not isinstance(doc, dict):
        return base
    for k in ("doc_type", "number", "date"):
        base[k] = doc.get(k)
    for side in ("supplier", "buyer"):
        v = doc.get(side) or {}
        if isinstance(v, dict):
            for k in base[side]:
                base[side][k] = v.get(k)
    its = doc.get("items") or []
    base["items"] = []
    for i in (its if isinstance(its, list) else []):
        if isinstance(i, dict):
            base["items"].append({
                "name": None if i.get("name") is None else str(i.get("name")).strip(),
                "qty": to_float(i.get("qty")),
                "unit": None if i.get("unit") is None else str(i.get("unit")).strip(),
                "price": to_float(i.get("price")),
                "amount": to_float(i.get("amount")),
            })
    for k in ("total_without_vat", "vat", "total"):
        base[k] = to_float(doc.get(k))
    if base["number"] is not None:
        base["number"] = str(base["number"]).replace("№", "").strip()
    for side in ("supplier", "buyer"):
        if base[side].get("edrpou") is not None:
            base[side]["edrpou"] = re.sub(r"\D", "", str(base[side]["edrpou"])) or None
    if base["supplier"].get("iban"):
        base["supplier"]["iban"] = re.sub(r"\s", "", str(base["supplier"]["iban"])).upper()
    return base


def validate(doc):
    """Повертає список проблем [(поле, опис)]."""
    issues = []
    if doc.get("doc_type") not in DOC_TYPE_LIST:
        issues.append(("doc_type", "невідомий тип документа"))
    if not doc.get("number"):
        issues.append(("number", "відсутній номер документа"))
    try:
        d = dt.date.fromisoformat(str(doc.get("date"))[:10])
        if not (2000 <= d.year <= 2035):
            issues.append(("date", "неправдоподібний рік"))
    except ValueError:
        issues.append(("date", "дата не у форматі YYYY-MM-DD"))
    for side in ("supplier", "buyer"):
        code = (doc.get(side) or {}).get("edrpou")
        if not valid_tax_code(code):
            issues.append((f"{side}.edrpou", f"код {code} не проходить перевірку контрольної суми ЄДРПОУ/РНОКПП"))
    iban = (doc.get("supplier") or {}).get("iban")
    if iban and not valid_iban(iban):
        issues.append(("supplier.iban", f"IBAN {iban} не проходить перевірку контрольної суми"))
    if not iban and doc.get("doc_type") in ("invoice", "payment_order"):
        issues.append(("supplier.iban", "для цього типу документа очікується IBAN отримувача"))
    base, vat, total = doc.get("total_without_vat"), doc.get("vat"), doc.get("total")
    items = doc.get("items") or []
    for k, it in enumerate(items, 1):
        q, p, a = to_float(it.get("qty")), to_float(it.get("price")), to_float(it.get("amount"))
        if None in (q, p, a) or abs(q * p - a) > max(TOL, 0.006 * abs(a)):
            issues.append((f"items[{k}]", f"позиція {k}: кількість × ціна ≠ сума"))
    if items and base is not None:
        s = sum(to_float(i.get("amount")) or 0 for i in items)
        if abs(s - base) > TOL:
            issues.append(("items", f"сума позицій {s:.2f} ≠ total_without_vat {base:.2f}"))
    if None in (base, vat, total):
        issues.append(("total", "не всі підсумкові суми визначено"))
    else:
        if abs(base + vat - total) > TOL:
            issues.append(("total", f"total_without_vat + vat = {base + vat:.2f} ≠ total {total:.2f}"))
        if vat > TOL and abs(base * 0.2 - vat) > max(TOL, 0.001 * base):
            issues.append(("vat", f"ПДВ {vat:.2f} не дорівнює 20 % від {base:.2f}"))
    return issues


def repair_prompt(prev_json, issues):
    lines = "\n".join(f"- {f}: {m}" for f, m in issues)
    return ("Попередня відповідь містить помилки, виявлені автоматичною перевіркою:\n" + lines +
            "\nУважно перечитай відповідні фрагменти документа на зображенні та поверни виправлений повний JSON "
            "за тією ж схемою. Попередня відповідь:\n" + json.dumps(prev_json, ensure_ascii=False))


def review_flags(doc):
    """Поля, що потребують перевірки людиною (після всіх спроб)."""
    return sorted({f.split("[")[0] for f, _ in validate(doc)})


def checks(doc):
    """Перелік виконаних перевірок для показу користувачеві: [{"key", "title", "ok", "detail"}].
    Ґрунтується на validate(), тому результат завжди узгоджений із позначками review_flags."""
    issues = validate(doc)
    by = {}
    for f, msg in issues:
        by.setdefault(f.split("[")[0], []).append(msg)
    sup, buy = doc.get("supplier") or {}, doc.get("buyer") or {}
    vat = doc.get("vat")
    out = []

    def add(key, title, detail=""):
        out.append({"key": key, "title": title, "ok": key not in by, "detail": "; ".join(by.get(key, [])) or detail})

    add("doc_type", "Тип документа розпізнано")
    add("number", "Номер документа присутній")
    add("date", "Дата коректна (YYYY-MM-DD, правдоподібний рік)")
    add("supplier.edrpou", "ЄДРПОУ/РНОКПП постачальника: контрольна сума", f"код {sup.get('edrpou')}")
    add("buyer.edrpou", "ЄДРПОУ/РНОКПП покупця: контрольна сума", f"код {buy.get('edrpou')}")
    if sup.get("iban") or "supplier.iban" in by:
        add("supplier.iban", "IBAN постачальника: формат UA і контрольна сума mod 97", sup.get("iban") or "")
    if doc.get("items"):
        add("items", "Позиції: кількість × ціна = сума; сума позицій = сума без ПДВ")
    add("total", "Сума без ПДВ + ПДВ = всього")
    if vat is not None and vat > TOL or "vat" in by:
        add("vat", "ПДВ = 20 % від суми без ПДВ")
    return out
