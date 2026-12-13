"""Метрики якості: тип документа (Accuracy, macro-F1), поля реквізитів (точність, P/R/F1),
позиції таблиці (F1), частка документів без ручних правок."""
import difflib
import math
import re
from collections import defaultdict

from sklearn.metrics import accuracy_score, f1_score

from aidocs.schema import DOC_TYPE_LIST, NUMERIC_FIELDS, SCALAR_FIELDS, get_field

QUOTES = "«»\"“”„'’`"


def to_float(x):
    if x is None:
        return None
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x) if math.isfinite(x) else None
    s = re.sub(r"[^\d,.\-]", "", str(x).replace(" ", ""))
    if not s:
        return None
    if "," in s and "." in s:   # 1,234.50 або 1.234,50: десятковий — той, що останній
        dec = "," if s.rfind(",") > s.rfind(".") else "."
        s = s.replace("." if dec == "," else ",", "").replace(",", ".")
    s = s.replace(",", ".")
    if s.count(".") > 1:
        head, tail = s.rsplit(".", 1)
        s = head.replace(".", "") + "." + tail
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def norm_text(x):
    if x is None:
        return ""
    s = str(x).casefold()
    for q in QUOTES:
        s = s.replace(q, "")
    s = s.replace("’", "'").replace("ё", "е")
    return re.sub(r"\s+", " ", s).strip(" .,;:")


def norm_field(field, v):
    if v is None or (isinstance(v, str) and v.strip().lower() in ("", "null", "none")):
        return None
    if field in NUMERIC_FIELDS:
        f = to_float(v)
        return None if f is None else round(f, 2)
    if field.endswith("edrpou"):
        d = re.sub(r"\D", "", str(v))
        return d or None
    if field.endswith("iban"):
        return re.sub(r"\s", "", str(v)).upper() or None
    if field == "number":
        return re.sub(r"\s", "", str(v).replace("№", "")).casefold() or None
    if field == "date":
        return str(v).strip()[:10]
    return norm_text(v) or None


def field_equal(field, a, b):
    a, b = norm_field(field, a), norm_field(field, b)
    if a is None or b is None:
        return a is None and b is None
    if field in NUMERIC_FIELDS:
        return abs(a - b) <= 0.011
    return a == b


def _item_match(p, t):
    try:
        ok_num = all(abs((to_float(p.get(k)) or -1e9) - float(t[k])) <= 0.011 for k in ("qty", "price", "amount"))
    except (AttributeError, TypeError):
        return False
    sim = difflib.SequenceMatcher(None, norm_text(p.get("name")), norm_text(t["name"])).ratio()
    return ok_num and sim >= 0.85


def items_prf(pred_items, true_items):
    pred_items = [p for p in (pred_items or []) if isinstance(p, dict)]
    used, tp = set(), 0
    for p in pred_items:
        for j, t in enumerate(true_items):
            if j not in used and _item_match(p, t):
                used.add(j)
                tp += 1
                break
    return tp, len(pred_items) - tp, len(true_items) - tp


def evaluate(records):
    """records: список {"truth":..., "pred":..., "meta":...}. Повертає словник метрик."""
    y_t, y_p = [], []
    fstat = defaultdict(lambda: [0, 0, 0, 0])  # tp, fp, fn, correct
    itp = ifp = ifn = 0
    stp = 0
    for r in records:
        t, p = r["truth"], (r.get("pred") or {})
        if not isinstance(p, dict):
            p = {}
        y_t.append(t["doc_type"])
        y_p.append(p.get("doc_type") if p.get("doc_type") in DOC_TYPE_LIST else "unknown")
        all_ok = y_t[-1] == y_p[-1]
        for f in SCALAR_FIELDS:
            tv, pv = get_field(t, f), get_field(p, f)
            eq = field_equal(f, pv, tv)
            s = fstat[f]
            s[3] += eq
            pn, tn = norm_field(f, pv) is not None, norm_field(f, tv) is not None
            if pn and eq:
                s[0] += 1
            elif pn:
                s[1] += 1
            if tn and not eq:
                s[2] += 1
            all_ok &= eq
        a, b, c = items_prf(p.get("items"), t["items"])
        itp, ifp, ifn = itp + a, ifp + b, ifn + c
        all_ok &= (b == 0 and c == 0)
        r["straight_through"] = bool(all_ok)
        stp += all_ok
    n = len(records)
    per_field = {}
    TP = FP = FN = 0
    for f, (tp, fp, fn, cor) in fstat.items():
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        per_field[f] = {"acc": cor / n, "precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0}
        TP, FP, FN = TP + tp, FP + fp, FN + fn
    P = TP / (TP + FP) if TP + FP else 0.0
    R = TP / (TP + FN) if TP + FN else 0.0
    ip = itp / (itp + ifp) if itp + ifp else 0.0
    ir = itp / (itp + ifn) if itp + ifn else 0.0
    return {
        "n": n,
        "type_acc": accuracy_score(y_t, y_p),
        "type_macro_f1": f1_score(y_t, y_p, labels=DOC_TYPE_LIST, average="macro", zero_division=0),
        "field_acc": sum(v["acc"] for v in per_field.values()) / len(per_field),
        "field_precision": P, "field_recall": R, "field_f1": 2 * P * R / (P + R) if P + R else 0.0,
        "items_f1": 2 * ip * ir / (ip + ir) if ip + ir else 0.0,
        "straight_through": stp / n,
        "per_field": per_field,
    }
