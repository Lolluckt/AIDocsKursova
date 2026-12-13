"""Типи документів та уніфікована схема реквізитів (вихід системи)."""

DOC_TYPES = {
    "invoice": "Рахунок на оплату",
    "delivery_note": "Видаткова накладна",
    "act": "Акт виконаних робіт (наданих послуг)",
    "ttn": "Товарно-транспортна накладна",
    "payment_order": "Платіжна інструкція",
}
DOC_TYPE_LIST = list(DOC_TYPES)

# Скалярні поля, за якими рахується точність / F1
SCALAR_FIELDS = [
    "number", "date",
    "supplier.name", "supplier.edrpou", "supplier.iban",
    "buyer.name", "buyer.edrpou",
    "total_without_vat", "vat", "total",
]
NUMERIC_FIELDS = {"total_without_vat", "vat", "total"}

# Опис схеми, що передається моделі в інструкції
JSON_SCHEMA_TEXT = """{
  "doc_type": "invoice | delivery_note | act | ttn | payment_order",
  "number": "номер документа (рядок)",
  "date": "дата у форматі YYYY-MM-DD",
  "supplier": {"name": "постачальник / виконавець / вантажовідправник / отримувач платежу", "edrpou": "код ЄДРПОУ або РНОКПП", "iban": "IBAN UA... або null"},
  "buyer": {"name": "покупець / замовник / вантажоодержувач / платник", "edrpou": "код ЄДРПОУ або РНОКПП або null"},
  "items": [{"name": "найменування", "qty": число, "unit": "од. виміру", "price": число, "amount": число}],
  "total_without_vat": число,
  "vat": число,
  "total": число
}"""

PROMPT = (
    "Ти — модуль AI Docs ERP-системи. На зображенні паперовий первинний документ українською мовою. "
    "Визнач тип документа та вилучи реквізити. Поверни ЛИШЕ валідний JSON за схемою:\n"
    + JSON_SCHEMA_TEXT
    + "\nПравила: суми — числа з крапкою без пробілів; для платіжної інструкції items = []; "
    "для платіжної інструкції supplier — отримувач, buyer — платник; якщо ПДВ немає — vat = 0; "
    "відсутні значення — null."
)

TEXT_PROMPT = (
    "Ти — модуль AI Docs ERP-системи. Нижче наведено текст, розпізнаний OCR з паперового первинного документа "
    "українською мовою (можливі помилки розпізнавання). Визнач тип документа та вилучи реквізити. "
    "Поверни ЛИШЕ валідний JSON за схемою:\n"
    + JSON_SCHEMA_TEXT
    + "\nПравила: суми — числа з крапкою без пробілів; для платіжної інструкції items = []; "
    "для платіжної інструкції supplier — отримувач, buyer — платник; якщо ПДВ немає — vat = 0; "
    "відсутні значення — null.\n\nТЕКСТ ДОКУМЕНТА:\n"
)


def empty_doc():
    return {
        "doc_type": None, "number": None, "date": None,
        "supplier": {"name": None, "edrpou": None, "iban": None},
        "buyer": {"name": None, "edrpou": None},
        "items": [], "total_without_vat": None, "vat": None, "total": None,
    }


def get_field(doc, path):
    cur = doc
    for p in path.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(p)
    return cur
