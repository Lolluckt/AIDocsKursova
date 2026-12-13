"""Шаблони п'яти типів первинних документів у трьох варіантах верстки.

Верстки A і B використовуються для навчання/валідації, верстка C — лише для
тестової вибірки (перевірка узагальнення на нові шаблони).
"""
import random

from aidocs.generator import faker_ua as F
from aidocs.generator.render import MM, Page
from aidocs.requisites import amount_in_words, fmt_money, format_iban

LABELS = {
    # тип: (мітка постачальника, мітка покупця) для верстки A / B / C
    "invoice": {"A": ("Постачальник:", "Покупець:"), "B": ("Продавець:", "Платник:"), "C": ("Постачальник", "Покупець")},
    "delivery_note": {"A": ("Постачальник:", "Покупець:"), "B": ("Продавець:", "Одержувач:"), "C": ("Постачальник", "Покупець")},
    "act": {"A": ("Виконавець:", "Замовник:"), "B": ("Виконавець:", "Замовник:"), "C": ("Виконавець", "Замовник")},
    "ttn": {"A": ("Вантажовідправник:", "Вантажоодержувач:"), "B": ("Вантажовідправник:", "Вантажоодержувач:"),
            "C": ("Вантажовідправник", "Вантажоодержувач")},
    "payment_order": {"A": ("Отримувач:", "Платник:"), "B": ("Отримувач:", "Платник:"), "C": ("Отримувач", "Платник")},
}
TITLES = {
    "invoice": ["РАХУНОК НА ОПЛАТУ", "Рахунок на оплату", "РАХУНОК-ФАКТУРА"],
    "delivery_note": ["ВИДАТКОВА НАКЛАДНА", "Видаткова накладна", "ВИДАТКОВА НАКЛАДНА"],
    "act": ["АКТ ЗДАЧІ-ПРИЙМАННЯ РОБІТ (НАДАННЯ ПОСЛУГ)", "Акт надання послуг", "АКТ ВИКОНАНИХ РОБІТ"],
    "ttn": ["ТОВАРНО-ТРАНСПОРТНА НАКЛАДНА", "Товарно-транспортна накладна", "ТОВАРНО-ТРАНСПОРТНА НАКЛАДНА"],
    "payment_order": ["ПЛАТІЖНА ІНСТРУКЦІЯ", "Платіжна інструкція", "ПЛАТІЖНА ІНСТРУКЦІЯ"],
}


def qty_str(q, rng):
    if isinstance(q, int):
        return str(q) if rng.random() < .7 else f"{q},000"
    return f"{q:.3f}".rstrip("0").rstrip(".").replace(".", ",")


class Ctx:
    """Усі дані одного документа + еталонна розмітка."""

    def __init__(self, rng, doc_type, split):
        self.rng, self.doc_type = rng, doc_type
        self.sup = F.company(rng, split)
        self.buy = F.company(rng, split)
        self.number = F.doc_number(rng, doc_type)
        self.date = F.rand_date(rng)
        self.items = [] if doc_type == "payment_order" else F.items(rng, services=(doc_type == "act"))
        if doc_type == "payment_order":
            base = round(rng.uniform(800, 250000), 2)
        else:
            base = round(sum(i["amount"] for i in self.items), 2)
        self.vat_payer = self.sup["vat_payer"]
        self.base = base
        self.vat = round(base * 0.2, 2) if self.vat_payer else 0.0
        self.total = round(base + self.vat, 2)
        self.sep = rng.choice([" ", " ", ""])

    def m(self, x):
        return fmt_money(x, self.sep)

    def truth(self, iban_printed=True):
        return {
            "doc_type": self.doc_type, "number": self.number, "date": self.date.isoformat(),
            "supplier": {"name": self.sup["name"], "edrpou": self.sup["code"],
                         "iban": self.sup["iban"] if iban_printed else None},
            "buyer": {"name": self.buy["name"], "edrpou": self.buy["code"]},
            "items": self.items, "total_without_vat": self.base, "vat": self.vat, "total": self.total,
        }


def code_label(c):
    return "РНОКПП" if len(c["code"]) == 10 else "ЄДРПОУ"


def party_lines(c, with_bank=True, rng=None, short=False):
    lines = [f"Код за {code_label(c)} {c['code']}" if rng.random() < .5 else f"{code_label(c)}: {c['code']}"]
    if with_bank:
        iban = format_iban(c["iban"]) if rng.random() < .5 else c["iban"]
        lines.append(f"IBAN {iban}" if rng.random() < .5 else f"р/р {iban}")
        lines.append(f"у банку {c['bank']}" + (f", МФО {c['mfo']}" if rng.random() < .5 else ""))
    if not short:
        lines.append(f"Адреса: {c['address']}")
        if c["ipn"] and rng.random() < .6:
            lines.append(f"ІПН {c['ipn']}")
        if rng.random() < .5:
            lines.append(f"тел. {c['phone']}")
    return lines


def items_table(p, ctx, layout, size):
    rng = ctx.rng
    vat = "без ПДВ" if ctx.vat_payer else ""
    if layout == "A":
        heads = ["№", "Найменування", "Од.", "К-сть", f"Ціна {vat}".strip(), f"Сума {vat}".strip()]
        fr = [4, 40, 7, 8, 13, 15]
    elif layout == "B":
        heads = ["№", "Товар / послуга", "Кількість", "Од. вим.", "Ціна, грн", "Сума, грн"]
        fr = [4, 40, 9, 8, 13, 15]
    else:
        heads = ["№ з/п", "Найменування товару (робіт, послуг)", "Од. виміру", "Кіль-кість", "Ціна за од., грн", "Вартість, грн"]
        fr = [6, 38, 9, 9, 13, 15]
    rows = []
    for k, it in enumerate(ctx.items, 1):
        q = qty_str(it["qty"], rng)
        if layout == "B":
            rows.append([k, it["name"], q, it["unit"], ctx.m(it["price"]), ctx.m(it["amount"])])
        else:
            rows.append([k, it["name"], it["unit"], q, ctx.m(it["price"]), ctx.m(it["amount"])])
    aligns = ["center", "left", "center", "right", "right", "right"]
    if layout == "B":
        aligns = ["center", "left", "right", "center", "right", "right"]
    style = {"A": "grid", "B": "lines", "C": "grid"}[layout]
    p.table(heads, rows, fr, size=size, style=style, aligns=aligns,
            header_fill=(225, 225, 225) if layout != "A" else None, zebra=(layout == "C"))


def totals(p, ctx, layout, size):
    rng = ctx.rng
    if ctx.vat_payer:
        rows = [("Разом без ПДВ:", ctx.m(ctx.base)), ("ПДВ 20%:", ctx.m(ctx.vat)),
                ("Всього з ПДВ:" if rng.random() < .6 else "Усього до сплати:", ctx.m(ctx.total))]
    else:
        rows = [("Разом:", ctx.m(ctx.base)), ("ПДВ:", "без ПДВ" if rng.random() < .5 else "0,00"),
                ("Всього до сплати:", ctx.m(ctx.total))]
    p.y += 8
    if layout == "C":
        x0 = p.x1 - 520
        for lab, val in rows:
            p.box(x0, p.y, p.x1, p.y + int(size * 1.6), w=2)
            p.text(x0 + 10, p.y + 6, lab, size, True)
            p.text(p.x1 - 10, p.y + 6, val, size, True, anchor="ra")
            p.y += int(size * 1.6)
    else:
        for lab, val in rows:
            p.text(p.x1 - 230, p.y, lab, size, True, anchor="ra")
            p.text(p.x1 - 5, p.y, val, size, layout == "A", anchor="ra")
            p.y += int(size * 1.35)
    p.y += 10
    n = len(ctx.items)
    words = amount_in_words(ctx.total)
    vat_txt = f", у т.ч. ПДВ: {ctx.m(ctx.vat)} грн." if ctx.vat_payer else ", без ПДВ."
    if rng.random() < .5:
        p.para(f"Всього найменувань {n}, на суму {ctx.m(ctx.total)} грн.", size)
    p.para(words + vat_txt, size, bold=layout != "B")


def signatures(p, ctx, left, right, size, stamp_party=None):
    rng = ctx.rng
    p.y += 30
    y = p.y
    mid = (p.x0 + p.x1) // 2
    p.text(p.x0, y, left, size, True)
    p.hline(y + 60, p.x0, mid - 60, w=1)
    p.text(p.x0, y + 66, ctx.sup["director"], size - 2)
    p.text(mid + 20, y, right, size, True)
    p.hline(y + 60, mid + 20, p.x1, w=1)
    p.text(mid + 20, y + 66, ctx.buy["director"], size - 2)
    if rng.random() < .85:
        p.signature(p.x0 + 40, y + 45)
    if rng.random() < .6:
        p.signature(mid + 60, y + 45)
    sp = stamp_party or ctx.sup
    if rng.random() < .8:
        cx = p.x0 + rng.randint(150, 330)
        cy = y + rng.randint(10, 110)
        p.stamp(cx, cy, sp["name"].replace("«", "").replace("»", "").replace('"', ""), f"Код\n{sp['code']}")
    p.y = y + 110


def header_title(p, ctx, layout, title, size):
    rng = ctx.rng
    dstyle = {"A": rng.choice(["words", "dots"]), "B": rng.choice(["dots", "words"]), "C": "quotes"}[layout]
    dtxt = F.date_text(ctx.date, dstyle)
    if layout == "A":
        p.para(f"{title} № {ctx.number}", size + 10, bold=True, align="center")
        p.para(f"від {dtxt}", size + 2, bold=True, align="center")
    elif layout == "B":
        p.text(p.x0, p.y, title, size + 12, True)
        p.y += int((size + 12) * 1.3)
        p.text(p.x0, p.y, f"№ {ctx.number}  від {dtxt}", size + 2, True)
        p.y += int(size * 1.5)
        p.hline(w=3)
        p.y += 12
    else:
        y0 = p.y
        p.y += 10
        p.para(title, size + 8, bold=True, align="center")
        p.para(f"№ {ctx.number}", size + 4, bold=True, align="center")
        p.para(dtxt, size, align="center")
        p.box(p.x0 + 150, y0, p.x1 - 150, p.y + 6, w=3)
        p.y += 10
    p.y += 14


def parties_block(p, ctx, layout, labels, size, bank_sup=True, bank_buy=False):
    rng = ctx.rng
    ls, lb = labels
    if layout == "A":
        for lab, c, bank in ((ls, ctx.sup, bank_sup), (lb, ctx.buy, bank_buy)):
            lw = 250
            p.labeled(lab, c["name"], size, label_w=lw, bold_value=True)
            for line in party_lines(c, bank, rng):
                p.labeled("", line, size, label_w=lw)
            p.y += 8
    elif layout == "B":
        mid = (p.x0 + p.x1) // 2
        y0 = p.y
        ys = []
        for k, (lab, c, bank) in enumerate(((ls, ctx.sup, bank_sup), (lb, ctx.buy, bank_buy))):
            p.y = y0
            xa, xb = (p.x0, mid - 20) if k == 0 else (mid + 20, p.x1)
            p.text(xa, p.y, lab, size, True)
            p.y += int(size * 1.35)
            p.para(c["name"], size, bold=True, x0=xa, x1=xb)
            for line in party_lines(c, bank, rng):
                p.para(line, size - 1, x0=xa, x1=xb)
            ys.append(p.y)
        p.y = max(ys) + 10
    else:
        lw = 290
        for lab, c, bank in ((ls, ctx.sup, bank_sup), (lb, ctx.buy, bank_buy)):
            y0 = p.y
            p.y += 6
            p.para(c["name"], size, bold=True, x0=p.x0 + lw + 10, x1=p.x1 - 8)
            for line in party_lines(c, bank, rng):
                p.para(line, size - 1, x0=p.x0 + lw + 10, x1=p.x1 - 8)
            p.y += 4
            p.box(p.x0, y0, p.x1, p.y, w=2)
            p.d.line([(p.x0 + lw, y0), (p.x0 + lw, p.y)], fill=(20, 20, 25), width=2)
            p.text(p.x0 + 10, y0 + 8, lab, size, True)
        p.y += 12


# ======================================================================= типи документів

def render_invoice(ctx, layout, family):
    p = Page(family, ctx.rng)
    rng, size = ctx.rng, rng_size(ctx.rng)
    if layout == "C" or rng.random() < .3:
        p.logo(p.x0, p.y, ctx.sup["name"].split(" ", 1)[1][:28])
        p.y += 70
    header_title(p, ctx, layout, TITLES["invoice"][{"A": 0, "B": 1, "C": 2}[layout] if layout != "A" else rng.choice([0, 0, 2])], size)
    parties_block(p, ctx, layout, LABELS["invoice"][layout], size, bank_sup=True, bank_buy=rng.random() < .3)
    if rng.random() < .5:
        p.para(f"Договір: № {rng.randint(1, 400)}/{ctx.date.year % 100} від {F.date_text(F.rand_date(rng), 'dots')}", size)
    p.y += 8
    items_table(p, ctx, layout, size - 1)
    totals(p, ctx, layout, size)
    if rng.random() < .5:
        p.para(f"Рахунок дійсний до сплати протягом {rng.choice([3, 5, 7, 10])} банківських днів.", size - 2)
    signatures(p, ctx, "Виписав(ла):", "Директор:" if rng.random() < .5 else "Бухгалтер:", size)
    return p, ctx.truth(True)


def render_delivery(ctx, layout, family):
    p = Page(family, ctx.rng)
    rng, size = ctx.rng, rng_size(ctx.rng)
    header_title(p, ctx, layout, TITLES["delivery_note"][{"A": 0, "B": 1, "C": 2}[layout]], size)
    parties_block(p, ctx, layout, LABELS["delivery_note"][layout], size, bank_sup=True, bank_buy=rng.random() < .4)
    p.para(f"Договір: {rng.choice(['основний договір', 'договір поставки'])} № {rng.randint(1, 900)} від {F.date_text(F.rand_date(rng), 'dots')}", size - 1)
    if rng.random() < .6:
        p.para(f"Замовлення: без замовлення" if rng.random() < .5 else f"Замовлення № {rng.randint(100, 9999)}", size - 1)
    p.y += 8
    items_table(p, ctx, layout, size - 1)
    totals(p, ctx, layout, size)
    p.para(f"Місце складання: {ctx.sup['address'].split(', ')[1]}", size - 2)
    signatures(p, ctx, "Від постачальника*", "Отримав(ла)", size)
    p.para("* Відповідальний за здійснення господарської операції і правильність її оформлення", 15)
    return p, ctx.truth(True)


def render_act(ctx, layout, family):
    p = Page(family, ctx.rng)
    rng, size = ctx.rng, rng_size(ctx.rng)
    header_title(p, ctx, layout, TITLES["act"][{"A": 0, "B": 1, "C": 2}[layout]], size)
    city = ctx.sup["address"].split(", ")[1]
    p.para(f"{city}", size, align="left")
    p.y += 4
    s, b = ctx.sup, ctx.buy
    p.para(f"Ми, що нижче підписалися, представник Замовника {b['name']} {b['director']}, з одного боку, "
           f"і представник Виконавця {s['name']} {s['director']}, з іншого боку, склали цей акт про те, "
           f"що на підставі наведених документів: договір № {rng.randint(1, 500)} від {F.date_text(F.rand_date(rng), 'dots')} "
           f"Виконавцем були виконані такі роботи (надані такі послуги):", size, gap=1.3)
    p.y += 10
    items_table(p, ctx, layout, size - 1)
    totals(p, ctx, layout, size)
    p.para("Сторони претензій щодо обсягу, якості та строків виконання робіт (надання послуг) не мають.", size - 1)
    p.y += 10
    parties_block(p, ctx, layout, LABELS["act"][layout], size - 1, bank_sup=True, bank_buy=rng.random() < .5)
    signatures(p, ctx, "Від Виконавця:", "Від Замовника:", size)
    return p, ctx.truth(True)


def render_ttn(ctx, layout, family):
    p = Page(family, ctx.rng)
    rng, size = ctx.rng, rng_size(ctx.rng) - 1
    if rng.random() < .7:
        p.para("Додаток 7 до Правил перевезень вантажів автомобільним транспортом в Україні", 15, align="right")
    header_title(p, ctx, layout, TITLES["ttn"][{"A": 0, "B": 1, "C": 2}[layout]], size)
    carrier = F.company(rng, "train" if rng.random() < .5 else "val")
    plate = f"{rng.choice(['АА', 'ВС', 'КА', 'АІ', 'ВН', 'ХА'])}{rng.randint(1000, 9999)}{rng.choice(['АВ', 'КМ', 'ЕР', 'ІТ'])}"
    p.labeled("Автомобіль:", f"{rng.choice(['DAF XF', 'MAN TGX', 'Volvo FH', 'Renault T', 'Iveco Daily'])}, {plate}", size)
    p.labeled("Автомобільний перевізник:", f"{carrier['name']}, {code_label(carrier)} {carrier['code']}", size)
    p.labeled("Водій:", F.person(rng, False)[0], size)
    p.labeled("Замовник:", rng.choice([ctx.buy["name"], ctx.sup["name"]]), size)
    p.y += 6
    for lab, c in zip(LABELS["ttn"][layout], (ctx.sup, ctx.buy)):
        p.labeled(lab if lab.endswith(":") else lab + ":", f"{c['name']}, {code_label(c)} {c['code']}, {c['address']}", size)
    p.labeled("Пункт навантаження:", ctx.sup["address"], size)
    p.labeled("Пункт розвантаження:", ctx.buy["address"], size)
    p.labeled("Вантаж наданий для перевезення у стані,", "що відповідає правилам перевезень", size - 2)
    p.y += 8
    p.para("ВІДОМОСТІ ПРО ВАНТАЖ", size, bold=True, align="center")
    items_table(p, ctx, layout, size - 1)
    totals(p, ctx, layout, size)
    signatures(p, ctx, "Здав (відповідальна особа вантажовідправника)", "Прийняв (водій)", size - 1)
    return p, ctx.truth(False)


def render_payment(ctx, layout, family):
    p = Page(family, ctx.rng)
    rng, size = ctx.rng, rng_size(ctx.rng) + 1
    header_title(p, ctx, layout, TITLES["payment_order"][{"A": 0, "B": 1, "C": 2}[layout]], size)
    recv, payer = ctx.sup, ctx.buy
    p.y += 6
    lw = 330

    def block(lab, c):
        y0 = p.y
        p.labeled(lab, c["name"], size, label_w=lw, bold_value=True)
        p.labeled("Код платника:" if lab.startswith("Плат") else "Код отримувача:", c["code"], size, label_w=lw)
        p.labeled("IBAN:", format_iban(c["iban"]) if rng.random() < .5 else c["iban"], size, label_w=lw)
        p.labeled("Банк:", c["bank"], size, label_w=lw)
        if layout != "A":
            p.box(p.x0 - 8, y0 - 6, p.x1 + 4, p.y + 2, w=2)
        p.y += 18

    first, second = ((("Платник:", payer), ("Отримувач:", recv)) if layout != "B" else
                     (("Отримувач:", recv), ("Платник:", payer)))
    block(*first)
    block(*second)
    p.labeled("Сума:", f"{ctx.m(ctx.total)} грн", size + 2, label_w=lw, bold_value=True)
    p.labeled("Сума прописом:", amount_in_words(ctx.total), size, label_w=lw)
    goods = rng.choice(["товар", "товари", "послуги", "роботи", "будматеріали", "обладнання"])
    ref = f"рах. № {F.doc_number(rng, 'invoice')} від {F.date_text(F.rand_date(rng), 'dots')}"
    vat = f"у т.ч. ПДВ 20% — {ctx.m(ctx.vat)} грн" if ctx.vat_payer else "без ПДВ"
    p.labeled("Призначення платежу:", f"Оплата за {goods} згідно {ref}, {vat}", size, label_w=lw)
    p.y += 20
    p.labeled("Дата валютування:", F.date_text(ctx.date, "dots"), size - 2, label_w=lw)
    signatures(p, ctx, "Підписи платника", "Проведено банком", size, stamp_party=payer)
    return p, ctx.truth(True)


def rng_size(rng):
    return rng.choice([20, 21, 22, 23])


RENDERERS = {"invoice": render_invoice, "delivery_note": render_delivery, "act": render_act,
             "ttn": render_ttn, "payment_order": render_payment}


def make_document(doc_type, layout, split, seed):
    rng = random.Random(seed)
    family = rng.choice(list(__import__("aidocs.generator.render", fromlist=["FAMILIES"]).FAMILIES))
    ctx = Ctx(rng, doc_type, split)
    page, truth = RENDERERS[doc_type](ctx, layout, family)
    meta = {"doc_type": doc_type, "layout": layout, "font": family, "split": split, "seed": seed,
            "n_items": len(ctx.items), "vat_payer": ctx.vat_payer}
    return page.img, truth, meta
