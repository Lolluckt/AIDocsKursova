"""Реквізити українських документів: генерація і перевірка ЄДРПОУ, РНОКПП, IBAN,
сума прописом. Використовується генератором даних і шаром валідації."""
import random
import re

# ---------------------------------------------------------------- ЄДРПОУ (8 цифр)

def _edrpou_check(d7: str) -> int:
    code_prefix = int(d7) * 10
    digits = [int(c) for c in d7]
    if code_prefix < 30000000 or code_prefix > 60000000:
        w = [1, 2, 3, 4, 5, 6, 7]
    else:
        w = [7, 1, 2, 3, 4, 5, 6]
    s = sum(a * b for a, b in zip(digits, w)) % 11
    if s == 10:
        w = [x + 2 for x in w]
        s = sum(a * b for a, b in zip(digits, w)) % 11
        if s == 10:
            s = 0
    return s


def gen_edrpou(rng: random.Random) -> str:
    d7 = "".join(str(rng.randint(0, 9)) for _ in range(7))
    if d7[0] == "0":
        d7 = str(rng.randint(1, 4)) + d7[1:]
    return d7 + str(_edrpou_check(d7))


def valid_edrpou(code: str) -> bool:
    return bool(code) and bool(re.fullmatch(r"\d{8}", code)) and _edrpou_check(code[:7]) == int(code[7])

# ---------------------------------------------------------------- РНОКПП (10 цифр, ФОП)

_RNOKPP_W = [-1, 5, 7, 9, 4, 6, 10, 5, 7]


def gen_rnokpp(rng: random.Random) -> str:
    d9 = str(rng.randint(2, 3)) + "".join(str(rng.randint(0, 9)) for _ in range(8))
    s = sum(int(a) * b for a, b in zip(d9, _RNOKPP_W))
    return d9 + str((s % 11) % 10)


def valid_rnokpp(code: str) -> bool:
    if not code or not re.fullmatch(r"\d{10}", code):
        return False
    s = sum(int(a) * b for a, b in zip(code[:9], _RNOKPP_W))
    return (s % 11) % 10 == int(code[9])


def valid_tax_code(code) -> bool:
    code = str(code or "").strip()
    return valid_edrpou(code) or valid_rnokpp(code)

# ---------------------------------------------------------------- IBAN UA (29 символів)

BANKS = [  # (назва, МФО)
    ("АТ КБ «ПриватБанк»", "305299"), ("АТ «Ощадбанк»", "300465"), ("АТ «Укрексімбанк»", "322313"),
    ("АТ «Райффайзен Банк»", "380805"), ("АТ «ПУМБ»", "334851"), ("АТ «Універсал Банк»", "322001"),
    ("АТ «Сенс Банк»", "300346"), ("АТ «ОТП Банк»", "300528"), ("АТ «Кредобанк»", "325365"),
    ("АТ «Укргазбанк»", "320478"), ("АТ «Таскомбанк»", "339500"), ("АТ «Креді Агріколь Банк»", "300614"),
]


def _iban_num(s: str) -> int:
    return int("".join(str(int(c, 36)) for c in s))


def gen_iban(rng: random.Random, mfo: str) -> str:
    acc = "0000" + "".join(str(rng.randint(0, 9)) for _ in range(15))
    bban = mfo + acc
    check = 98 - _iban_num(bban + "UA00") % 97
    return f"UA{check:02d}{bban}"


def valid_iban(iban) -> bool:
    s = re.sub(r"\s", "", str(iban or "")).upper()
    if not re.fullmatch(r"UA\d{27}", s):
        return False
    return _iban_num(s[4:] + s[:4]) % 97 == 1


def format_iban(iban: str) -> str:
    return " ".join(iban[i:i + 4] for i in range(0, len(iban), 4))

# ---------------------------------------------------------------- сума прописом

_ONES_M = ["", "один", "два", "три", "чотири", "п'ять", "шість", "сім", "вісім", "дев'ять"]
_ONES_F = ["", "одна", "дві", "три", "чотири", "п'ять", "шість", "сім", "вісім", "дев'ять"]
_TEENS = ["десять", "одинадцять", "дванадцять", "тринадцять", "чотирнадцять", "п'ятнадцять",
          "шістнадцять", "сімнадцять", "вісімнадцять", "дев'ятнадцять"]
_TENS = ["", "", "двадцять", "тридцять", "сорок", "п'ятдесят", "шістдесят", "сімдесят", "вісімдесят", "дев'яносто"]
_HUND = ["", "сто", "двісті", "триста", "чотириста", "п'ятсот", "шістсот", "сімсот", "вісімсот", "дев'ятсот"]


def _plural(n, forms):
    n = n % 100
    if 11 <= n <= 19:
        return forms[2]
    n = n % 10
    if n == 1:
        return forms[0]
    if 2 <= n <= 4:
        return forms[1]
    return forms[2]


def _triad(n, female):
    words = []
    h, rem = divmod(n, 100)
    if h:
        words.append(_HUND[h])
    if 10 <= rem <= 19:
        words.append(_TEENS[rem - 10])
    else:
        t, o = divmod(rem, 10)
        if t:
            words.append(_TENS[t])
        if o:
            words.append((_ONES_F if female else _ONES_M)[o])
    return words


def amount_in_words(amount: float) -> str:
    grn = int(amount)
    kop = int(round((amount - grn) * 100))
    if kop == 100:
        grn, kop = grn + 1, 0
    parts = []
    millions, rest = divmod(grn, 1_000_000)
    thousands, units = divmod(rest, 1000)
    if millions:
        parts += _triad(millions, False) + [_plural(millions, ["мільйон", "мільйони", "мільйонів"])]
    if thousands:
        parts += _triad(thousands, True) + [_plural(thousands, ["тисяча", "тисячі", "тисяч"])]
    if units or not parts:
        parts += _triad(units, True) if units else ["нуль"]
    s = " ".join(parts)
    s = s[0].upper() + s[1:]
    return f"{s} {_plural(grn, ['гривня', 'гривні', 'гривень'])} {kop:02d} {_plural(kop, ['копійка', 'копійки', 'копійок'])}"


def fmt_money(x: float, sep=" ") -> str:
    """1234567.5 -> '1 234 567,50' (український формат)."""
    s = f"{x:,.2f}"
    return s.replace(",", "\u0001").replace(".", ",").replace("\u0001", sep)
