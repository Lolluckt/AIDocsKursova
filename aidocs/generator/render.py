"""Низькорівневий рендерер сторінки документа (А4, 150 dpi) на основі Pillow:
текст із перенесенням, таблиці, печатки, підписи."""
import math
import os
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# шрифти Windows (Arial, Times New Roman, Calibri, ...); на Linux — шлях до встановлених MS core fonts
FONT_DIR = Path(os.environ.get("AIDOCS_FONT_DIR", "C:/Windows/Fonts"))
FAMILIES = {
    "arial": ("arial.ttf", "arialbd.ttf"),
    "times": ("times.ttf", "timesbd.ttf"),
    "calibri": ("calibri.ttf", "calibrib.ttf"),
    "georgia": ("georgia.ttf", "georgiab.ttf"),
    "cambria": ("cambria.ttc", "cambriab.ttf"),
    "bookman": ("BOOKOS.TTF", "BOOKOSB.TTF"),
}
W, H = 1240, 1754           # А4 @150 dpi
MM = 150 / 25.4             # пікселів у міліметрі
INK = (20, 20, 25)


class Page:
    def __init__(self, family="arial", rng=None):
        self.rng = rng or random.Random()
        self.img = Image.new("RGB", (W, H), (255, 255, 255))
        self.d = ImageDraw.Draw(self.img)
        self.family = family
        self._cache = {}
        self.x0 = int(20 * MM)
        self.x1 = W - int(10 * MM)
        self.y = int(14 * MM)

    # ------------------------------------------------------------- шрифти
    def font(self, size, bold=False):
        key = (size, bold)
        if key not in self._cache:
            fn = FAMILIES[self.family][1 if bold else 0]
            self._cache[key] = ImageFont.truetype(str(FONT_DIR / fn), size)
        return self._cache[key]

    def tw(self, s, size, bold=False):
        return self.font(size, bold).getlength(s)

    # ------------------------------------------------------------- текст
    def text(self, x, y, s, size=22, bold=False, fill=INK, anchor="la"):
        self.d.text((x, y), s, font=self.font(size, bold), fill=fill, anchor=anchor)

    def wrap(self, s, size, width, bold=False):
        words, lines, cur = s.split(" "), [], ""
        for w in words:
            cand = (cur + " " + w).strip()
            if self.tw(cand, size, bold) <= width or not cur:
                cur = cand
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return lines

    def para(self, s, size=22, bold=False, x0=None, x1=None, align="left", gap=1.25, fill=INK):
        x0 = self.x0 if x0 is None else x0
        x1 = self.x1 if x1 is None else x1
        lh = int(size * gap)
        for line in self.wrap(s, size, x1 - x0, bold):
            if align == "center":
                self.text((x0 + x1) / 2, self.y, line, size, bold, fill, anchor="ma")
            elif align == "right":
                self.text(x1, self.y, line, size, bold, fill, anchor="ra")
            else:
                self.text(x0, self.y, line, size, bold, fill)
            self.y += lh
        return self.y

    def labeled(self, label, value, size=22, x0=None, x1=None, label_w=None, bold_value=False):
        """Рядок «Мітка: значення» з перенесенням значення."""
        x0 = self.x0 if x0 is None else x0
        x1 = self.x1 if x1 is None else x1
        lw = label_w or (self.tw(label, size, True) + 12)
        self.text(x0, self.y, label, size, True)
        lines = self.wrap(value, size, x1 - x0 - lw, bold_value)
        for i, line in enumerate(lines):
            self.text(x0 + lw, self.y, line, size, bold_value)
            self.y += int(size * 1.25)
        if not lines:
            self.y += int(size * 1.25)

    def hline(self, y=None, x0=None, x1=None, w=2, fill=INK):
        y = self.y if y is None else y
        self.d.line([(x0 or self.x0, y), (x1 or self.x1, y)], fill=fill, width=w)

    def box(self, x0, y0, x1, y1, w=2, fill=None, outline=INK):
        self.d.rectangle([x0, y0, x1, y1], fill=fill, outline=outline, width=w)

    # ------------------------------------------------------------- таблиця
    def table(self, headers, rows, fracs, size=20, style="grid", aligns=None, x0=None, x1=None,
              header_fill=None, zebra=False, pad=6):
        x0 = self.x0 if x0 is None else x0
        x1 = self.x1 if x1 is None else x1
        total = sum(fracs)
        xs = [x0]
        for f in fracs:
            xs.append(xs[-1] + (x1 - x0) * f / total)
        aligns = aligns or ["left"] * len(headers)
        lh = int(size * 1.22)

        def draw_row(cells, bold, fill=None):
            wrapped = [self.wrap(str(c), size, xs[i + 1] - xs[i] - 2 * pad, bold) for i, c in enumerate(cells)]
            h = max(len(w) for w in wrapped) * lh + 2 * pad
            if fill:
                self.d.rectangle([xs[0], self.y, xs[-1], self.y + h], fill=fill)
            for i, lines in enumerate(wrapped):
                yy = self.y + pad
                for line in lines:
                    a = aligns[i] if not bold else "center"
                    if a == "right":
                        self.text(xs[i + 1] - pad, yy, line, size, bold, anchor="ra")
                    elif a == "center":
                        self.text((xs[i] + xs[i + 1]) / 2, yy, line, size, bold, anchor="ma")
                    else:
                        self.text(xs[i] + pad, yy, line, size, bold)
                    yy += lh
            y_top = self.y
            self.y += h
            if style == "grid":
                for x in xs:
                    self.d.line([(x, y_top), (x, self.y)], fill=INK, width=2)
                self.d.line([(xs[0], self.y), (xs[-1], self.y)], fill=INK, width=2)
            elif style == "lines":
                self.d.line([(xs[0], self.y), (xs[-1], self.y)], fill=(90, 90, 90), width=1)
            return h

        top = self.y
        if style in ("grid", "lines"):
            self.d.line([(xs[0], top), (xs[-1], top)], fill=INK, width=2)
        draw_row(headers, True, header_fill)
        if style == "lines":
            self.d.line([(xs[0], self.y), (xs[-1], self.y)], fill=INK, width=2)
        for k, r in enumerate(rows):
            draw_row(r, False, (238, 238, 238) if zebra and k % 2 else None)
        if style == "lines":
            self.d.line([(xs[0], self.y), (xs[-1], self.y)], fill=INK, width=2)
        return xs

    # ------------------------------------------------------------- печатка та підпис
    def stamp(self, cx, cy, ring_text, center_text, r=95, color=None):
        rng = self.rng
        color = color or (rng.randint(20, 60), rng.randint(40, 80), rng.randint(140, 200))
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        alpha = rng.randint(150, 220)
        col = color + (alpha,)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=4)
        d.ellipse([cx - r + 30, cy - r + 30, cx + r - 30, cy + r - 30], outline=col, width=2)
        f = ImageFont.truetype(str(FONT_DIR / "arialbd.ttf"), 17)
        ring_text = (ring_text.upper() + " * ")[:60]
        n = len(ring_text)
        for i, ch in enumerate(ring_text):
            ang = -math.pi / 2 + 2 * math.pi * i / n
            x, y = cx + (r - 16) * math.cos(ang), cy + (r - 16) * math.sin(ang)
            g = Image.new("RGBA", (24, 24), (0, 0, 0, 0))
            ImageDraw.Draw(g).text((12, 12), ch, font=f, fill=col, anchor="mm")
            g = g.rotate(-math.degrees(ang) - 90, resample=Image.BICUBIC)
            layer.alpha_composite(g, (int(x - 12), int(y - 12)))
        fc = ImageFont.truetype(str(FONT_DIR / "arialbd.ttf"), 16)
        for k, line in enumerate(center_text.split("\n")):
            d.text((cx, cy - 10 + 20 * k), line, font=fc, fill=col, anchor="mm")
        layer = layer.rotate(rng.uniform(-25, 25), center=(cx, cy), resample=Image.BICUBIC)
        self.img.paste(layer, (0, 0), layer)

    def signature(self, x, y, w=150):
        rng = self.rng
        pts, cx, cy = [], x, y
        for i in range(rng.randint(14, 24)):
            cx += rng.uniform(3, w / 12)
            cy = y + rng.uniform(-22, 22) * math.sin(i * rng.uniform(0.8, 1.6))
            pts.append((cx, cy))
        col = (rng.randint(10, 40), rng.randint(20, 50), rng.randint(90, 140))
        self.d.line(pts, fill=col, width=rng.randint(2, 3), joint="curve")
        self.d.line([(x + 5, y + 18), (cx + 10, y + rng.uniform(-10, 14))], fill=col, width=2)

    def logo(self, x, y, text, size=46):
        rng = self.rng
        col = rng.choice([(180, 30, 40), (20, 90, 160), (30, 120, 60), (200, 120, 0), (90, 40, 140)])
        if rng.random() < 0.5:
            self.d.ellipse([x, y, x + size, y + size], fill=col)
        else:
            self.d.polygon([(x, y + size), (x + size / 2, y), (x + size, y + size)], fill=col)
        self.d.text((x + size + 12, y + size / 2), text, font=self.font(26, True), fill=col, anchor="lm")
