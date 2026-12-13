"""Імітація умов зйомки паперового документа смартфоном / камерою робота.

Рівні складності:
  * scan   — майже ідеальний скан: малий поворот, легке розмиття, JPEG;
  * medium — фото на столі: перспектива, градієнт освітлення, тінь, шум;
  * hard   — сильна перспектива та поворот, глибокі тіні, розмиття руху,
             низька роздільна здатність і сильне JPEG-стиснення.
"""
import random

import cv2
import numpy as np
from PIL import Image

LEVELS = ("scan", "medium", "hard")


def _background(h, w, rng):
    base = np.array(rng.choice([(120, 90, 60), (160, 130, 95), (70, 70, 75), (190, 185, 175), (95, 60, 40),
                                (40, 45, 55), (150, 150, 140)]), np.float32)
    noise = cv2.GaussianBlur(np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, 1, (h // 8, w // 8)).astype(np.float32),
                             (0, 0), 3)
    noise = cv2.resize(noise, (w, h))[..., None]
    grain = np.linspace(0, rng.uniform(3, 12) * np.pi, w)[None, :, None]
    bg = base[None, None, :] + 18 * noise + 8 * np.sin(grain + noise * 2)
    return np.clip(bg, 0, 255)


def _shadow(img, rng, strength):
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.float32)
    pts = np.array([[rng.uniform(-.2, 1.2) * w, rng.uniform(-.2, 1.2) * h] for _ in range(rng.randint(3, 6))], np.int32)
    cv2.fillPoly(mask, [cv2.convexHull(pts)], 1.0)
    mask = cv2.GaussianBlur(mask, (0, 0), rng.uniform(25, 80))
    return img * (1 - strength * mask[..., None])


def _light_gradient(img, rng, amp):
    h, w = img.shape[:2]
    gx, gy = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    a = rng.uniform(0, 2 * np.pi)
    g = 1 + amp * (np.cos(a) * gx + np.sin(a) * gy) / 2
    tint = np.array([rng.uniform(.93, 1.0), rng.uniform(.95, 1.0), rng.uniform(.9, 1.05)], np.float32)
    return img * g[..., None] * tint


def _motion_blur(img, k, angle):
    kern = np.zeros((k, k), np.float32)
    kern[k // 2, :] = 1
    M = cv2.getRotationMatrix2D((k / 2 - .5, k / 2 - .5), angle, 1)
    kern = cv2.warpAffine(kern, M, (k, k))
    kern /= kern.sum()
    return cv2.filter2D(img, -1, kern)


def degrade(pil_img: Image.Image, level: str, seed: int):
    """Повертає (PIL.Image, dict параметрів). Зображення — RGB JPEG-подібне."""
    rng = random.Random(seed)
    np.random.seed(seed % (2 ** 32))
    doc = np.asarray(pil_img.convert("RGB"), np.float32)
    h, w = doc.shape[:2]
    P = {"level": level}

    if level == "scan":
        M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-1.2, 1.2), 1)
        out = cv2.warpAffine(doc, M, (w, h), borderValue=(250, 250, 250))
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, 0.7))
        out += np.random.normal(0, rng.uniform(1, 3), out.shape)
        if rng.random() < .4:
            out = cv2.cvtColor(cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB).astype(np.float32)
        long_side, q = rng.randint(1500, 1754), rng.randint(80, 95)
    else:
        hard = level == "hard"
        # полотно з фоном (стіл) більше за документ
        pad = rng.uniform(.06, .16) if not hard else rng.uniform(.08, .22)
        Hc, Wc = int(h * (1 + 2 * pad)), int(w * (1 + 2 * pad))
        canvas = _background(Hc, Wc, rng)
        jit = rng.uniform(.02, .07) if not hard else rng.uniform(.06, .14)
        ox, oy = pad * w, pad * h
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[ox + rng.uniform(-jit, jit) * w, oy + rng.uniform(-jit, jit) * h] for _ in range(1)] +
                         [[ox + w + rng.uniform(-jit, jit) * w, oy + rng.uniform(-jit, jit) * h]] +
                         [[ox + w + rng.uniform(-jit, jit) * w, oy + h + rng.uniform(-jit, jit) * h]] +
                         [[ox + rng.uniform(-jit, jit) * w, oy + h + rng.uniform(-jit, jit) * h]])
        rot = rng.uniform(-4, 4) if not hard else rng.uniform(-12, 12)
        R = cv2.getRotationMatrix2D((Wc / 2, Hc / 2), rot, 1)
        dst = (np.hstack([dst, np.ones((4, 1), np.float32)]) @ R.T).astype(np.float32)
        Mp = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(doc, Mp, (Wc, Hc))
        mask = cv2.warpPerspective(np.ones((h, w), np.float32), Mp, (Wc, Hc))[..., None]
        out = warped * mask + canvas * (1 - mask)
        out = _light_gradient(out, rng, rng.uniform(.1, .3) if not hard else rng.uniform(.3, .6))
        if rng.random() < (.5 if not hard else .9):
            out = _shadow(out, rng, rng.uniform(.15, .35) if not hard else rng.uniform(.3, .55))
        if hard and rng.random() < .5:
            out = _motion_blur(out, rng.choice([5, 7, 9]), rng.uniform(0, 180))
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(.5, 1.0) if not hard else rng.uniform(.9, 1.6))
        out += np.random.normal(0, rng.uniform(2, 5) if not hard else rng.uniform(5, 10), out.shape)
        long_side = rng.randint(1500, 1900) if not hard else rng.randint(1100, 1400)
        q = rng.randint(70, 90) if not hard else rng.randint(45, 70)
        P.update(perspective=round(jit, 3), rotation=round(rot, 1))
    out = np.clip(out, 0, 255).astype(np.uint8)
    hh, ww = out.shape[:2]
    s = long_side / max(hh, ww)
    out = cv2.resize(out, (int(ww * s), int(hh * s)), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    out = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    P.update(jpeg_q=q, long_side=long_side)
    return Image.fromarray(out), P
