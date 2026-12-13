"""Модуль «робота» — сприйняття документа в кадрі камери.

Робот (стаціонарна камера над робочою зоною, камера смартфона або маніпулятора)
у циклі отримує кадри, виявляє в них аркуш паперу, оцінює якість кадру та,
коли документ повністю в кадрі й зображення різке, «фотографує» його:
вирівнює перспективу і передає в модуль AI Docs.

Алгоритм виявлення — класичний CV (OpenCV): аркуш світліший за фон →
порогування за Оцу + морфологія → найбільший контур → апроксимація
чотирикутником → перспективне перетворення до пропорцій A4.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

A4 = 297 / 210


@dataclass
class FrameQuality:
    found: bool
    area_ratio: float
    sharpness: float
    brightness: float
    ready: bool
    reason: str


def _order(pts):
    pts = pts.reshape(4, 2).astype(np.float32)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]])


def find_document(rgb: np.ndarray):
    """Повертає 4 кути аркуша (TL, TR, BR, BL) у координатах зображення або None."""
    h, w = rgb.shape[:2]
    scale = 800 / max(h, w)
    small = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    # папір: світлий і мало насичений
    paper = ((hsv[..., 1] < 60) & (gray > np.percentile(gray, 35))).astype(np.uint8) * 255
    paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    paper = cv2.morphologyEx(paper, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    # Якщо краї кадру переважно світлі та ненасичені — це скан/кадр без фону: вирівнювання не потрібне
    bright = ((hsv[..., 1] < 60) & (gray > 170)).astype(np.uint8)
    b = 6
    border = np.concatenate([bright[:b].ravel(), bright[-b:].ravel(), bright[:, :b].ravel(), bright[:, -b:].ravel()])
    if border.mean() > 0.6:
        return None
    cnts, _ = cv2.findContours(paper, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c) / (small.shape[0] * small.shape[1])
    if area < 0.2:
        return None
    if area > 0.97:          # аркуш займає весь кадр (скан) — вирівнювання не потрібне
        return None
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    for eps in (0.02, 0.03, 0.04, 0.06):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            break
    else:
        rect = cv2.minAreaRect(hull)
        approx = cv2.boxPoints(rect)
    return _order(np.asarray(approx)) / scale


def rectify(img: Image.Image, out_long=1754):
    """Вирівнює документ на фото. Повертає (PIL.Image, знайдено_чи_ні)."""
    rgb = np.asarray(img.convert("RGB"))
    quad = find_document(rgb)
    if quad is None:
        return img, False
    tl, tr, br, bl = quad
    wq = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    hq = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    if hq >= wq:
        H = out_long
        W = int(round(H / A4))
    else:
        W = out_long
        H = int(round(W / A4))
    dst = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    M = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    warped = cv2.warpPerspective(rgb, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(warped), True


def frame_quality(img: Image.Image, min_area=0.25, min_sharp=60.0) -> FrameQuality:
    """Оцінка кадру для автоматичного «спуску затвора» робота."""
    rgb = np.asarray(img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    sharp = float(cv2.Laplacian(cv2.resize(gray, (800, max(1, int(800 * gray.shape[0] / gray.shape[1])))), cv2.CV_64F).var())
    bright = float(gray.mean())
    quad = find_document(rgb)
    if quad is None:
        area = 1.0 if bright > 200 else 0.0
        found = area > 0
    else:
        area = float(cv2.contourArea(quad.astype(np.float32)) / (gray.shape[0] * gray.shape[1]))
        found = True
    reason = "ok"
    if not found or area < min_area:
        reason = "документ не знайдено або він замалий у кадрі"
    elif sharp < min_sharp:
        reason = "кадр розмитий"
    elif bright < 70:
        reason = "недостатнє освітлення"
    return FrameQuality(found, round(area, 3), round(sharp, 1), round(bright, 1), reason == "ok", reason)


class DocumentRobot:
    """Цикл робота: кадри -> оцінка -> захоплення стабільного кадру -> вирівнювання."""

    def __init__(self, stable_frames=3):
        self.stable_frames = stable_frames
        self._ok = 0

    def step(self, frame: Image.Image):
        q = frame_quality(frame)
        self._ok = self._ok + 1 if q.ready else 0
        if self._ok >= self.stable_frames:
            self._ok = 0
            doc, _ = rectify(frame)
            return "captured", doc, q
        return "waiting", None, q

    def capture_from_camera(self, device=0, max_frames=300):
        """Захоплення з фізичної камери (USB/вбудованої) через OpenCV."""
        cap = cv2.VideoCapture(device)
        try:
            for _ in range(max_frames):
                ok, bgr = cap.read()
                if not ok:
                    break
                state, doc, q = self.step(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
                if state == "captured":
                    return doc, q
        finally:
            cap.release()
        return None, None
