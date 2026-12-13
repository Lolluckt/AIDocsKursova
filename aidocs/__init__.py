"""AI Docs — модуль інтелектуального опрацювання паперових первинних документів.

Пакет містить:
  * schema      — перелік типів документів і JSON-схему реквізитів;
  * requisites  — генерація та перевірка ЄДРПОУ/РНОКПП, IBAN, сум прописом;
  * generator   — синтетичний генератор документів із фото-аугментацією;
  * baseline    — базове рішення Tesseract OCR + ключові слова + регулярні вирази;
  * vlm         — конвеєр на основі Qwen2.5-VL (zero-shot / LoRA, OCR+LLM);
  * validation  — шар валідації реквізитів і повторного запиту;
  * metrics     — метрики якості;
  * robot       — модуль «робота»: виявлення документа в кадрі, оцінка якості, вирівнювання.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
BASE_MODEL = MODELS / "Qwen2.5-VL-3B-Instruct"
TESSDATA = MODELS / "tessdata"
