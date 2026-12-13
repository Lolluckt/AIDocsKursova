# AI Docs — інтелектуальний робот для опрацювання паперових документів

Курсова робота з дисципліни «Нейротехнології та нейрокомп’ютерні системи».
Виконав: Блінов Єгор Миколайович, ІК-61мп.

Робот виявляє і фотографує паперовий первинний документ, vision-language модель **Qwen2.5-VL-3B + LoRA**
визначає тип документа (рахунок, видаткова накладна, акт, ТТН, платіжна інструкція) та вилучає реквізити у JSON,
шар валідації перевіряє ЄДРПОУ/РНОКПП, IBAN і арифметику сум, а міні-ERP створює чернетку документа.

## Структура

```
aidocs/            ядро
  schema.py        типи документів, JSON-схема реквізитів, промпти
  vlm.py           конвеєр Qwen2.5-VL (zero-shot / LoRA) зі структурованим виводом
  validation.py    валідація реквізитів і повторний запит до моделі
  robot.py         модуль робота: виявлення аркуша в кадрі, оцінка якості, вирівнювання
  baseline.py      базове рішення Tesseract OCR + регулярні вирази
  train_lora.py    LoRA-донавчання
  metrics.py       метрики якості
  requisites.py    генерація та перевірка ЄДРПОУ/РНОКПП, IBAN
  generator/       генератор синтетичних документів (5 типів × 3 верстки) з фото-аугментацією
erp/               міні-ERP: FastAPI + SQLAlchemy (PostgreSQL / SQLite), веб-інтерфейс із камерою
```

## Моделі

Моделі в репозиторій не входять через розмір; їх треба покласти в `models/`:

```
models/Qwen2.5-VL-3B-Instruct/   базова модель (~7 ГБ)
models/lora_r16_n1200/           LoRA-адаптер (adapter_config.json + adapter_model.safetensors, розділ Releases)
models/tessdata/                 ukr.traineddata (необов’язково, для baseline)
```

```powershell
python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen2.5-VL-3B-Instruct', local_dir='models/Qwen2.5-VL-3B-Instruct')"
```

## Запуск у Docker (рекомендовано)

Потрібні Docker Desktop (WSL 2) і відеокарта NVIDIA з ≥ 10 ГБ пам’яті.

```powershell
docker compose up --build
```

Відкрити http://localhost:8000 → «Увімкнути камеру» → «Автозйомка» (або «Файл…»).
Піднімаються два контейнери: застосунок і PostgreSQL. Перший запит триває довше — завантажується модель.

* Вкладка «Довідники»: контрагенти, банки (за МФО з IBAN), номенклатура. Контрагент, якого немає в довіднику,
  додається автоматично зі статусом «не перевірено», а в чернетці з’являється попередження.
* Демо-режим (`AIDOCS_DEMO=1`, увімкнено в `docker-compose.yml`): початковий довідник на 60 контрагентів
  і кнопка «Скинути демо», що очищає журнал і повертає початкові довідники.
* Без GPU (лише baseline): `$env:AIDOCS_ENGINE="baseline"; docker compose up` і прибрати блок `deploy` у `docker-compose.yml`.
* Інший порт: `$env:PORT=8080; docker compose up`.
* Зупинити: `docker compose down` (база зберігається в томі `pgdata`; `down -v` — видалити й її).

## Запуск без Docker

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python -m pip install -r requirements.txt
winget install UB-Mannheim.TesseractOCR
.venv\Scripts\python -m uvicorn erp.app:app --port 8000
```

Без `DATABASE_URL` використовується SQLite (`erp/erp.db`).

## Набір даних і навчання

```powershell
.venv\Scripts\python -m aidocs.generator.build_dataset        # train 1200 / val 100 / test 150 / test_seen 75
.venv\Scripts\python -m aidocs.train_lora --rank 16 --epochs 1 --out models/lora_r16_n1200
```

Генератор використовує шрифти Windows (Arial, Times New Roman, Calibri, Georgia, Cambria та ін.);
на Linux вкажіть каталог зі шрифтами через `AIDOCS_FONT_DIR`. Навчання: ~75 хв на RTX 5060 Ti 16 ГБ.
