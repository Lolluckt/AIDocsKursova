"""Побудова синтетичного набору даних.

  train : 1200 зображень, верстки A/B, контрагенти пулу train, рівні зйомки 30/40/30 %
  val   :  100 зображень, верстки A/B, контрагенти пулу val
  test  :  150 зображень, верстка C (не бачена під час навчання), контрагенти пулу test,
           рівні зйомки scan/medium/hard порівну
  test_seen : 75 зображень, верстки A/B, контрагенти пулу test (для аналізу впливу верстки)

Кожен запис JSONL: {"id", "image", "truth", "meta"}.
Запуск:  python -m aidocs.generator.build_dataset
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

from aidocs import DATA
from aidocs.generator.augment import degrade
from aidocs.generator.templates import make_document
from aidocs.schema import DOC_TYPE_LIST

SPLITS = {
    "train": dict(n=1200, layouts="AB", pool="train", levels=[("scan", .3), ("medium", .4), ("hard", .3)], seed0=1_000_000),
    "val": dict(n=100, layouts="AB", pool="val", levels=[("scan", .3), ("medium", .4), ("hard", .3)], seed0=2_000_000),
    "test": dict(n=150, layouts="C", pool="test", levels=[("scan", 1 / 3), ("medium", 1 / 3), ("hard", 1 / 3)], seed0=3_000_000),
    "test_seen": dict(n=75, layouts="AB", pool="test", levels=[("scan", 1 / 3), ("medium", 1 / 3), ("hard", 1 / 3)], seed0=4_000_000),
}


def _job(args):
    split, i, cfg = args
    doc_type = DOC_TYPE_LIST[i % len(DOC_TYPE_LIST)]
    layout = cfg["layouts"][(i // len(DOC_TYPE_LIST)) % len(cfg["layouts"])]
    # рівень зйомки — детерміновано за квотами
    cum, u = 0, ((i * 0.6180339887) % 1)
    level = cfg["levels"][-1][0]
    for name, frac in cfg["levels"]:
        cum += frac
        if u < cum:
            level = name
            break
    seed = cfg["seed0"] + i
    clean, truth, meta = make_document(doc_type, layout, cfg["pool"], seed)
    img, P = degrade(clean, level, seed + 17)
    rel = f"{split}/{split}_{i:05d}.jpg"
    img.save(DATA / rel, quality=95)
    if i < 10:
        clean.save(DATA / f"{split}_clean_examples" / f"{split}_{i:05d}.png")
    meta.update(P)
    return {"id": f"{split}_{i:05d}", "image": rel, "truth": truth, "meta": meta}


def build(split):
    cfg = SPLITS[split]
    (DATA / split).mkdir(parents=True, exist_ok=True)
    (DATA / f"{split}_clean_examples").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(12) as ex:
        recs = list(ex.map(_job, [(split, i, cfg) for i in range(cfg["n"])], chunksize=8))
    with open(DATA / f"{split}.jsonl", "w", encoding="utf8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(split, len(recs))


if __name__ == "__main__":
    for s in (sys.argv[1:] or SPLITS):
        build(s)
