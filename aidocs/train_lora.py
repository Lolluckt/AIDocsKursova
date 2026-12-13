"""LoRA-донавчання Qwen2.5-VL-3B на синтетичних документах.

Приклад:
  python -m aidocs.train_lora --rank 16 --epochs 2 --out models/lora_r16
Адаптується лише мовна частина моделі (q,k,v,o,gate,up,down у model.language_model);
візуальний енкодер заморожено. Втрати рахуються тільки на токенах відповіді (JSON).
"""
import argparse
import json
import math
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, get_cosine_schedule_with_warmup

from aidocs import BASE_MODEL, DATA, ROOT
from aidocs.schema import PROMPT
from aidocs.vlm import resize_to_budget


def target_json(truth):
    return json.dumps(truth, ensure_ascii=False)


class Collator:
    def __init__(self, proc, max_pixels):
        self.proc, self.max_pixels = proc, max_pixels

    def __call__(self, rec, train=True):
        img = Image.open(DATA / rec["image"])
        mp = self.max_pixels
        if train:   # невеликий розкид масштабу як додаткова аугментація
            mp = int(mp * random.uniform(0.8, 1.0))
        img = resize_to_budget(img, mp)
        user = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        full = user + [{"role": "assistant", "content": [{"type": "text", "text": target_json(rec["truth"])}]}]
        t_prompt = self.proc.apply_chat_template(user, add_generation_prompt=True)
        t_full = self.proc.apply_chat_template(full)
        enc = self.proc(text=[t_full], images=[img], return_tensors="pt")
        n_prompt = self.proc(text=[t_prompt], images=[img], return_tensors="pt")["input_ids"].shape[1]
        labels = enc["input_ids"].clone()
        labels[:, :n_prompt] = -100
        enc["labels"] = labels
        return enc


def load(split, n=None, seed=0):
    recs = [json.loads(l) for l in open(DATA / f"{split}.jsonl", encoding="utf8")]
    if n and n < len(recs):
        recs = random.Random(seed).sample(recs, n)
    return recs


@torch.no_grad()
def val_loss(model, coll, recs):
    model.eval()
    tot = cnt = 0.0
    for r in recs:
        b = coll(r, train=False).to("cuda")
        out = model(**b)
        k = int((b["labels"] != -100).sum())
        tot += out.loss.item() * k
        cnt += k
    model.train()
    return tot / cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=None)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--n_train", type=int, default=None)
    ap.add_argument("--max_pixels", type=int, default=1280 * 28 * 28)
    ap.add_argument("--eval_every", type=int, default=50, help="оптимізаційних кроків")
    ap.add_argument("--n_val", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    out_dir = ROOT / a.out
    out_dir.mkdir(parents=True, exist_ok=True)

    proc = AutoProcessor.from_pretrained(str(BASE_MODEL))
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(BASE_MODEL), dtype=torch.bfloat16, device_map="cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha or 2 * a.rank, lora_dropout=0.05, bias="none",
                     target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
                     task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"trainable {n_tr / 1e6:.2f}M of {n_all / 1e6:.0f}M ({100 * n_tr / n_all:.2f}%)", flush=True)

    train = load("train", a.n_train, a.seed)
    val = load("val", a.n_val, 0)
    coll = Collator(proc, a.max_pixels)
    total_micro = int(len(train) * a.epochs)
    total_steps = math.ceil(total_micro / a.accum)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    sch = get_cosine_schedule_with_warmup(opt, int(0.05 * total_steps), total_steps)
    log = {"args": vars(a), "trainable_params": n_tr, "total_params": n_all, "train": [], "val": []}
    log["val"].append({"step": 0, "loss": val_loss(model, coll, val)})
    print("val0", log["val"][-1], flush=True)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    order, micro, step, run_loss = [], 0, 0, []
    while micro < total_micro:
        if not order:
            order = list(range(len(train)))
            random.shuffle(order)
        b = coll(train[order.pop()]).to("cuda")
        loss = model(**b).loss / a.accum
        loss.backward()
        run_loss.append(loss.item() * a.accum)
        micro += 1
        if micro % a.accum == 0 or micro == total_micro:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            log["train"].append({"step": step, "epoch": micro / len(train), "loss": sum(run_loss) / len(run_loss),
                                 "lr": sch.get_last_lr()[0], "time": time.time() - t0})
            run_loss = []
            if step % 10 == 0:
                print(log["train"][-1], flush=True)
            if step % a.eval_every == 0 or step == total_steps:
                log["val"].append({"step": step, "loss": val_loss(model, coll, val), "time": time.time() - t0})
                print("VAL", log["val"][-1], flush=True)
                json.dump(log, open(out_dir / "train_log.json", "w"), indent=1)
    log["train_time_s"] = time.time() - t0
    log["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
    model.save_pretrained(str(out_dir))
    json.dump(log, open(out_dir / "train_log.json", "w"), indent=1)
    print("done", log["train_time_s"], log["peak_vram_gb"], flush=True)


if __name__ == "__main__":
    main()
