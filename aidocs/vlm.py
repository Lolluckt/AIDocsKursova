"""Конвеєр на основі vision-language моделі Qwen2.5-VL.

Режими:
  * VLM zero-shot          — модель без донавчання, зображення -> JSON;
  * VLM + LoRA             — з адаптером, донавченим на синтетичних даних;
  * OCR + LLM              — текст Tesseract -> та сама модель у текстовому режимі;
  * будь-який з них + шар валідації з повторним запитом.
"""
import math
import time

import torch
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

from aidocs import BASE_MODEL
from aidocs.schema import PROMPT, TEXT_PROMPT
from aidocs.validation import coerce, parse_json, repair_prompt, review_flags, validate

PATCH = 28


def resize_to_budget(img: Image.Image, max_pixels: int) -> Image.Image:
    """Масштабує зображення так, щоб w*h <= max_pixels, а сторони були кратні 28."""
    img = img.convert("RGB")
    w, h = img.size
    s = min(1.0, math.sqrt(max_pixels / (w * h)))
    nw, nh = max(PATCH, int(w * s) // PATCH * PATCH), max(PATCH, int(h * s) // PATCH * PATCH)
    return img.resize((nw, nh), Image.BICUBIC) if (nw, nh) != (w, h) else img


class VLMExtractor:
    def __init__(self, adapter=None, quant=None, max_pixels=1024 * 28 * 28, max_new_tokens=1024, base=BASE_MODEL):
        kw = {"dtype": torch.bfloat16, "device_map": "cuda"}
        if quant == "nf4":
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.bfloat16,
                                                           bnb_4bit_use_double_quant=True)
        elif quant == "int8":
            kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        torch.cuda.reset_peak_memory_stats()
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(base), **kw)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, str(adapter))
            if quant is None:
                self.model = self.model.merge_and_unload()
        self.model.eval()
        self.proc = AutoProcessor.from_pretrained(str(base))
        self.proc.tokenizer.padding_side = "left"
        self.max_pixels = max_pixels
        self.max_new_tokens = max_new_tokens

    # ---------------------------------------------------------------- генерація
    @torch.inference_mode()
    def _generate(self, convs, images=None):
        texts = [self.proc.apply_chat_template(c, add_generation_prompt=True) for c in convs]
        kw = {"text": texts, "padding": True, "return_tensors": "pt"}
        if images:
            kw["images"] = images
        inputs = self.proc(**kw).to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False, repetition_penalty=1.0)
        gen = out[:, inputs["input_ids"].shape[1]:]
        return self.proc.batch_decode(gen, skip_special_tokens=True), int(gen.ne(self.proc.tokenizer.pad_token_id).sum())

    @staticmethod
    def _conv_image(prompt):
        return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]

    def extract_images(self, imgs):
        imgs = [resize_to_budget(i, self.max_pixels) for i in imgs]
        texts, ntok = self._generate([self._conv_image(PROMPT) for _ in imgs], imgs)
        return texts, imgs, ntok

    def extract_texts(self, ocr_texts):
        convs = [[{"role": "user", "content": [{"type": "text", "text": TEXT_PROMPT + t[:6000]}]}] for t in ocr_texts]
        texts, ntok = self._generate(convs)
        return texts, ntok

    def repair(self, img, raw, issues):
        conv = self._conv_image(PROMPT)
        conv.append({"role": "assistant", "content": [{"type": "text", "text": raw}]})
        conv.append({"role": "user", "content": [{"type": "text", "text": repair_prompt(coerce(parse_json(raw)), issues)}]})
        texts, _ = self._generate([conv], [img])
        return texts[0]

    # ---------------------------------------------------------------- повний конвеєр
    def run_batch(self, imgs, validate_and_repair=False):
        """imgs: список PIL. Повертає список (doc, info)."""
        t0 = time.perf_counter()
        raws, rimgs, ntok = self.extract_images(imgs)
        t_first = (time.perf_counter() - t0) / len(imgs)
        res = []
        for raw, img in zip(raws, rimgs):
            t1 = time.perf_counter()
            doc = coerce(parse_json(raw))
            info = {"raw": raw, "repaired": False, "latency": t_first}
            if validate_and_repair:
                issues = validate(doc)
                info["issues_before"] = [f for f, _ in issues]
                if issues:
                    raw2 = self.repair(img, raw, issues)
                    doc2 = coerce(parse_json(raw2))
                    if len(validate(doc2)) < len(issues):
                        doc, info["repaired"], info["raw_repair"] = doc2, True, raw2
                info["review_flags"] = review_flags(doc)
                info["latency"] += time.perf_counter() - t1
            res.append((doc, info))
        return res

    def run_ocr_llm(self, ocr_texts):
        t0 = time.perf_counter()
        raws, _ = self.extract_texts(ocr_texts)
        lat = (time.perf_counter() - t0) / len(ocr_texts)
        return [(coerce(parse_json(r)), {"raw": r, "latency": lat}) for r in raws]
