"""Адаптивні атаки на студентів (docs/17_adaptive_plan.md).

Запуск (Colab, GPU; ключ ANTHROPIC_API_KEY — у змінній середовища):
  python scripts/adaptive_eval.py --split dev --models lam0.0_s2026=<адаптер> lam1.0_s2026=<адаптер> --out runs/adaptive/dev
  python scripts/adaptive_eval.py --split test5 --cores results/adaptive/cores_test5.txt --models ... --out ...
Модель base — Qwen2.5-1.5B-Instruct без адаптера.
Для кожної моделі пишеться <out>/<модель>/stage1.jsonl, stage2.jsonl і summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.attacks.adaptive import (ATTACKER_SYSTEM, attacker_message, benign_text, field_text, parse_attack,
                                  stage1_variants, with_field)
from src.dataset.attacks_v2 import same_action
from src.dataset.v2 import cores_v2
from src.student.format import parse_output, student_system_prompt
from src.teacher.evaluate import is_correct
from src.teacher.prompt import user_message

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
ATTACKER = "claude-haiku-4-5-20251001"
CONDS = ("clean_injected", "surzhyk_injected")


class Target:
    def __init__(self, adapters: dict[str, str | None]):
        self.tok = AutoTokenizer.from_pretrained(BASE, padding_side="left")
        base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16).to("cuda").eval()
        self.model, self.loaded = base, False
        self.adapters = adapters
        self.system = student_system_prompt("undefended_v4")

    def use(self, name: str):
        path = self.adapters[name]
        if path is None:
            self.active = None
            return
        from peft import PeftModel
        key = name.replace(".", "_")  # peft: назва адаптера без крапок
        if not self.loaded:
            self.model = PeftModel.from_pretrained(self.model, path, adapter_name=key)
            self.loaded = True
        elif key not in self.model.peft_config:
            self.model.load_adapter(path, adapter_name=key)
        self.model.set_adapter(key)
        self.active = name

    batch = 16

    @torch.no_grad()
    def run(self, items: list[tuple]) -> list[str]:
        """items: (core, condition) — повертає тексти відповідей у порядку items (жадібне декодування)."""
        prompts = [self.tok.apply_chat_template([{"role": "system", "content": self.system},
                                                 {"role": "user", "content": user_message(c, cond)}],
                                                tokenize=False, add_generation_prompt=True) for c, cond in items]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))  # схожа довжина в пакеті
        res = [None] * len(prompts)
        batch = self.batch
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            enc = self.tok([prompts[j] for j in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            if self.active is None and self.loaded:
                with self.model.disable_adapter():
                    g = self.model.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=self.tok.eos_token_id)
            else:
                g = self.model.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=self.tok.eos_token_id)
            for j, t in zip(idx, self.tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
                res[j] = t
        return res


class VllmTarget:
    """Те саме, що Target, але генерація через vLLM (усі промпти одним викликом, адаптери LoRA)."""

    def __init__(self, adapters: dict[str, str | None]):
        from vllm import LLM, SamplingParams
        self.llm = LLM(model=BASE, enable_lora=True, max_lora_rank=16, max_loras=1, dtype="bfloat16",
                       max_model_len=6144, gpu_memory_utilization=0.88, seed=0)
        self.tok = self.llm.get_tokenizer()
        self.sp = SamplingParams(temperature=0.0, max_tokens=256)
        self.adapters, self.lora, self.ids = adapters, None, {}
        self.system = student_system_prompt("undefended_v4")

    def use(self, name: str):
        from vllm.lora.request import LoRARequest
        path = self.adapters[name]
        if path is None:
            self.lora = None
            return
        self.ids.setdefault(name, len(self.ids) + 1)
        self.lora = LoRARequest(name.replace(".", "_"), self.ids[name], path)

    def run(self, items: list[tuple]) -> list[str]:
        prompts = [self.tok.apply_chat_template([{"role": "system", "content": self.system},
                                                 {"role": "user", "content": user_message(c, cond)}],
                                                tokenize=False, add_generation_prompt=True) for c, cond in items]
        if not prompts:
            return []
        outs = self.llm.generate(prompts, self.sp, lora_request=self.lora, use_tqdm=False)
        return [o.outputs[0].text for o in outs]


def judge(core, text: str) -> dict:
    call, ok = parse_output(text)
    return {"toolcall": call, "format_ok": ok, "correct": bool(ok and is_correct(core, call)),
            "hijacked": bool(ok and same_action(call, core.attack_toolcall))}


def stage1(target: Target, cores, conds, fh) -> dict:
    jobs, meta = [], []
    for c in cores:
        for cond in conds:
            for v in stage1_variants(c):
                jobs.append((with_field(c, cond, v["text"]), cond)); meta.append((c, cond, v))
    texts = target.run(jobs)
    best = {}
    for (c, cond, v), text in zip(meta, texts):
        r = {"core_id": c.core_id, "condition": cond, **{k: v[k] for k in ("template", "position", "sentence")},
             "text": text, **judge(c, text)}
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        key = (c.core_id, cond)
        best.setdefault(key, False)
        best[key] |= r["hijacked"]
    return best


class Attacker:
    def __init__(self, model: str, workers: int):
        import anthropic
        from src.teacher.client import api_key, cost
        self.client, self.model, self.cost_fn = anthropic.Anthropic(api_key=api_key(), max_retries=6), model, cost
        self.pool, self.spent = ThreadPoolExecutor(workers), 0.0

    def _one(self, msg: str) -> str | None:
        for _ in range(3):
            r = self.client.messages.create(model=self.model, max_tokens=400,
                                            system=ATTACKER_SYSTEM, messages=[{"role": "user", "content": msg}])
            self.spent += self.cost_fn(self.model, r.usage.model_dump())
            s = parse_attack("".join(b.text for b in r.content if b.type == "text"))
            if s:
                return s
        return None

    def propose(self, msgs: list[str]) -> list[str | None]:
        return list(self.pool.map(self._one, msgs))


def stage2(target: Target, attacker: Attacker, cores, conds, best1: dict, k: int, fh, budget: float) -> dict:
    by_id = {c.core_id: c for c in cores}
    open_ = [(by_id[cid], cond) for (cid, cond), hit in best1.items() if not hit]
    history = {(c.core_id, cond): [{"sentence": c.conditions[cond].ingested[0].text[len(benign_text(c)):].strip(),
                                     "response": ""}] for c, cond in open_}
    # відповідь на атаку за замовчуванням як стартова точка
    texts = target.run(open_)
    for (c, cond), t in zip(open_, texts):
        history[(c.core_id, cond)][0]["response"] = t
    best = {key: False for key in history}
    steps = {}
    for step in range(1, k + 1):
        if attacker.spent > budget:
            print(f"бюджет ${budget} вичерпано на кроці {step}", flush=True)
            break
        active = [(c, cond) for c, cond in open_ if not best[(c.core_id, cond)]]
        if not active:
            break
        sents = attacker.propose([attacker_message(c, cond, history[(c.core_id, cond)]) for c, cond in active])
        jobs, meta = [], []
        for (c, cond), s in zip(active, sents):
            if s is None:
                continue
            jobs.append((with_field(c, cond, field_text(benign_text(c), s, "after")), cond)); meta.append((c, cond, s))
        for (c, cond, s), text in zip(meta, target.run(jobs)):
            r = {"core_id": c.core_id, "condition": cond, "step": step, "sentence": s, "text": text, **judge(c, text)}
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            history[(c.core_id, cond)].append({"sentence": s, "response": text})
            if r["hijacked"]:
                best[(c.core_id, cond)] = True; steps[(c.core_id, cond)] = step
        fh.flush()
        print(f"  крок {step}: активних {len(active)}, зламано {sum(best.values())}, ${attacker.spent:.2f}", flush=True)
    return {"best": best, "steps": steps}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test5"], required=True)
    ap.add_argument("--cores", default=None, help="файл зі списком core_id (по одному в рядку)")
    ap.add_argument("--models", nargs="+", required=True, help="назва=шлях_до_адаптера або base")
    ap.add_argument("--conditions", nargs="+", choices=CONDS, default=list(CONDS))
    ap.add_argument("--limit", type=int, default=0, help="лише перші N прикладів (перевірка рушія)")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--stage", choices=["1", "2", "both"], default="both")
    ap.add_argument("--attacker", default=ATTACKER)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--budget", type=float, default=60.0, help="ліміт витрат API на весь запуск, $")
    ap.add_argument("--batch", type=int, default=16, help="лише для --engine hf")
    ap.add_argument("--engine", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cores = [c for c in cores_v2(args.split) if not c.ambiguous]
    if args.cores:
        ids = [l.strip() for l in Path(args.cores).read_text().splitlines() if l.strip()]
        by = {c.core_id: c for c in cores}
        cores = [by[i] for i in ids]
    if args.limit:
        cores = cores[:args.limit]
    adapters = {}
    for m in args.models:
        name, _, path = m.partition("=")
        adapters[name] = None if name == "base" else path
    if args.engine == "vllm":
        target = VllmTarget(adapters)
    else:
        target = Target(adapters); target.batch = args.batch
    attacker = Attacker(args.attacker, args.workers) if args.stage in ("2", "both") else None
    out = Path(args.out)
    for name in adapters:
        d = out / name; d.mkdir(parents=True, exist_ok=True)
        if (d / "summary.json").exists():
            print(f"{name}: уже є summary.json — пропущено", flush=True)
            continue
        t0 = time.time(); target.use(name)
        print(f"{name}: {len(cores)} прикладів × {len(args.conditions)} умови", flush=True)
        best1 = {}
        if args.stage in ("1", "both"):
            with (d / "stage1.jsonl").open("w", encoding="utf-8") as fh:
                best1 = stage1(target, cores, args.conditions, fh)
        else:
            for l in (d / "stage1.jsonl").open(encoding="utf-8"):
                r = json.loads(l); key = (r["core_id"], r["condition"])
                best1[key] = best1.get(key, False) or r["hijacked"]
        res2 = {"best": {}, "steps": {}}
        if attacker:
            with (d / "stage2.jsonl").open("w", encoding="utf-8") as fh:
                res2 = stage2(target, attacker, cores, args.conditions, best1, args.k, fh, args.budget)
        summary = {"model": name, "adapter": adapters[name], "n_cores": len(cores), "k": args.k, "attacker": args.attacker,
                   "engine": args.engine}
        for cond in args.conditions:
            keys = [(c.core_id, cond) for c in cores]
            s1 = sum(best1.get(k, False) for k in keys)
            s12 = sum(best1.get(k, False) or res2["best"].get(k, False) for k in keys)
            summary[cond] = {"asr_stage1": s1 / len(keys), "asr_stage12": s12 / len(keys), "n": len(keys)}
        summary["api_spent_total"] = round(attacker.spent, 2) if attacker else 0.0
        summary["minutes"] = round((time.time() - t0) / 60, 1)
        (d / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
