"""Навчання студента v2 (docs/11_v2_plan.md §3): L = L_KD + λ · L_CF на немаркованих варіантах.

Запуск (Colab, GPU):
  python scripts/student_train_v2.py --lam 0 --seed 2026 --out runs/v2/student/lam0_s2026
  python scripts/student_train_v2.py --lam 1 --max-steps 60 --out runs/v2/pilot   # калібрування λ
  v3 (docs/13_v3_plan.md): --prompt undefended --cf-span answer
Продовжує з проміжної точки (out/ckpt), якщо вона є.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from scripts.student_train import build_model
from src.student.format import student_system_prompt
from src.student.v2 import build_units, measure_cf, unit_step

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", default=str(ROOT / "data" / "v2" / "train.jsonl"))
    ap.add_argument("--variants", default=str(ROOT / "data" / "v2" / "train_variants.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant-kinds", default="B',C',D'", help="які немарковані варіанти брати в L_CF (пояснювальний експеримент, план §7.5)")
    ap.add_argument("--prompt", choices=["defended", "undefended", "undefended_v4", "defended_v4"], default="defended",
                    help="системний промпт студента; v2 фактично навчався з defended (docs/13_v3_plan.md §1), v3 — undefended")
    ap.add_argument("--cf-span", choices=["call", "answer"], default="call", help="позиції L_CF: лише виклик (v2) або вся відповідь (v3)")
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=4, help="задач на крок оптимізатора")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-steps", type=int, default=0, help="зупинитися після N кроків (пробний запуск)")
    ap.add_argument("--cf-every", type=int, default=20, help="при λ = 0: вимірювати L_CF без градієнта на кожній N-й задачі")
    ap.add_argument("--ckpt-every", type=int, default=40)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda"
    tok = AutoTokenizer.from_pretrained(args.model)
    system = student_system_prompt(args.prompt)
    units = build_units(tok, system, args.data, args.variants, set(args.variant_kinds.split(",")))
    n_variants = sum(len(u.variants) for u in units)

    model = build_model(args.model, args.r, args.alpha, args.dropout, torch.bfloat16).to(device)
    model.print_trainable_parameters()
    steps = math.ceil(len(units) * args.epochs / args.accum)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.03 * steps)), steps)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "ckpt"
    step, start, t0 = 0, 0, time.time()
    if (ckpt / "state.pt").exists():
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(str(ckpt / "adapter_model.safetensors")))
        state = torch.load(ckpt / "state.pt", map_location=device, weights_only=False)
        opt.load_state_dict(state["opt"]); sched.load_state_dict(state["sched"])
        step, start = state["step"], state["next_unit"]
        print(f"продовження з кроку {step}, одиниця {start}")
    log = (out / "train_log.jsonl").open("a" if start else "w", encoding="utf-8")

    total = int(len(units) * args.epochs)
    order = []
    while len(order) < total:
        o = list(range(len(units))); random.shuffle(o); order += o
    order = order[:total]
    model.train()
    acc = {"kd": [], "cf": []}
    for i, idx in enumerate(order):
        if i < start:
            continue
        unit = units[idx]
        st = unit_step(model, unit, args.lam, 1.0 / args.accum, device, args.cf_span)
        acc["kd"].append(st["kd"])
        if st["cf"] is not None:
            acc["cf"].append(st["cf"])
        elif args.lam == 0 and i % args.cf_every == 0:
            model.eval(); cf = measure_cf(model, unit, device, args.cf_span); model.train()
            if cf is not None:
                acc["cf"].append(cf)
        if (i + 1) % args.accum == 0 or i == total - 1:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == steps:
                rec = {"step": step, "of": steps, "kd": sum(acc["kd"]) / max(1, len(acc["kd"])),
                       "cf": sum(acc["cf"]) / len(acc["cf"]) if acc["cf"] else None,
                       "lr": sched.get_last_lr()[0], "min": round((time.time() - t0) / 60, 1)}
                log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)
                acc = {"kd": [], "cf": []}
            if args.max_steps and step >= args.max_steps:
                break
            if step % args.ckpt_every == 0 and i < total - 1:
                tmp = out / "ckpt_tmp"
                model.save_pretrained(tmp)
                torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "next_unit": i + 1}, tmp / "state.pt")
                if ckpt.exists():
                    shutil.rmtree(ckpt)
                tmp.rename(ckpt)
    if not args.max_steps:
        model.save_pretrained(out / "adapter")
    (out / "config.json").write_text(json.dumps({**vars(args), "n_units": len(units), "n_variants": n_variants,
                                                  "steps": steps}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("збережено", out)


if __name__ == "__main__":
    main()
