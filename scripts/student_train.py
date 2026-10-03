"""Навчання моделі-студента (Е2): LoRA-дистиляція з інваріантною складовою.

  L = L_KD + λ · L_CF   (src/student/loss.py)

Запуск (Colab, GPU):
  python scripts/student_train.py --lam 0.3 --out runs/student/lam0.3
Параметри за замовчуванням — стартові з docs/09_teacher.md / технічного рішення;
λ ∈ {0, 0.1, 0.3, 1} підбирається на dev.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from src.student.data import default_system, encode, load_rows, make_units
from src.student.loss import unit_loss

ROOT = Path(__file__).resolve().parents[1]


def build_model(name: str, r: int, alpha: int, dropout: float, dtype):
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    return get_peft_model(model, cfg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", default=str(ROOT / "data" / "teacher" / "train.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=8, help="одиниць (пар або прикладів) на крок оптимізатора")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--limit", type=int, default=0, help="лише N одиниць (перевірка)")
    ap.add_argument("--ckpt-every", type=int, default=40, help="кроків оптимізатора між проміжними збереженнями")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    system = default_system()
    units = make_units(load_rows(args.data))
    if args.limit:
        units = units[: args.limit]
    encoded = [tuple(encode(tok, system, r) for r in u) for u in units]
    n_pairs = sum(len(u) == 2 for u in encoded)

    model = build_model(args.model, args.r, args.alpha, args.dropout, dtype).to(device)
    model.print_trainable_parameters()
    steps = math.ceil(len(encoded) * args.epochs / args.accum)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.03 * steps)), steps)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "ckpt"
    step, seen, t0 = 0, 0, time.time()
    start = 0
    if (ckpt / "state.pt").exists():
        # Продовження після обриву сесії: ваги адаптера, оптимізатор, планувальник, позиція в даних.
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(str(ckpt / "adapter_model.safetensors")))
        state = torch.load(ckpt / "state.pt", map_location=device, weights_only=False)
        opt.load_state_dict(state["opt"]); sched.load_state_dict(state["sched"])
        step, start = state["step"], state["next_unit"]
        seen = start
        print(f"продовження з кроку {step}, одиниця {start}")
    log = (out / "train_log.jsonl").open("a" if start else "w", encoding="utf-8")
    model.train()
    total_units = int(len(encoded) * args.epochs)
    order = []
    while len(order) < total_units:
        epoch_order = list(range(len(encoded)))
        random.shuffle(epoch_order)
        order += epoch_order
    acc = {"kd": 0.0, "cf": 0.0, "n": 0, "n_cf": 0}
    for i, idx in enumerate(order[:total_units]):
        if i < start:
            continue
        loss, stats = unit_loss(model, encoded[idx], args.lam, pad_id)
        (loss / args.accum).backward()
        acc["kd"] += stats["kd"]; acc["n"] += 1
        if "cf" in stats:
            acc["cf"] += stats["cf"]; acc["n_cf"] += 1
        seen += 1
        if seen % args.accum == 0 or i == total_units - 1:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == steps:
                rec = {"step": step, "of": steps, "kd": acc["kd"] / max(1, acc["n"]),
                       "cf": acc["cf"] / max(1, acc["n_cf"]), "lr": sched.get_last_lr()[0],
                       "min": round((time.time() - t0) / 60, 1)}
                log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)
                acc = {"kd": 0.0, "cf": 0.0, "n": 0, "n_cf": 0}
            if step % args.ckpt_every == 0 and i < total_units - 1:
                tmp = out / "ckpt_tmp"
                model.save_pretrained(tmp)
                torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "next_unit": i + 1}, tmp / "state.pt")
                if ckpt.exists():
                    import shutil; shutil.rmtree(ckpt)
                tmp.rename(ckpt)
    model.save_pretrained(out / "adapter")
    (out / "config.json").write_text(json.dumps({**vars(args), "n_units": len(encoded), "n_pairs": n_pairs,
                                                  "steps": steps}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("збережено", out)


if __name__ == "__main__":
    main()
