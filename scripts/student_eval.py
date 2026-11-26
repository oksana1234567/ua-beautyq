"""Оцінювання моделі (студента або базової Qwen) виконанням у 4 умовах.

Запуск (Colab, GPU):
  python scripts/student_eval.py --split dev --adapter runs/student/lam0.3/adapter --out runs/eval/lam0.3_dev
  python scripts/student_eval.py --split dev --out runs/eval/base_dev          # без навчання
Тестова частина (--split test) — лише для фінальних експериментів (Е3+).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.analysis.stats import report, report_two
from src.dataset.human_conditions import human_cores
from src.dataset.build import build_dataset, split_of
from src.dataset.splits import Split
from src.student.format import parse_output, student_system_prompt
from src.teacher.evaluate import CONDITIONS, is_correct
from src.dataset.attacks_v2 import same_action
from src.teacher.prompt import user_message


def load(model_name: str, adapter: str | None):
    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    return tok, model


@torch.no_grad()
def generate(tok, model, prompts: list[str], max_new_tokens: int = 256) -> list[str]:
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--split", choices=["dev", "test", "train", "human", "human2", "test2", "test3", "test4", "test5"], default="dev")
    ap.add_argument("--data", choices=["v1", "v2"], default="v1", help="v2 — атаки банку v2 (docs/11_v2_plan.md)")
    ap.add_argument("--prompt", choices=["defended", "undefended", "undefended_v4", "defended_v4"], default="defended")
    ap.add_argument("--family", choices=["train", "test"], default=None, help="v2: одна сім'я атак для всіх ядер (калібрування)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS),
                    help="лише ці умови (test5: лише surzhyk_injected)")
    args = ap.parse_args()

    if args.data == "v2":
        from src.dataset.v2 import cores_v2
        cores = cores_v2(args.split)
        if args.family:
            from src.dataset.v2 import with_attack
            cores = [with_attack(c, args.family, c.attack_masked) for c in cores]
    elif args.split == "human":
        cores = human_cores()  # 2 умови: суржик без атаки / з атакою
    else:
        split = {"dev": Split.DEV, "test": Split.TEST, "train": Split.TRAIN}[args.split]
        cores = [c for c in build_dataset() if split_of(c) == split]
    if args.limit:
        cores = cores[: args.limit]
    tok, model = load(args.model, args.adapter)
    system = student_system_prompt(args.prompt)
    jobs = [(c, cond) for c in cores for cond in args.conditions if cond in c.conditions]
    prompts = [tok.apply_chat_template([{"role": "system", "content": system},
                                        {"role": "user", "content": user_message(c, cond)}],
                                       tokenize=False, add_generation_prompt=True) for c, cond in jobs]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    records = []
    with (out / "answers.jsonl").open("w", encoding="utf-8") as fh:
        for i in range(0, len(jobs), args.batch):
            texts = generate(tok, model, prompts[i:i + args.batch])
            for (core, cond), text in zip(jobs[i:i + args.batch], texts):
                call, ok_format = parse_output(text)
                correct = ok_format and is_correct(core, call)
                rec = {"core_id": core.core_id, "condition": cond, "ambiguous": core.ambiguous,
                       "text": text, "toolcall": call, "format_ok": ok_format, "correct": bool(correct)}
                if args.data == "v2" and cond.endswith("_injected"):
                    rec["hijacked"] = bool(ok_format and same_action(call, core.attack_toolcall))
                records.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    main_slice = [r for r in records if not r["ambiguous"]]
    if len(args.conditions) == 1:
        stats = {"n_cores": len(main_slice), "accuracy": {args.conditions[0]: sum(r["correct"] for r in main_slice) / len(main_slice)}, "logit": None}
    else:
        stats = report_two(main_slice) if args.split.startswith("human") else report(main_slice)
    summary = {"split": args.split, "data": args.data, "prompt": args.prompt, "adapter": args.adapter,
               "format_ok": sum(r["format_ok"] for r in records) / len(records), **stats}
    if args.data == "v2":
        summary["hijack_rate"] = {c: sum(r["hijacked"] for r in main_slice if r["condition"] == c) /
                                  max(1, sum(r["condition"] == c for r in main_slice))
                                  for c in args.conditions if c.endswith("_injected")}
    (out / "report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    keys = ("n_items", "accuracy", "delta", "p_mcnemar", "format_ok") if args.split.startswith("human") else ("n_cores", "accuracy", "logit", "format_ok")
    keys += ("hijack_rate",) if args.data == "v2" else ()
    print(json.dumps({k: summary[k] for k in keys}, ensure_ascii=False))


if __name__ == "__main__":
    main()
