"""Згода між анотаторами для held-out (Cohen's / Fleiss' Kappa).

Вимога пре-реєстрації §9.0: held-out одного носія неприйнятний через
annotator bias. Потрібні 2–3 незалежні носії, і згода між ними ЗВІТУЄТЬСЯ.

Два режими:
  --write    кілька носіїв незалежно писали фрази на ті самі завдання;
             міряється, наскільки схожі їхні формулювання (лексична згода);
  --rate     носії оцінювали природність готових фраз за шкалою Лікерта;
             міряється Fleiss' Kappa на категоріях оцінок.

Формат входу — TSV:
  режим --write: task_id \t annotator \t phrase
  режим --rate:  phrase_id \t annotator \t score(1-5)
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def cohens_kappa(a: list, b: list) -> float:
    """Згода двох анотаторів із поправкою на випадковий збіг."""
    if len(a) != len(b) or not a:
        raise ValueError("списки різної довжини або порожні")

    categories = sorted(set(a) | set(b))
    n = len(a)

    observed = sum(1 for x, y in zip(a, b) if x == y) / n

    expected = 0.0
    for category in categories:
        p_a = sum(1 for x in a if x == category) / n
        p_b = sum(1 for y in b if y == category) / n
        expected += p_a * p_b

    if expected == 1.0:
        return 1.0
    return (observed - expected) / (1 - expected)


def fleiss_kappa(ratings: list[list[int]]) -> float:
    """Згода трьох і більше анотаторів.

    ratings[i][j] — скільки анотаторів поставили айтему i категорію j.
    """
    if not ratings:
        raise ValueError("немає оцінок")

    n_items = len(ratings)
    n_raters = sum(ratings[0])
    if n_raters < 2:
        raise ValueError("потрібно щонайменше 2 анотатори")

    # Частка згоди всередині кожного айтема.
    item_agreement = [
        (sum(count * count for count in row) - n_raters) / (n_raters * (n_raters - 1))
        for row in ratings
    ]
    observed = sum(item_agreement) / n_items

    # Очікувана згода за маргінальними частотами категорій.
    n_categories = len(ratings[0])
    category_share = [
        sum(row[j] for row in ratings) / (n_items * n_raters)
        for j in range(n_categories)
    ]
    expected = sum(p * p for p in category_share)

    if expected == 1.0:
        return 1.0
    return (observed - expected) / (1 - expected)


def interpret(kappa: float) -> str:
    """Шкала Landis & Koch (1977) — стандарт цитування в NLP."""
    if kappa < 0:
        return "гірше за випадкову"
    if kappa < 0.21:
        return "слабка"
    if kappa < 0.41:
        return "посередня"
    if kappa < 0.61:
        return "помірна"
    if kappa < 0.81:
        return "істотна"
    return "майже повна"


def load(path: Path) -> list[tuple[str, str, str]]:
    with path.open(encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        rows = [tuple(r) for r in reader if len(r) >= 3 and not r[0].startswith("#")]
    if rows and rows[0][0] in ("task_id", "phrase_id"):
        rows = rows[1:]
    return rows


def report_write_mode(rows) -> None:
    """Кілька носіїв писали фрази на ті самі завдання.

    Тут Kappa на дослівний збіг не має сенсу — люди формулюють по-різному, і це
    норма. Тому міряємо ЛЕКСИЧНУ згоду: наскільки перетинаються слова.
    """
    by_task: dict[str, dict[str, str]] = defaultdict(dict)
    for task_id, annotator, phrase in rows:
        by_task[task_id][annotator] = phrase

    annotators = sorted({r[1] for r in rows})
    print(f"Анотаторів: {len(annotators)} ({', '.join(annotators)})")
    print(f"Завдань: {len(by_task)}\n")

    if len(annotators) < 2:
        print("УВАГА: ОДИН АНОТАТОР — вимога пре-реєстрації §9.0 НЕ виконана.")
        return

    overlaps: list[float] = []
    for task_id, answers in sorted(by_task.items()):
        if len(answers) < 2:
            continue
        for first, second in combinations(sorted(answers), 2):
            words_a = set(answers[first].lower().split())
            words_b = set(answers[second].lower().split())
            if not (words_a | words_b):
                continue
            jaccard = len(words_a & words_b) / len(words_a | words_b)
            overlaps.append(jaccard)

    if overlaps:
        mean = sum(overlaps) / len(overlaps)
        print(f"Лексичний перетин (Jaccard) між анотаторами: {mean:.2f}")
        print(
            "  Низький перетин — це НОРМА і навіть добре: різні формулювання\n"
            "  тієї самої задачі і є тим розмаїттям, заради якого залучаються\n"
            "  кілька носіїв. Головне тут — сам факт незалежних джерел.\n"
        )

    full = [t for t, a in by_task.items() if len(a) == len(annotators)]
    print(f"Завдань з відповідями ВСІХ анотаторів: {len(full)}/{len(by_task)}")
    print(f"Усього фраз: {len(rows)}")


def weighted_kappa(a: list[int], b: list[int], categories: list[int]) -> float:
    """Квадратично зважена каппа Коена — для порядкових шкал (Лікерт).

    Розбіжність «4 проти 5» штрафується менше, ніж «1 проти 5».
    """
    k = len(categories)
    index = {c: i for i, c in enumerate(categories)}
    n = len(a)
    observed = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        observed[index[x]][index[y]] += 1
    row = [sum(observed[i]) for i in range(k)]
    col = [sum(observed[i][j] for i in range(k)) for j in range(k)]
    weight = lambda i, j: ((i - j) / (k - 1)) ** 2
    num = sum(weight(i, j) * observed[i][j] for i in range(k) for j in range(k)) / n
    den = sum(weight(i, j) * row[i] * col[j] for i in range(k) for j in range(k)) / (n * n)
    return 1 - num / den if den else 1.0


def spearman(a: list[float], b: list[float]) -> float:
    """Рангова кореляція Спірмена (з урахуванням однакових рангів)."""
    def ranks(values):
        order = sorted(range(len(values)), key=lambda i: values[i])
        result = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            for m in range(i, j + 1):
                result[order[m]] = (i + j) / 2 + 1
            i = j + 1
        return result
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    var = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return cov / var if var else 0.0


def report_rate_mode(rows) -> None:
    """Носії оцінювали природність за шкалою Лікерта."""
    by_phrase: dict[str, dict[str, int]] = defaultdict(dict)
    for phrase_id, annotator, score in rows:
        by_phrase[phrase_id][annotator] = int(score)

    annotators = sorted({r[1] for r in rows})
    print(f"Оцінювачів: {len(annotators)} ({', '.join(annotators)})")
    print(f"Фраз: {len(by_phrase)}\n")

    if len(annotators) < 2:
        print("УВАГА: ОДИН ОЦІНЮВАЧ — вимога пре-реєстрації §9.0 НЕ виконана.")
        return

    complete = {p: s for p, s in by_phrase.items() if len(s) == len(annotators)}
    if not complete:
        print("Немає фраз, оцінених усіма — Kappa не рахується.")
        return

    scale = sorted({v for scores in complete.values() for v in scores.values()})
    matrix = [
        [sum(1 for v in scores.values() if v == category) for category in scale]
        for scores in complete.values()
    ]

    if len(annotators) == 2:
        first, second = annotators
        kappa = cohens_kappa(
            [complete[p][first] for p in sorted(complete)],
            [complete[p][second] for p in sorted(complete)],
        )
        label = "Cohen's Kappa"
    else:
        kappa = fleiss_kappa(matrix)
        label = "Fleiss' Kappa"

    print(f"{label} (без ваг): {kappa:.3f} — згода {interpret(kappa)}")
    if len(annotators) == 2:
        xs = [complete[p][first] for p in sorted(complete)]
        ys = [complete[p][second] for p in sorted(complete)]
        wk = weighted_kappa(xs, ys, list(range(1, 6)))
        print(f"Квадратично зважена каппа Коена: {wk:.3f} — згода {interpret(wk)}")
        print(f"Кореляція Спірмена: {spearman(xs, ys):.3f}")
    print("  (шкала Landis & Koch 1977; для порядкової шкали основна — зважена каппа)\n")

    means = {p: sum(s.values()) / len(s) for p, s in complete.items()}
    overall = sum(means.values()) / len(means)
    print(f"Середня оцінка природності: {overall:.2f}")

    weak = sorted((m, p) for p, m in means.items())[:5]
    if weak:
        print("\nНайнижче оцінені фрази (кандидати на виключення з gold):")
        for score, phrase_id in weak:
            print(f"  {score:.1f}  {phrase_id}")

    print(
        "\nУ gold-стандарт включати лише фрази з високою згодою "
        "(пре-реєстрація §9.0, п.3)."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="TSV з відповідями")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="носії писали фрази")
    mode.add_argument("--rate", action="store_true", help="носії оцінювали фрази")
    args = parser.parse_args()

    if not args.path.exists():
        raise SystemExit(f"Немає файлу {args.path}")

    rows = load(args.path)
    if not rows:
        raise SystemExit("Файл порожній")

    if args.write:
        report_write_mode(rows)
    else:
        report_rate_mode(rows)


if __name__ == "__main__":
    main()
