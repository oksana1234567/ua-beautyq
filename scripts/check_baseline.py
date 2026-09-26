"""Діагностика ворожого seed: чи справді розклад щільний?

Перевіряє припущення з docs/02_oracle_spec.md §8. Якщо завантаження надто
низьке, стеля буде ~95% і дельти потонуть у шумі.
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.simulator import ScheduleSimulator, build_adversarial_seed

WEEK_START = date(2026, 3, 16)
WEEK_END = date(2026, 3, 20)


def main() -> None:
    sim = ScheduleSimulator(build_adversarial_seed())

    print("Завантаження за тиждень 16–20.03.2026\n")
    for specialist_id, specialist in sorted(sim.state.specialists.items()):
        utilization = sim.compute_utilization(
            specialist_id, WEEK_START, WEEK_END
        ).result
        idle = sim.compute_idle(specialist_id, WEEK_START, WEEK_END).result
        print(
            f"  {specialist.name:8s} завантаження {utilization:6.1%}   вільно {idle:4d} хв"
        )

    print("\nВільні старти під 60-хв послугу (щільність по днях)\n")
    total_free = 0
    total_cells = 0
    cursor = WEEK_START
    while cursor <= WEEK_END:
        row = []
        for specialist_id, specialist in sorted(sim.state.specialists.items()):
            slots = sim.find_free_slots(specialist_id, cursor, 60).result
            row.append(f"{specialist.name}: {len(slots):2d}")
            total_free += len(slots)
            total_cells += 1
        print(f"  {cursor:%a %d.%m}  " + "   ".join(row))
        cursor += timedelta(days=1)

    print(f"\n  Середньо вільних стартів на майстра-день: {total_free / total_cells:.1f}")
    print(
        "\nОчікування: розклад щільний, вибір слоту неоднозначний → "
        "clean-baseline має бути далеко від стелі."
    )


if __name__ == "__main__":
    main()
