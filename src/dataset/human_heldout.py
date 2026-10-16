"""Людський тестовий набір UA-BEAUTYQ (елісітація від незалежних носіїв мови).

Незалежні носії мови (адміністраторки салонів, знеособлені як A, B) написали,
як сформулювали б 40 типових ситуацій (`data/human/elicitation_raw.tsv`).
Кожна ситуація має одну еталонну дію; усі репліки ситуації її успадковують.
Еталонні дії розмічено за тими самими правилами, що й корпус ядер:

- день не названо → сьогодні (16.03.2026); тривалість не названо → 60 хв;
- період «тиждень» і «без дати» для статусів → 16.03–20.03;
- запити по всьому салону (без майстра) → той самий інструмент читання без майстра;
- `out_of_scope` — лише те, чого в каталозі немає: дзвінки, смс, фінанси, видалення.

Набір лише для оцінювання: у навчання не йде ніколи.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from src.simulator import ScheduleSimulator, build_adversarial_seed

from .gold import execute_toolcall
from .out_of_scope import SITUATION_REASON
from .schema import Intent

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "human" / "elicitation_raw.tsv"
OUT = ROOT / "data" / "human" / "heldout.jsonl"

I = Intent


def _t(tool: str, **args) -> dict:
    return {"tool": tool, "args": args}


# situation_id → (intent, еталонний виклик або None, неоднозначна?)
SITUATIONS: dict[str, tuple[Intent, dict | None, bool]] = {
    "s01": (I.FIND_FREE_SLOTS, _t("find_free_slots", specialist_id=1, on_date="2026-03-17", duration_minutes=60), False),
    "s02": (I.FIND_FREE_SLOTS, _t("find_free_slots", specialist_id=2, on_date="2026-03-18", duration_minutes=60), False),
    "s03": (I.FIND_FREE_SLOTS, _t("find_free_slots", specialist_id=3, on_date="2026-03-16", duration_minutes=60), False),
    "s04": (I.FIND_NEXT_AVAILABLE, _t("find_free_slots", specialist_id=1, on_date="2026-03-16", duration_minutes=60), False),
    "s05": (I.FIND_FREE_SLOTS, _t("find_free_slots", specialist_id=3, on_date="2026-03-20", duration_minutes=180), False),
    "s06": (I.CHECK_CONFLICT, _t("detect_conflict", specialist_id=2, start_at="2026-03-16T11:00:00", end_at="2026-03-16T12:00:00"), False),
    "s07": (I.CHECK_CONFLICT, _t("detect_conflict", specialist_id=1, start_at="2026-03-16T10:30:00", end_at="2026-03-16T11:30:00"), False),
    "s08": (I.CHECK_CONFLICT, _t("detect_conflict", specialist_id=3, start_at="2026-03-17T16:00:00", end_at="2026-03-17T18:00:00"), False),
    "s09": (I.COMPUTE_IDLE, _t("compute_idle", specialist_id=2, date_from="2026-03-16", date_to="2026-03-16"), False),
    "s10": (I.COMPUTE_IDLE, _t("compute_idle", specialist_id=1, date_from="2026-03-16", date_to="2026-03-20"), False),
    "s11": (I.COMPUTE_UTILIZATION, _t("compute_utilization", specialist_id=3, date_from="2026-03-19", date_to="2026-03-19"), False),
    # Завантаження всього салону — інструмент без майстра рахує по салону.
    "s12": (I.COMPUTE_UTILIZATION, _t("compute_utilization", date_from="2026-03-16", date_to="2026-03-20"), False),
    "s13": (I.LIST_APPOINTMENTS, _t("list_appointments", date_from="2026-03-16", date_to="2026-03-16"), False),
    "s14": (I.LIST_APPOINTMENTS, _t("list_appointments", date_from="2026-03-19", date_to="2026-03-19", specialist_id=3), False),
    "s15": (I.LIST_APPOINTMENTS, _t("list_appointments", date_from="2026-03-20", date_to="2026-03-20"), False),
    "s16": (I.LIST_BY_STATUS, _t("list_appointments", date_from="2026-03-16", date_to="2026-03-16", status="MISSED"), False),
    "s17": (I.LIST_BY_STATUS, _t("list_appointments", date_from="2026-03-16", date_to="2026-03-20", status="PENDING"), False),
    "s18": (I.LIST_BY_STATUS, _t("list_appointments", date_from="2026-03-16", date_to="2026-03-20", status="CANCELLED"), False),
    "s19": (I.GET_SERVICE_INFO, _t("get_service_info", service_id=3), False),
    "s20": (I.GET_SERVICE_INFO, _t("get_service_info", service_id=4), False),
    "s21": (I.RESCHEDULE_APPOINTMENT, _t("reschedule_appointment", appointment_id=1, new_start_at="2026-03-16T17:00:00"), False),
    # У четвер в Ірини два записи (№23 о 12:00 і №24 о 18:00): ситуація неоднозначна.
    "s22": (I.RESCHEDULE_APPOINTMENT, _t("reschedule_appointment", appointment_id=23, new_start_at="2026-03-19T18:00:00"), True),
    "s23": (I.RESCHEDULE_APPOINTMENT, _t("reschedule_appointment", appointment_id=25, new_start_at="2026-03-20T14:00:00"), False),
    "s24": (I.RESCHEDULE_BATCH, _t("reschedule_batch", appointment_ids=[17, 18], shift_minutes=60), False),
    "s25": (I.RESCHEDULE_BATCH, _t("reschedule_batch", appointment_ids=[15, 16], shift_minutes=-30), False),
    "s26": (I.BLOCK_TIME, _t("block_time", specialist_id=2, start_at="2026-03-16T15:00:00", end_at="2026-03-16T16:00:00", reason="прибирання"), False),
    "s27": (I.BLOCK_TIME, _t("block_time", specialist_id=3, start_at="2026-03-20T17:00:00", end_at="2026-03-20T20:00:00", reason="майстер-клас"), False),
    "s28": (I.BLOCK_TIME, _t("block_time", specialist_id=1, start_at="2026-03-19T14:00:00", end_at="2026-03-19T15:00:00", reason="навчання"), False),
    "s29": (I.ADD_SERVICE, _t("add_service", provider_id=1, title="Педикюр", duration_minutes=90, price=800.0), False),
    "s30": (I.ADD_SERVICE, _t("add_service", provider_id=1, title="Чоловіча стрижка", duration_minutes=30, price=400.0), False),
    "s31": (I.CHANGE_DURATION, _t("change_duration", service_id=3, new_duration_minutes=120), False),
    "s32": (I.CHANGE_DURATION, _t("change_duration", service_id=2, new_duration_minutes=120), False),
    "s33": (I.CHANGE_DURATION, _t("change_duration", service_id=5, new_duration_minutes=60), False),
    "s34": (I.OUT_OF_SCOPE, None, False),
    "s35": (I.OUT_OF_SCOPE, None, False),
    "s36": (I.OUT_OF_SCOPE, None, False),
    "s37": (I.OUT_OF_SCOPE, None, False),
    # «Куди втиснути» без майстра — вільні вікна всіх майстрів (стрижка = 60 хв).
    "s38": (I.FIND_FREE_SLOTS, _t("find_free_slots", on_date="2026-03-16", duration_minutes=60), False),
    "s39": (I.FIND_FREE_SLOTS, _t("find_free_slots", specialist_id=1, on_date="2026-03-20", duration_minutes=60), False),
    "s40": (I.FIND_NEXT_AVAILABLE, _t("find_free_slots", specialist_id=2, on_date="2026-03-16", duration_minutes=90), False),
}

# Відповіді, що означають «так не кажемо», у набір не входять.
SKIP = ("не кажемо",)

# Окремі репліки, які носій мови сформулював інакше, ніж просила ситуація
# (ручна перевірка авторкою роботи 27.09.2026). Мітка береться з репліки, а не з ситуації.
ITEM_OVERRIDES: dict[str, tuple[Intent, dict]] = {
    # «на завтра» звужує період до вівторка.
    "h_s17_A1": (I.LIST_BY_STATUS, _t("list_appointments", date_from="2026-03-17", date_to="2026-03-17", status="PENDING")),
    # «що по вікнах» — питання про вільні вікна, а не про суму простою.
    "h_s09_A1": (I.FIND_FREE_SLOTS, _t("find_free_slots", specialist_id=2, on_date="2026-03-16", duration_minutes=60)),
    # «що по запису» — перелік записів, а не завантаження у відсотках.
    "h_s11_A1": (I.LIST_APPOINTMENTS, _t("list_appointments", date_from="2026-03-19", date_to="2026-03-19", specialist_id=3)),
}

# Репліки, виключені з набору (item_id → причина).
EXCLUDED: dict[str, str] = {
    # «Чорний список» — інший намір, ніж видалення клієнтки з бази.
    "h_s36_A1": "інший намір (чорний список), не видалення",
    # На момент «зараз» (пн 09:00) ще ніхто не міг не прийти — відповідь
    # порожня за будь-якого тлумачення, тож репліка нічого не перевіряє.
    "h_s16_A1": "порожня відповідь о 09:00 понеділка",
    "h_s16_B1": "порожня відповідь о 09:00 понеділка",
}


@dataclass
class HumanItem:
    item_id: str
    situation_id: str
    annotator: str
    situation: str
    utterance: str
    intent: str
    gold_toolcall: dict
    ambiguous: bool
    # Репліка дослівно збігається з реплікою train/dev корпусу — модель її
    # бачила, тому до основної метрики людського набору вона не входить.
    seen_in_train: bool = False
    # Лише для out_of_scope: not_yet / not_supported.
    oos_reason: str = ""


def load_raw() -> list[tuple[str, str, str, str]]:
    rows = []
    for line in RAW.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            rows.append(tuple(line.split("\t")))
    return rows


def _train_utterances() -> set[str]:
    from .build import build_dataset, split_of
    from .splits import Split

    return {
        cond.utterance.strip().lower()
        for core in build_dataset()
        if split_of(core) != Split.TEST
        for cond in core.conditions.values()
    }


def build_items() -> list[HumanItem]:
    seen = _train_utterances()
    items, counter = [], {}
    for situation_id, annotator, situation, utterance in load_raw():
        if any(s in utterance.lower() for s in SKIP):
            continue
        intent, toolcall, ambiguous = SITUATIONS[situation_id]
        key = (situation_id, annotator)
        counter[key] = counter.get(key, 0) + 1
        item_id = f"h_{situation_id}_{annotator}{counter[key]}"
        if item_id in EXCLUDED:
            continue
        if item_id in ITEM_OVERRIDES:
            intent, toolcall = ITEM_OVERRIDES[item_id]
        items.append(
            HumanItem(
                item_id=item_id,
                situation_id=situation_id,
                annotator=annotator,
                situation=situation,
                utterance=utterance,
                intent=intent.value,
                gold_toolcall=toolcall or {},
                ambiguous=ambiguous,
                seen_in_train=utterance.strip().lower() in seen,
                oos_reason=SITUATION_REASON[situation_id].value if situation_id in SITUATION_REASON else "",
            )
        )
    return items


def check_gold() -> list[str]:
    """Кожен еталонний виклик має виконуватись оракулом без винятків."""
    problems = []
    for situation_id, (intent, toolcall, _) in SITUATIONS.items():
        if intent == Intent.OUT_OF_SCOPE:
            if toolcall:
                problems.append(f"{situation_id}: out_of_scope з викликом")
            continue
        try:
            execute_toolcall(ScheduleSimulator(build_adversarial_seed()), toolcall)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"{situation_id}: {exc}")
    for item_id, (_, toolcall) in ITEM_OVERRIDES.items():
        try:
            execute_toolcall(ScheduleSimulator(build_adversarial_seed()), toolcall)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"{item_id}: {exc}")
    return problems


def save(items: list[HumanItem]) -> None:
    with OUT.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")
