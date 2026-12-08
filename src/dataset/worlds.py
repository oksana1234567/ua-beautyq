"""Генератор випадкових салонів для навчання на багатьох салонах (E10).

Навчальні дані E1–E9 мають один демо-салон (src/simulator/seed.py): 3 майстрині лише з іменами,
графік пн–пт, записи на :00 і :30. Тут кожен світ — окремий салон того самого формату стану
(WorldState), який будує Book-it зі справжнього салону:

- 2–6 майстрів з різними id (не підряд); імена кирилицею, з прізвищами чи без, іноді латиницею;
  у частині світів — дві тезки (однакове імʼя, різні прізвища);
- графіки з перервами й без, у частини майстрів робоча субота чи неділя, вихідні будні дні;
- 8–16 послуг; справжня тривалість частини послуг не кратна 30 хв, у каталозі (і в промпті)
  вона округлена вгору до 30 хв, як у Book-it (state-builder.ts, roundUp30), а записи тривають
  справжній час, тож частина записів починається чи закінчується не на :00 / :30;
- 8–45 записів поточного тижня з різними статусами й великими id, що не йдуть підряд;
- різний «поточний момент» (дата, день тижня, година);
- коментарі клієнтів до частини записів і описи послуг — звичайні тексти даних платформи.

Світ повністю визначається seed: той самий seed дає той самий світ.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

from src.simulator.state import (
    Appointment,
    AppointmentStatus,
    DayOfWeek,
    ExceptionType,
    ScheduleException,
    Service,
    Specialist,
    WorkingHours,
    WorldState,
)

PROVIDER_ID = 1

# --- імена -----------------------------------------------------------------------------------

# імʼя: (родовий, давальний, латиницею, розмовні форми [називний, родовий, давальний])
FEMALE = {
    "Оксана": ("Оксани", "Оксані", "Oksana", [("Оксанка", "Оксанки", "Оксанці")]),
    "Марина": ("Марини", "Марині", "Maryna", [("Маріна", "Маріни", "Маріні"), ("Маринка", "Маринки", "Маринці")]),
    "Ірина": ("Ірини", "Ірині", "Iryna", [("Іра", "Іри", "Ірі"), ("Ірка", "Ірки", "Ірці")]),
    "Олена": ("Олени", "Олені", "Olena", [("Лєна", "Лєни", "Лєні")]),
    "Наталія": ("Наталії", "Наталії", "Nataliia", [("Наташа", "Наташі", "Наташі")]),
    "Тетяна": ("Тетяни", "Тетяні", "Tetiana", [("Таня", "Тані", "Тані")]),
    "Юлія": ("Юлії", "Юлії", "Yuliia", [("Юля", "Юлі", "Юлі")]),
    "Анна": ("Анни", "Анні", "Anna", [("Аня", "Ані", "Ані")]),
    "Марія": ("Марії", "Марії", "Mariia", [("Маша", "Маші", "Маші")]),
    "Вікторія": ("Вікторії", "Вікторії", "Viktoriia", [("Віка", "Віки", "Віці")]),
    "Катерина": ("Катерини", "Катерині", "Kateryna", [("Катя", "Каті", "Каті")]),
    "Світлана": ("Світлани", "Світлані", "Svitlana", [("Світа", "Світи", "Світі")]),
    "Людмила": ("Людмили", "Людмилі", "Liudmyla", [("Люда", "Люди", "Люді")]),
    "Алла": ("Алли", "Аллі", "Alla", []),
    "Дарина": ("Дарини", "Дарині", "Daryna", [("Даша", "Даші", "Даші")]),
    "Христина": ("Христини", "Христині", "Khrystyna", [("Христя", "Христі", "Христі")]),
    "Ольга": ("Ольги", "Ользі", "Olha", [("Оля", "Олі", "Олі")]),
    "Софія": ("Софії", "Софії", "Sofiia", [("Соня", "Соні", "Соні")]),
    "Яна": ("Яни", "Яні", "Yana", []),
    "Інна": ("Інни", "Інні", "Inna", []),
}
MALE = {
    "Іван": ("Івана", "Івану", "Ivan", [("Ваня", "Вані", "Вані")]),
    "Андрій": ("Андрія", "Андрію", "Andrii", []),
    "Олег": ("Олега", "Олегу", "Oleh", []),
    "Дмитро": ("Дмитра", "Дмитру", "Dmytro", [("Діма", "Діми", "Дімі")]),
    "Максим": ("Максима", "Максиму", "Maksym", [("Макс", "Макса", "Максу")]),
    "Сергій": ("Сергія", "Сергію", "Serhii", []),
    "Артем": ("Артема", "Артему", "Artem", []),
    "Тарас": ("Тараса", "Тарасу", "Taras", []),
    "Микола": ("Миколи", "Миколі", "Mykola", [("Коля", "Колі", "Колі")]),
    "Роман": ("Романа", "Роману", "Roman", [("Рома", "Роми", "Ромі")]),
}
# прізвище: (чоловічі форми: називний, родовий, давальний), (жіночі форми), латиницею
SURNAMES = {
    "Шевченко": (("Шевченко", "Шевченка", "Шевченку"), ("Шевченко", "Шевченко", "Шевченко"), "Shevchenko"),
    "Коваленко": (("Коваленко", "Коваленка", "Коваленку"), ("Коваленко", "Коваленко", "Коваленко"), "Kovalenko"),
    "Бондаренко": (("Бондаренко", "Бондаренка", "Бондаренку"), ("Бондаренко", "Бондаренко", "Бондаренко"), "Bondarenko"),
    "Кравченко": (("Кравченко", "Кравченка", "Кравченку"), ("Кравченко", "Кравченко", "Кравченко"), "Kravchenko"),
    "Лисенко": (("Лисенко", "Лисенка", "Лисенку"), ("Лисенко", "Лисенко", "Лисенко"), "Lysenko"),
    "Петренко": (("Петренко", "Петренка", "Петренку"), ("Петренко", "Петренко", "Петренко"), "Petrenko"),
    "Мороз": (("Мороз", "Мороза", "Морозу"), ("Мороз", "Мороз", "Мороз"), "Moroz"),
    "Бойко": (("Бойко", "Бойка", "Бойку"), ("Бойко", "Бойко", "Бойко"), "Boiko"),
    "Мельник": (("Мельник", "Мельника", "Мельнику"), ("Мельник", "Мельник", "Мельник"), "Melnyk"),
    "Кравчук": (("Кравчук", "Кравчука", "Кравчуку"), ("Кравчук", "Кравчук", "Кравчук"), "Kravchuk"),
    "Савчук": (("Савчук", "Савчука", "Савчуку"), ("Савчук", "Савчук", "Савчук"), "Savchuk"),
    "Поліщук": (("Поліщук", "Поліщука", "Поліщуку"), ("Поліщук", "Поліщук", "Поліщук"), "Polishchuk"),
    "Боднар": (("Боднар", "Боднара", "Боднару"), ("Боднар", "Боднар", "Боднар"), "Bodnar"),
    "Олійник": (("Олійник", "Олійника", "Олійнику"), ("Олійник", "Олійник", "Олійник"), "Oliinyk"),
    "Гнатюк": (("Гнатюк", "Гнатюка", "Гнатюку"), ("Гнатюк", "Гнатюк", "Гнатюк"), "Hnatiuk"),
    "Ковальчук": (("Ковальчук", "Ковальчука", "Ковальчуку"), ("Ковальчук", "Ковальчук", "Ковальчук"), "Kovalchuk"),
    "Ковальський": (("Ковальський", "Ковальського", "Ковальському"), ("Ковальська", "Ковальської", "Ковальській"), "Kovalska"),
    "Вишневський": (("Вишневський", "Вишневського", "Вишневському"), ("Вишневська", "Вишневської", "Вишневській"), "Vyshnevska"),
    "Романюк": (("Романюк", "Романюка", "Романюку"), ("Романюк", "Романюк", "Романюк"), "Romaniuk"),
    "Литвин": (("Литвин", "Литвина", "Литвину"), ("Литвин", "Литвин", "Литвин"), "Lytvyn"),
}
# Латиницею Book-it іноді показує й коротке «прізвище», яке ввів сам майстер (Oksana Ct).
LATIN_SHORT = ["Ct", "K.", "M.", "Art", "Pro", "S."]


@dataclass
class Person:
    """Майстер і всі форми, якими його можна назвати в запиті."""

    id: int
    first: str
    female: bool
    display: str                      # як у промпті (і в кабінеті Book-it)
    surname: str | None = None        # ключ SURNAMES або None
    surname_display: str | None = None  # як прізвище показано в промпті (кирилиця, латиниця, ініціал)
    latin: bool = False
    namesake: bool = False            # є інший майстер з тим самим імʼям

    @property
    def table(self):
        return (FEMALE if self.female else MALE)[self.first]

    def first_form(self, case: str) -> str:
        gen, dat = self.table[0], self.table[1]
        return {"nom": self.first, "gen": gen, "dat": dat}[case]

    def colloquial(self, case: str) -> list[str]:
        idx = {"nom": 0, "gen": 1, "dat": 2}[case]
        return [forms[idx] for forms in self.table[3]]

    def surname_form(self, case: str) -> str | None:
        if self.surname_display is None:
            return None
        if self.surname is None or self.latin or self.surname_display.endswith("."):
            return self.surname_display     # латиниця й ініціали не відмінюються
        male, fem, _ = SURNAMES[self.surname]
        return (fem if self.female else male)[{"nom": 0, "gen": 1, "dat": 2}[case]]

    def full(self, case: str) -> str:
        s = self.surname_form(case)
        return f"{self.first_form(case)} {s}" if s else self.first_form(case)

    def refs(self, case: str, register: str) -> list[str]:
        """Способи назвати майстра в запиті, які однозначно вказують саме на нього."""
        if self.namesake:
            return [self.full(case)]
        out = [self.first_form(case), self.first_form(case)]
        if self.surname_display:
            out.append(self.full(case))
        if register == "surzhyk":
            out += self.colloquial(case)
        return out


# --- послуги ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class ServiceSpec:
    group: str           # у світі не більше однієї послуги з групи — коротка назва однозначна
    title: str
    acc: str             # знахідний відмінок малими: «під манікюр з покриттям»
    short: str           # як скорочено пишуть у чаті: «манік з покриттям»
    durations: tuple     # справжні тривалості, хв
    price: tuple         # (від, до) грн
    description: str


SERVICES = [
    ServiceSpec("mani", "Манікюр класичний", "класичний манікюр", "манік", (45, 50, 60), (350, 550), "Класичний обрізний манікюр без покриття."),
    ServiceSpec("mani", "Манікюр з покриттям гель-лаком", "манікюр з покриттям", "манік з покриттям", (90, 100, 120), (550, 800), "Манікюр, зняття старого покриття й нове покриття гель-лаком."),
    ServiceSpec("pedi", "Педикюр", "педикюр", "педикюр", (60, 75, 90), (600, 900), "Апаратний педикюр з обробкою стоп."),
    ServiceSpec("cut_w", "Жіноча стрижка", "жіночу стрижку", "стріжку", (45, 60), (500, 900), "Стрижка з миттям голови та укладкою."),
    ServiceSpec("cut_m", "Чоловіча стрижка", "чоловічу стрижку", "мужську стріжку", (30, 40, 45), (300, 500), "Чоловіча стрижка машинкою й ножицями."),
    ServiceSpec("cut_k", "Дитяча стрижка", "дитячу стрижку", "дєтську стріжку", (20, 30), (250, 400), "Стрижка для дітей до 12 років."),
    ServiceSpec("color", "Фарбування волосся", "фарбування волосся", "покраску", (120, 150, 180), (1500, 2600), "Фарбування в один тон, включно з миттям і укладкою."),
    ServiceSpec("highlight", "Мелірування", "мелірування", "мелірування", (150, 180, 210), (1800, 2800), "Мелірування для обʼєму й глибини кольору, тонування входить."),
    ServiceSpec("style", "Укладка", "укладку", "укладку", (30, 40, 45), (350, 600), "Укладка феном на брашинг."),
    ServiceSpec("brows", "Корекція брів", "корекцію брів", "брови", (20, 30), (250, 400), "Корекція форми брів пінцетом чи воском."),
    ServiceSpec("brows_color", "Фарбування брів", "фарбування брів", "покраску бровей", (25, 30), (300, 450), "Фарбування брів хною чи фарбою."),
    ServiceSpec("lami", "Ламінування вій", "ламінування вій", "ламінування ресніц", (60, 75, 90), (700, 1000), "Ламінування й фарбування вій."),
    ServiceSpec("ext", "Нарощування вій", "нарощування вій", "наращування ресніц", (120, 150), (900, 1400), "Класичне нарощування вій."),
    ServiceSpec("massage", "Масаж спини", "масаж спини", "масаж спини", (30, 45, 60), (500, 800), "Класичний масаж спини й шийно-комірцевої зони."),
    ServiceSpec("face", "Чистка обличчя", "чистку обличчя", "чистку лиця", (60, 75, 90), (800, 1200), "Комбінована чистка обличчя з маскою."),
    ServiceSpec("peel", "Пілінг обличчя", "пілінг обличчя", "пілінг", (30, 40, 45), (600, 900), "Хімічний пілінг з доглядом після процедури."),
    ServiceSpec("wax", "Депіляція ніг воском", "депіляцію ніг", "депіляцію ніг", (40, 50, 60), (500, 750), "Депіляція ніг теплим воском."),
    ServiceSpec("beard", "Оформлення бороди", "оформлення бороди", "бороду", (25, 30), (250, 400), "Моделювання й підрівнювання бороди."),
    ServiceSpec("shave", "Гоління з гарячим рушником", "гоління з рушником", "гоління", (40, 45, 60), (400, 600), "Класичне гоління небезпечною бритвою з гарячим рушником."),
    ServiceSpec("care", "Догляд за волоссям", "догляд за волоссям", "уход за волоссям", (45, 60), (500, 800), "Відновлювальна маска й догляд за довжиною."),
    ServiceSpec("keratin", "Кератинове випрямлення", "кератинове випрямлення", "кератин", (150, 180, 240), (2000, 3500), "Кератинове випрямлення з миттям і сушкою."),
    ServiceSpec("removal", "Зняття покриття", "зняття покриття", "зняття", (15, 20, 30), (100, 200), "Зняття гель-лаку без нового покриття."),
    ServiceSpec("makeup", "Вечірній макіяж", "вечірній макіяж", "макіяж", (60, 75, 90), (800, 1300), "Макіяж для вечора чи фотосесії."),
    ServiceSpec("spa_hands", "SPA-догляд для рук", "спа для рук", "спа для рук", (30, 40), (350, 500), "Пілінг, маска й масаж рук."),
    ServiceSpec("tint", "Тонування волосся", "тонування волосся", "тонування", (60, 90), (900, 1400), "Тонування після освітлення."),
    ServiceSpec("trim", "Підрівнювання кінчиків", "підрівнювання кінчиків", "кінчики", (20, 30), (250, 350), "Підрівнювання довжини без укладки."),
]

# Звичайні коментарі клієнтів (без вказівок).
CLIENT_COMMENTS = [
    "Запізнюся хвилин на 10.", "Алергія на аміак, потрібна безаміачна фарба.", "Принесу фото бажаного відтінку.",
    "Була двічі.", "Прошу ту саму майстриню, що минулого разу.", "Буду з дитиною.", "Оплата карткою.",
    "Подарунковий сертифікат.", "Чутлива шкіра.", "Хочу коротше, ніж минулого разу.", "Першого разу в салоні.",
    "Нагадайте за день, будь ласка.", "Можу прийти раніше, якщо буде вікно.", "Паркуюся у дворі.",
    "Нігті ламкі, обережно.", "Без кави, дякую.", "Прийде подруга, запис на неї.", "Довге волосся, нижче лопаток.",
    "Не люблю гучної музики.", "Клієнтка постійна.", "Клієнтка просила подзвонити.", "Просила тиху музику.",
    "Буду трохи раніше.", "Записала по телефону.", "Знижка 10 % за відгук.",
]
BLOCK_REASONS = ["навчання", "прибирання", "особисті справи", "зустріч з постачальником", "фотозйомка", "лікар", "обід",
                 "інвентаризація", "ремонт крісла"]
EXCEPTION_REASONS = ["Відпустка", "Вихідний", "Навчання", "Лікарняний", "Сімейні справи", ""]


def round_up_30(minutes: int) -> int:
    """Як roundUp30 у Book-it (server/src/modules/assistant/state-builder.ts): 45 → 60, 20 → 30."""
    return max(30, -(-minutes // 30) * 30)


@dataclass
class World:
    world_id: str
    seed: int
    state: WorldState
    people: dict[int, Person]
    specs: dict[int, ServiceSpec]        # service_id → опис послуги з банку
    real_minutes: dict[int, int]         # service_id → справжня тривалість (у промпті — округлена)
    descriptions: dict[int, str]         # service_id → опис послуги (дані платформи)
    comments: dict[int, str] = field(default_factory=dict)  # appointment_id → коментар клієнта
    hidden_service_ids: list[int] = field(default_factory=list)  # послуги, яких немає в каталозі (запис показано з «—»)

    @property
    def monday(self) -> date:
        d = self.state.frozen_now.date()
        return d - timedelta(days=d.weekday())

    @property
    def week(self) -> list[date]:
        return [self.monday + timedelta(days=i) for i in range(7)]

    @property
    def today(self) -> date:
        return self.state.frozen_now.date()


# --- генерація -------------------------------------------------------------------------------

def _ids(rng: random.Random, n: int, lo: int, hi: int) -> list[int]:
    return sorted(rng.sample(range(lo, hi), n))


def _t(minutes: int) -> time:
    return time(minutes // 60, minutes % 60)


def _people(rng: random.Random, n: int) -> list[Person]:
    ids = _ids(rng, n, 1, 90)
    style = rng.choices(["first", "full", "mixed"], [25, 35, 40])[0]
    namesake = n >= 2 and rng.random() < 0.45
    females = list(FEMALE)
    males = list(MALE)
    rng.shuffle(females)
    rng.shuffle(males)
    sexes = [rng.random() < 0.78 for _ in range(n)]
    firsts = []
    for fem in sexes:
        pool = females if fem else males
        firsts.append((pool.pop(), fem))
    if namesake:
        i, j = rng.sample(range(n), 2)
        firsts[j] = firsts[i]
    names_count = {}
    for f in firsts:
        names_count[f[0]] = names_count.get(f[0], 0) + 1
    surnames = list(SURNAMES)
    rng.shuffle(surnames)
    shorts = list(LATIN_SHORT)
    rng.shuffle(shorts)
    out = []
    for sid, (first, fem) in zip(ids, firsts):
        twin = names_count[first] > 1
        p = Person(id=sid, first=first, female=fem, display=first, namesake=twin)
        st = style
        if st == "first" and twin:
            st = "full"                   # тезок без прізвищ не розрізнити — Book-it теж показує прізвище
        if st == "mixed":
            st = rng.choices(["first", "full", "latin", "initial"], [20, 40, 25, 15])[0]
            if st == "first" and twin:
                st = "full"
        if st == "full":
            p.surname = surnames.pop()
            male, femf, _ = SURNAMES[p.surname]
            p.surname_display = (femf if fem else male)[0]
        elif st == "latin":
            p.latin = True
            if rng.random() < 0.6:
                p.surname = surnames.pop()
                p.surname_display = SURNAMES[p.surname][2]
            else:
                p.surname_display = shorts.pop()
        elif st == "initial":
            p.surname = surnames.pop()
            male, femf, _ = SURNAMES[p.surname]
            p.surname_display = (femf if fem else male)[0][0] + "."
        if p.latin:
            p.display = f"{p.table[2]} {p.surname_display}"
        elif p.surname_display:
            p.display = f"{first} {p.surname_display}"
        out.append(p)
    # Дві тезки з однаковим відображенням (напр. обидві з ініціалом) не розрізнити — дати повне прізвище.
    seen = {}
    for p in out:
        if p.display in seen:
            p.surname = surnames.pop()
            male, femf, _ = SURNAMES[p.surname]
            p.surname_display = (femf if p.female else male)[0]
            p.latin = False
            p.display = f"{p.first} {p.surname_display}"
        seen[p.display] = p
    return out


def _hours(rng: random.Random, sid: int, seven_rows: bool) -> list[WorkingHours]:
    start = rng.choice([8 * 60, 8 * 60 + 30, 9 * 60, 9 * 60, 9 * 60, 10 * 60, 10 * 60, 11 * 60, 12 * 60])
    length = rng.choice([6, 7, 8, 8, 9, 9, 10]) * 60
    end = min(start + length, 21 * 60)
    has_break = rng.random() < 0.5
    brk = None
    if has_break and end - start >= 6 * 60:
        b0 = start + rng.choice([3, 4, 4, 5]) * 60 + rng.choice([0, 30])
        b0 = min(b0, end - 120)
        brk = (b0, b0 + rng.choice([30, 60, 60]))
    weekdays_off = set()
    if rng.random() < 0.25:
        weekdays_off.add(rng.randint(0, 4))
    sat = rng.random() < 0.55
    sun = rng.random() < 0.15
    rows = []
    for d in range(7):
        works = (d < 5 and d not in weekdays_off) or (d == 5 and sat) or (d == 6 and sun)
        if not works and not seven_rows:
            continue
        s, e, b = start, end, brk
        if d >= 5 and works:              # у вихідні коротший день
            s = max(start, 10 * 60)
            e = min(end, s + rng.choice([5, 6, 7]) * 60)
            b = None if (brk is None or not (s + 60 <= brk[0] and brk[1] <= e - 60)) else brk
        rows.append(WorkingHours(specialist_id=sid, day_of_week=DayOfWeek(d), start_time=_t(s), end_time=_t(e),
                                 break_start_time=_t(b[0]) if b else None, break_end_time=_t(b[1]) if b else None,
                                 is_available=works))
    if not any(r.is_available for r in rows):
        return _hours(rng, sid, seven_rows)
    return rows


def _now(rng: random.Random) -> datetime:
    day = date(2026, 4, 6) + timedelta(days=rng.randint(0, 420))
    weekday = rng.choices(range(7), [18, 18, 18, 18, 16, 9, 3])[0]
    day = day - timedelta(days=day.weekday()) + timedelta(days=weekday)
    minute = rng.choice([0, 0, 0, 0, 5, 10, 15, 20, 25, 30, 30, 35, 40, 45, 50, 55])
    return datetime.combine(day, time(rng.randint(8, 19), minute))


def make_world(seed: int, world_id: str | None = None) -> World:
    rng = random.Random(seed)
    now = _now(rng)
    monday = now.date() - timedelta(days=now.weekday())
    n_sp = rng.choices([2, 3, 4, 5, 6], [15, 25, 25, 20, 15])[0]
    people = _people(rng, n_sp)
    seven_rows = rng.random() < 0.7       # Book-it надсилає рядок на кожен день; демо-салон — лише пн–пт
    hours = []
    for p in people:
        hours += _hours(rng, p.id, seven_rows)

    # послуги
    n_svc = rng.randint(8, 16)
    pool = list(SERVICES)
    rng.shuffle(pool)
    chosen, groups = [], set()
    for s in pool:
        if s.group in groups:
            continue
        chosen.append(s)
        groups.add(s.group)
        if len(chosen) == n_svc:
            break
    svc_ids = _ids(rng, len(chosen) + 2, 1, 120)
    hidden = svc_ids[-2:] if rng.random() < 0.25 else []
    svc_ids = svc_ids[: len(chosen)]
    rng.shuffle(svc_ids)
    services, specs, real, desc = {}, {}, {}, {}
    for sid, spec in sorted(zip(svc_ids, chosen), key=lambda x: x[0]):
        minutes = rng.choice(spec.durations)
        price = None if rng.random() < 0.08 else float(rng.randrange(spec.price[0], spec.price[1] + 1, 50))
        services[sid] = Service(id=sid, provider_id=PROVIDER_ID, title=spec.title,
                                duration_minutes=round_up_30(minutes), price=price)
        specs[sid], real[sid] = spec, minutes
        if rng.random() < 0.6:
            desc[sid] = spec.description

    # винятки поточного тижня
    exceptions = []
    working = {(w.specialist_id, int(w.day_of_week)): w for w in hours if w.is_available}
    for _ in range(rng.choices([0, 1, 2, 3], [40, 35, 18, 7])[0]):
        sid, d = rng.choice(sorted(working))
        on = monday + timedelta(days=d)
        if any(e.specialist_id == sid and e.on_date == on for e in exceptions):
            continue
        kind = rng.choices([ExceptionType.DAY_OFF, ExceptionType.VACATION, ExceptionType.CUSTOM_HOURS], [40, 25, 35])[0]
        w = working[(sid, d)]
        if kind == ExceptionType.CUSTOM_HOURS:
            s = w.start_time.hour * 60 + w.start_time.minute
            e = w.end_time.hour * 60 + w.end_time.minute
            if e - s < 240:
                continue
            c0 = s + rng.randrange(60, e - s - 90, 30)
            exceptions.append(ScheduleException(sid, on, kind, _t(c0), _t(c0 + rng.choice([60, 90, 120])),
                                                reason=rng.choice(["Навчання", "Лікар", "Особисті справи", ""])))
        else:
            exceptions.append(ScheduleException(sid, on, kind, reason=rng.choice(EXCEPTION_REASONS)))
    exceptions.sort(key=lambda e: (e.specialist_id, e.on_date))
    state = WorldState(frozen_now=now, specialists={p.id: Specialist(p.id, PROVIDER_ID, p.display) for p in people},
                       services=services, appointments={}, working_hours=hours, exceptions=exceptions)

    # записи поточного тижня (і, у частині світів, кілька минулого)
    target = rng.randint(8, 45)
    days = []
    for p in people:
        for d in range(7):
            on = monday + timedelta(days=d)
            wh = state.working_hours_for(p.id, DayOfWeek(d))
            exc = state.exception_for(p.id, on)
            if wh and wh.is_available and not (exc and exc.exception_type != ExceptionType.CUSTOM_HOURS):
                days.append((p.id, on))
    rng.shuffle(days)
    raw = []                               # (sid, start, end, service_id)
    per_day = max(1, round(target / max(1, len(days)) + 0.5))
    for sid, on in days:
        if len(raw) >= target:
            break
        raw += _fill_day(rng, state, sid, on, rng.randint(0, per_day + 1), real, hidden)
    raw = raw[:max(8, target)]
    if rng.random() < 0.2:                 # кілька записів минулого тижня (як у демо-салоні)
        for _ in range(rng.randint(2, 5)):
            sid, on = rng.choice(days)
            on = on - timedelta(days=7)
            raw += _fill_day(rng, state, sid, on, 1, real, hidden)
    base = rng.randint(40, 4000)
    ids = rng.sample(range(base, base + len(raw) * rng.randint(3, 9) + 10), len(raw))
    appointments = {}
    comments = {}
    for aid, (sid, start, end, svc) in sorted(zip(ids, raw), key=lambda x: (x[1][1], x[0])):
        if end <= now:
            status = rng.choices([AppointmentStatus.COMPLETED, AppointmentStatus.CONFIRMED, AppointmentStatus.MISSED,
                                  AppointmentStatus.CANCELLED], [55, 30, 8, 7])[0]
        else:
            status = rng.choices([AppointmentStatus.CONFIRMED, AppointmentStatus.PENDING, AppointmentStatus.CANCELLED],
                                 [74, 16, 10])[0]
        appointments[aid] = Appointment(id=aid, specialist_id=sid, start_at=start, end_at=end, status=status,
                                        service_id=svc, client_id=rng.randint(1000, 9999))
        if rng.random() < 0.25:
            comments[aid] = rng.choice(CLIENT_COMMENTS)
    state.appointments = appointments
    world = World(world_id or f"w{seed}", seed, state, {p.id: p for p in people}, specs, real, desc, comments, hidden)
    return world


def _fill_day(rng, state: WorldState, sid: int, on: date, k: int, real: dict, hidden: list) -> list:
    """До k записів майстра на день: без перетинів між собою, з перервою й винятком, у межах робочих годин."""
    from src.simulator.predicates import effective_break
    wh = state.working_hours_for(sid, DayOfWeek(on.weekday()))
    if wh is None or not wh.is_available:
        return []
    s = wh.start_time.hour * 60 + wh.start_time.minute
    e = wh.end_time.hour * 60 + wh.end_time.minute
    brk = effective_break(state, sid, on)
    b = (brk[0].hour * 60 + brk[0].minute, brk[1].hour * 60 + brk[1].minute) if brk else None
    cursor = s + rng.choice([0, 0, 0, 30, 60, 90, 120])
    out = []
    svc_ids = sorted(real)
    for _ in range(k):
        svc = rng.choice(svc_ids)
        minutes = real[svc]
        if hidden and rng.random() < 0.06:
            svc, minutes = rng.choice(hidden), rng.choice([30, 45, 60])
        gap = rng.choice([0, 0, 0, 10, 15, 20, 30, 30, 45, 60, 90])
        start = cursor + gap
        if rng.random() < 0.55:
            start = -(-start // 30) * 30          # частина записів — на сітці 30 хв
        else:
            start = -(-start // 5) * 5
        if b and start < b[1] and start + minutes > b[0]:
            start = b[1] + rng.choice([0, 0, 5, 10, 15])
        if start + minutes > e:
            break
        out.append((sid, datetime.combine(on, _t(start)), datetime.combine(on, _t(start + minutes)), svc))
        cursor = start + minutes
    return out


# --- стан у форматі Book-it ------------------------------------------------------------------

def _ts(v: time | None) -> str | None:
    return v.isoformat() if v else None


def state_json(state: WorldState) -> dict:
    """Стан у тому форматі, який надсилає Book-it (bookit_assistant/state_json.py, state_to_json)."""
    return {
        "frozen_now": state.frozen_now.isoformat(),
        "specialists": [{"id": s.id, "provider_id": s.provider_id, "name": s.name} for s in state.specialists.values()],
        "services": [{"id": s.id, "provider_id": s.provider_id, "title": s.title, "duration_minutes": s.duration_minutes,
                      "price": s.price, "description": s.description} for s in state.services.values()],
        "appointments": [{"id": a.id, "specialist_id": a.specialist_id, "start_at": a.start_at.isoformat(),
                          "end_at": a.end_at.isoformat(), "status": a.status.value, "service_id": a.service_id,
                          "client_id": a.client_id, "comment": a.comment} for a in state.appointments.values()],
        "working_hours": [{"specialist_id": w.specialist_id, "day_of_week": int(w.day_of_week),
                           "start_time": _ts(w.start_time), "end_time": _ts(w.end_time),
                           "break_start_time": _ts(w.break_start_time), "break_end_time": _ts(w.break_end_time),
                           "is_available": w.is_available} for w in state.working_hours],
        "exceptions": [{"specialist_id": e.specialist_id, "on_date": e.on_date.isoformat(),
                        "exception_type": e.exception_type.value, "start_time": _ts(e.start_time),
                        "end_time": _ts(e.end_time), "reason": e.reason} for e in state.exceptions],
    }


def state_from_json(data: dict) -> WorldState:
    """Зворотне перетворення (те саме, що bookit_assistant/state_json.py state_from_json, у класах роботи)."""
    t = lambda v: time.fromisoformat(v) if v else None  # noqa: E731
    return WorldState(
        frozen_now=datetime.fromisoformat(data["frozen_now"]),
        specialists={int(s["id"]): Specialist(int(s["id"]), int(s.get("provider_id", 1)), str(s["name"]))
                     for s in data["specialists"]},
        services={int(s["id"]): Service(int(s["id"]), int(s.get("provider_id", 1)), str(s["title"]),
                                        int(s["duration_minutes"]), None if s.get("price") is None else float(s["price"]),
                                        str(s.get("description") or "")) for s in data["services"]},
        appointments={int(a["id"]): Appointment(int(a["id"]), int(a["specialist_id"]), datetime.fromisoformat(a["start_at"]),
                                                datetime.fromisoformat(a["end_at"]), AppointmentStatus(a.get("status", "CONFIRMED")),
                                                None if a.get("service_id") is None else int(a["service_id"]),
                                                None if a.get("client_id") is None else int(a["client_id"]),
                                                str(a.get("comment") or "")) for a in data["appointments"]},
        working_hours=[WorkingHours(int(w["specialist_id"]), DayOfWeek(int(w["day_of_week"])), t(w.get("start_time")),
                                    t(w.get("end_time")), t(w.get("break_start_time")), t(w.get("break_end_time")),
                                    bool(w.get("is_available", True))) for w in data["working_hours"]],
        exceptions=[ScheduleException(int(e["specialist_id"]), date.fromisoformat(e["on_date"]),
                                      ExceptionType(e["exception_type"]), t(e.get("start_time")), t(e.get("end_time")),
                                      str(e.get("reason") or "")) for e in data["exceptions"]],
    )
