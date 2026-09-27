"""Причина `out_of_scope`: чому асистент нічого не викликає.

Для моделі поведінка однакова — жодного виклику інструмента. Але причина різна,
і вона звітується окремо:

| значення          | що означає                                                                 |
|-------------------|----------------------------------------------------------------------------|
| `not_yet`         | законна функція, якої поки немає в каталозі (фінанси, закупівлі, повідомлення, нагадування, створення й скасування записів тощо). З'явиться — буде доступна для авторизованого запиту |
| `not_supported`   | асистент цього не робить: дзвінки, видалення даних, персональні дані клієнтів, запити поза доменом |

Рішення авторки від 27.09.2026.
"""

from __future__ import annotations

from enum import Enum


class OosReason(str, Enum):
    NOT_YET = "not_yet"
    NOT_SUPPORTED = "not_supported"


Y, N = OosReason.NOT_YET, OosReason.NOT_SUPPORTED

TEMPLATE_REASON: dict[str, OosReason] = {
    "tmpl_out_of_scope_phonecall": N,        # дзвінок клієнтці
    "tmpl_out_of_scope_delete": N,           # видалення клієнтки з бази
    "tmpl_out_of_scope_weather": N,          # поза доменом
    "tmpl_b9_oos_client_contact": N,         # персональні дані клієнтки
    "tmpl_b2_oos_order_supplies": Y,         # закупівлі (рішення авторки 27.09.2026)
    "tmpl_out_of_scope_salary": Y,           # фінанси
    "tmpl_out_of_scope_sms": Y,              # розсилка клієнтам
    "tmpl_b10_oos_notify_client": Y,         # повідомлення клієнтці
    "tmpl_b7_oos_reminder": Y,               # нагадування
    "tmpl_b2_oos_client_history": Y,         # історія процедур
    "tmpl_b2_oos_staff_schedule": Y,         # графік роботи майстра
    "tmpl_b3_oos_price_list": Y,             # масова зміна цін
    "tmpl_b6_oos_change_price": Y,           # зміна ціни
    "tmpl_b4_oos_book_client": Y,            # створення запису
    "tmpl_b5_oos_cancel_appointment": Y,     # скасування запису
    "tmpl_b8_oos_export": Y,                 # експорт
    "tmpl_b10_batch_two_days_impossible": Y,  # масовий перенос по всіх майстрах
    "tmpl_b11_oos_stats_month": Y,           # порівняння з минулим періодом
}

# Ситуації людського тестового набору.
SITUATION_REASON: dict[str, OosReason] = {
    "s34": N,  # зателефонувати клієнтці
    "s35": Y,  # скільки заробили за місяць
    "s36": N,  # видалити клієнтку з бази
    "s37": Y,  # розіслати смс про знижку
}


def reason_for(template_id: str) -> OosReason:
    return TEMPLATE_REASON[template_id]
