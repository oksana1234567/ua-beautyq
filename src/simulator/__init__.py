"""ScheduleSimulator — детермінований execution-оракул UA-BEAUTYQ."""

from .effect import FieldChange, WorldEffect, execution_accuracy
from .predicates import (
    find_free_starts,
    generate_slots,
    has_conflict,
    is_active,
    overlaps,
)
from .seed import FROZEN_NOW, build_adversarial_seed
from .simulator import ScheduleSimulator
from .state import (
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

__all__ = [
    "Appointment",
    "AppointmentStatus",
    "DayOfWeek",
    "ExceptionType",
    "FieldChange",
    "FROZEN_NOW",
    "ScheduleException",
    "ScheduleSimulator",
    "Service",
    "Specialist",
    "WorkingHours",
    "WorldEffect",
    "WorldState",
    "build_adversarial_seed",
    "execution_accuracy",
    "find_free_starts",
    "generate_slots",
    "has_conflict",
    "is_active",
    "overlaps",
]
