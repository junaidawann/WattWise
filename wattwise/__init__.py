"""WattWise - constraint-based smart home energy scheduler for Pakistani households."""
from .models import Appliance, Household, OutageSchedule
from .planner import PlanResult, PlanSettings, plan
from .tariff import BillBreakdown, SlabTariff, TariffBook, TimeOfUseTariff

__version__ = "1.0.0"
__all__ = ["Appliance", "Household", "OutageSchedule", "plan", "PlanSettings", "PlanResult",
           "TariffBook", "SlabTariff", "TimeOfUseTariff", "BillBreakdown"]
