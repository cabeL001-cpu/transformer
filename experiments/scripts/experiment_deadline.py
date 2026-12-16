from datetime import datetime
import os
from zoneinfo import ZoneInfo


def read_deadline(variable):
    # The environment value is an ISO 8601 date and time. A missing offset
    # means Asia/Shanghai, and an unset or empty value leaves the deadline open.
    value = os.environ.get(variable, "").strip()
    if not value:
        return None
    try:
        deadline = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{variable} must be an ISO 8601 date and time") from exc
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=ZoneInfo("Asia/Shanghai"))
    return deadline


def deadline_passed(deadline):
    return deadline is not None and datetime.now(deadline.tzinfo) >= deadline
