from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo


def current_datetime(timezone: str = "local") -> str:
    """Return the current date and time, optionally in a named timezone."""

    if timezone in ("", "local", "Local"):
        now = datetime.now().astimezone()
    else:
        try:
            now = datetime.now(ZoneInfo(timezone))
        except Exception as exc:
            raise ValueError(f"unknown timezone: {timezone}") from exc

    return (
        f"{now.isoformat(timespec='seconds')} "
        f"({now.strftime('%A, %d %B %Y')}, tz={now.tzname()})"
    )


def date_add(start: str, days: int) -> str:
    """Add (or subtract) whole days to an ISO date such as 2026-11-23."""

    if isinstance(days, bool) or not isinstance(days, int):
        raise ValueError("days must be an integer")

    try:
        base = date.fromisoformat(start)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "start must be an ISO date such as 2026-11-23"
        ) from exc

    return (base + timedelta(days=days)).isoformat()
