
import logging
import re

logger = logging.getLogger(__name__)

_WEEKDAY_CRON = {
    "monday": "1",
    "tuesday": "2",
    "wednesday": "3",
    "thursday": "4",
    "friday": "5",
    "saturday": "6",
    "sunday": "0",
}


def schedule_from_nl(text: str) -> str:
    t = text.strip().lower()
    if not t:
        return "0 * * * *"

    if re.fullmatch(r"\S+(\s+\S+){4}", t):
        return t

    m = re.fullmatch(r"every\s+(\d+)\s*(s|sec|secs|seconds)", t)
    if m:
        return f"* * * * * */{m.group(1)}"

    m = re.fullmatch(r"every\s+(\d+)\s*(m|min|mins|minutes)", t)
    if m:
        return f"*/{m.group(1)} * * * *"

    m = re.fullmatch(r"every\s+(\d+)\s*(h|hr|hrs|hours)", t)
    if m:
        return f"0 */{m.group(1)} * * *"

    m = re.fullmatch(r"every\s+(\d+)\s*(d|day|days)", t)
    if m:
        return f"0 0 */{m.group(1)} * *"

    m = re.fullmatch(
        r"every\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
        r"(?:\s+(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)?)?",
        t,
    )
    if m:
        day = m.group(1)
        hour_str, minute_str, ampm = m.group(2), m.group(3), m.group(4)

        hh = int(hour_str) if hour_str else 0
        mm = minute_str if minute_str else "0"

        if ampm == "pm" and hh < 12:
            hh += 12
        elif ampm == "am" and hh == 12:
            hh = 0

        return f"{mm} {hh} * * {_WEEKDAY_CRON[day]}"

    presets = {
        "hourly": "0 * * * *",
        "daily": "0 0 * * *",
        "weekly": "0 0 * * 0",
        "monthly": "0 0 1 * *",
    }
    if t in presets:
        return presets[t]

    logger.debug("Could not parse NL schedule '%s', returning as-is", text)
    return text
