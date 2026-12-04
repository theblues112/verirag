"""Conservative cross-language surface alignment for inconclusive claims."""
import re
from dataclasses import replace
from datetime import date

from src.query import normalize
from src.verification.facts import MONTHS, alternatives, parse_fact


# Phrase substitutions preserve qualifiers and unfamiliar entity names.
EQUIVALENTS = {
    "độ sâu": "depth", "hồ chứa": "reservoir", "mét": "metres", "meters": "metres",
    "kiện hàng": "package", "khối lượng": "mass", "weighs": "mass is",
    "thời gian lưu giữ": "retention period",
    "chu kỳ lấy mẫu": "sampling interval", "cảm biến độ ẩm": "humidity sensor",
    "cảm biến nhiệt độ": "temperature sensor", "nhật ký kiểm tra": "audit logs",
    "bắt đầu lúc": "begins at", "starts at": "begins at",
    "12 giờ trưa": "noon", "midday": "noon", "12 giờ đêm": "midnight",
    "kéo dài": "is", "có retention period": "retention period",
    "có sampling interval": "sampling interval",
    "hết hạn vào ngày": "expire on", "expires on": "expire on",
}
PHRASES = re.compile(rf"(?<!\w)(?:{alternatives(EQUIVALENTS)})(?!\w)")
ATTRIBUTES = r"depth|mass|retention period|sampling interval|speed|temperature|length|width|height|pressure"
POSSESSIVE = re.compile(
    rf"^((?:{ATTRIBUTES})) (?:of|của) (?:the )?(.+?)(?=\s+(?:is|was|không phải là|là)\s)"
)
PASSIVE_RETENTION = re.compile(r"^(.+?) (?:is|are) retained for (?=\d)")
SAMPLING = re.compile(r"^(.+?) lấy mẫu mỗi (.+?) một lần$")
ROUTED_EVENT = re.compile(
    r"^(.+?) delivery from (.+?) to (.+?) (?:is completed|is delivered) (?=within|in |under |after )"
)
VI_MONTHS = dict(zip(
    ("một", "hai", "ba", "tư", "năm", "sáu", "bảy", "tám", "chín", "mười", "mười một", "mười hai"),
    range(1, 13),
))
EN_DAY = re.compile(rf"\b({alternatives(MONTHS)}) (\d{{1,2}})\b(?!,? \d{{4}})")
VI_DAY = re.compile(rf"\b(\d{{1,2}}) tháng ({alternatives(VI_MONTHS)}|\d{{1,2}})\b(?! (?:năm )?\d{{4}})")
EN_CLOCK = re.compile(r"\b(1[0-2]|[1-9])(?::([0-5]\d))?\s*([ap])\.?m\b\.?")
VI_CLOCK = re.compile(r"\b(1[0-2]|[1-9]) giờ(?: ([0-5]?\d) phút)? (sáng|chiều|tối)\b")
EXPLICIT_TIME = re.compile(r"\b(?:clock-\d{2}-\d{2}|month-day-\d{2}-\d{2})\b")


def clock(hour, minute, afternoon):
    return f"clock-{int(hour) % 12 + (12 if afternoon else 0):02}-{int(minute or 0):02}"


def month_day(month, day, original):
    try:
        value = date(2000, int(month), int(day))
    except ValueError:
        return original
    return f"month-day-{value.month:02}-{value.day:02}"


def canonical(text):
    text = normalize(text).casefold().rstrip(".!")
    text = PHRASES.sub(lambda match: EQUIVALENTS[match[0]], text)
    text = re.sub(r"\bcủa (?=năm (?:19|20)\d{2}\b)", "", text)
    text = re.sub(r"(?<=\w) sâu (?=\d)", " depth là ", text)
    text = POSSESSIVE.sub(r"\2 \1", text)
    text = PASSIVE_RETENTION.sub(r"\1 retention period is ", text)
    text = SAMPLING.sub(r"\1 sampling interval is \2", text)
    text = ROUTED_EVENT.sub(r"\1 sent from \2 to \3 is delivered ", text)
    text = EN_DAY.sub(lambda m: month_day(MONTHS[m[1]], m[2], m[0]), text)
    text = VI_DAY.sub(lambda m: month_day(VI_MONTHS.get(m[2], m[2]), m[1], m[0]), text)
    text = EN_CLOCK.sub(lambda m: clock(m[1], m[2], m[3] == "p"), text)
    # Twelve in Vietnamese needs an explicit noon/midnight wording.
    text = VI_CLOCK.sub(lambda m: clock(m[1], m[2], m[3] != "sáng") if m[1] != "12" else m[0], text)
    text = re.sub(r"\b(noon|midnight)\b", lambda m: clock(12, 0, m[0] == "noon"), text)
    return text


def recovered_fact(text):
    fact = parse_fact(canonical(text))
    return replace(fact, original=text) if fact else None
