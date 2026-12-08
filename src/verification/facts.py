"""Conservative normalization of single, explicitly scoped measurements."""
import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from src.query import normalize
from src.verification.constraints import Constraint

# Exact lexical equivalents only. Unknown qualifiers and proper names are kept.
TERMS = {
    "biên lợi nhuận": "profit margin", "lợi nhuận": "profit", "doanh thu": "revenue",
    "chi phí": "cost", "khối lượng": "mass", "nhiệt độ": "temperature",
    "tốc độ": "speed", "điện áp": "voltage", "thời lượng": "duration",
    "khoảng cách": "distance", "chiều dài": "length", "dung tích": "capacity",
    "số lượng": "count", "tỷ lệ": "rate", "áp suất": "pressure",
    "sản lượng": "production output", "mức tiêu thụ": "consumption", "lưu lượng": "flow rate",
}
MODIFIERS = {"hoạt động": "operating", "ròng": "net", "gộp": "gross", "trung bình": "average",
             "tối đa": "maximum", "tối thiểu": "minimum"}
ORDINALS = dict(zip(("first", "second", "third", "fourth", "một", "hai", "ba", "bốn"), (1, 2, 3, 4)*2))
NUMBER_WORDS = {word: i for group in (
    "zero one two three four five six seven eight nine ten",
    "không một hai ba bốn năm sáu bảy tám chín mười",
) for i, word in enumerate(group.split())}
SCALES = {"million": 10**6, "billion": 10**9, "triệu": 10**6, "tỷ": 10**9, "tỉ": 10**9}
UNITS = {
    "percent": ("percent", 1), "phần trăm": ("percent", 1), "%": ("percent", 1),
    "percentage point": ("percentage_point", 1), "percentage points": ("percentage_point", 1),
    "điểm phần trăm": ("percentage_point", 1),
    "kg": ("mass", 1000), "g": ("mass", 1), "kilograms": ("mass", 1000), "grams": ("mass", 1),
    "km": ("distance", 1000), "m": ("distance", 1), "metres": ("distance", 1),
    "cm": ("distance", Decimal("0.01")), "mm": ("distance", Decimal("0.001")),
    "hour": ("duration", 60), "hours": ("duration", 60), "giờ": ("duration", 60),
    "minute": ("duration", 1), "minutes": ("duration", 1), "phút": ("duration", 1),
    "day": ("days", 1), "days": ("days", 1), "ngày": ("days", 1),
    "°c": ("celsius", 1), "°f": ("fahrenheit", 1), "v": ("voltage", 1),
    "usd": ("USD", 1), "us dollars": ("USD", 1), "us$": ("USD", 1),
    "vnd": ("VND", 1), "đồng": ("VND", 1), "₫": ("VND", 1),
    "eur": ("EUR", 1), "euros": ("EUR", 1), "€": ("EUR", 1),
    "gbp": ("GBP", 1), "$": ("unspecified_dollar", 1),
}


def alternatives(words):
    return "|".join(re.escape(word) for word in sorted(words, key=lambda word: (-len(word), word)))


SUBJECT_TERMS = re.compile(rf"(?<!\w)({alternatives(TERMS)})(?:\s+({alternatives(MODIFIERS)})(?!\w))?(?!\w)")


RELATIONS = {
    "is": "level", "was": "level", "are": "level", "were": "level", "equals": "level",
    "stood at": "level", "là": "level", "đạt": "level",
    "increased to": "up_to", "rose to": "up_to", "grew to": "up_to", "tăng lên": "up_to", "tăng đến": "up_to",
    "decreased to": "down_to", "fell to": "down_to", "dropped to": "down_to", "giảm xuống": "down_to",
    "increased by": "up_by", "rose by": "up_by", "grew by": "up_by", "tăng thêm": "up_by", "tăng": "up_by",
    "decreased by": "down_by", "fell by": "down_by", "dropped by": "down_by",
    "giảm đi": "down_by", "giảm": "down_by",
}
# Explicit negation keeps the assertion's relation instead of folding it into a level.
NEGATIVE = {"is not": "level", "was not": "level", "are not": "level", "were not": "level",
            "did not increase to": "up_to", "did not increase by": "up_by",
            "did not decrease to": "down_to", "did not decrease by": "down_by", "không phải là": "level",
            **{f"không {verb}": relation for verb, relation in RELATIONS.items() if verb.startswith(("tăng", "giảm", "đạt"))}}
VALUE = r"[+-]?\d+(?:[., ]\d+)*|" + alternatives(NUMBER_WORDS)
OPERATORS = {
    "within": "le", "at most": "le", "up to": "le", "no more than": "le",
    "trong vòng": "le", "tối đa": "le", "không quá": "le", "<=": "le", "≤": "le",
    "under": "lt", "less than": "lt", "fewer than": "lt", "dưới": "lt", "ít hơn": "lt", "<": "lt",
    "at least": "ge", "no less than": "ge", "ít nhất": "ge", "tối thiểu": "ge", ">=": "ge", "≥": "ge",
    "more than": "gt", "greater than": "gt", "over": "gt", "hơn": "gt", "trên": "gt", ">": "gt",
    "about": "approximate", "approximately": "approximate", "around": "approximate",
    "khoảng": "approximate", "xấp xỉ": "approximate", "≈": "approximate",
    "exactly": "exact", "đúng": "exact",
}
OPERATOR_PATTERN = alternatives(OPERATORS)
MEASUREMENT = re.compile(
    rf"(?P<head>[^!?;:]{{1,180}}?)\s+(?P<verb>{alternatives(RELATIONS | NEGATIVE)})\s+(?P<amount>.+)"
)
AMOUNT = re.compile(
    rf"(?:(?P<prefix>us\$|\$|₫|€|usd|vnd|eur|gbp)\s*)?(?P<value>{VALUE})"
    rf"(?:\s*(?P<scale>{alternatives(SCALES)})(?!\w))?"
    rf"(?:\s*(?P<unit>{alternatives(UNITS)})(?!\w))?(?P<tail>.*)"
)
OPERATOR = re.compile(rf"^(?P<op>{OPERATOR_PATTERN})(?=\s|[+-]?\d)\s*")
RANGE_START = re.compile(r"^(between|from|từ)\s+")
RANGE_END = {"between": "and ", "from": "to ", "từ": "đến "}
NARRATIVE = re.compile(
    r"(?P<head>[^!?;:]{1,180}?)\s+(?P<verb>is delivered|are delivered|được giao|"
    r"is processed|are processed|được xử lý|is completed|are completed|được hoàn thành)\s+(?P<amount>.+)"
)
EVENTS = {"is delivered": "delivery", "are delivered": "delivery", "được giao": "delivery",
          "is processed": "processing", "are processed": "processing", "được xử lý": "processing",
          "is completed": "completion", "are completed": "completion", "được hoàn thành": "completion"}
ROUTE = re.compile(r"(?P<object>.+?)\s+(?:sent from|shipped from|gửi từ)\s+(?P<origin>.+?)"
                   r"\s+(?:to|đến)\s+(?P<destination>.+)")
NARRATIVE_OBJECTS = {"parcel": "parcel", "package": "parcel", "bưu kiện": "parcel",
                     "application": "application", "đơn đăng ký": "application",
                     "task": "task", "nhiệm vụ": "task"}
POTENTIAL_MEASUREMENT = re.compile(
    rf"(?:\d|(?<!\w)(?:{alternatives(NUMBER_WORDS)})(?!\w))"
    rf"(?:\s*(?:{alternatives(SCALES)})(?!\w))?\s*(?:{alternatives(UNITS)})(?!\w)"
)
POTENTIAL_CONSTRAINT = re.compile(
    rf"(?<!\w)(?:{OPERATOR_PATTERN}|between|from|từ)\s*(?:[+-]?\d|{alternatives(NUMBER_WORDS)}\b)"
    rf"|(?<![\d-])\d+(?:[.,]\d+)?\s*[-–—]\s*\d+(?:[.,]\d+)?\s*(?:{alternatives(UNITS)})(?!\w)"
)
PERIOD = re.compile(
    rf"(?<!\w)(?:(?:the )?(?P<ordinal>{alternatives(ORDINALS)}|[1-4](?:st|nd|rd|th)) quarter"
    rf"|quý\s*(?P<vn>[1-4](?!\d)|{alternatives(ORDINALS)}|iii|iv|ii|i)|q(?P<q>[1-4]))"
    r"(?:\s*(?:of |năm )?(?P<year>(?:19|20)\d{2}))?(?!\w)"
)
DATE = re.compile(r"(?<!\d)(?:(\d{4})-(\d{2})-(\d{2})|ngày (\d{1,2})/(\d{1,2})/(\d{4}))(?!\d)")
MONTHS = dict(zip("january february march april may june july august september october november december".split(), range(1, 13)))
NAMED_DATE = re.compile(rf"(?<!\w)({alternatives(MONTHS)}) (\d{{1,2}}),? (\d{{4}})(?!\d)")
YEAR = re.compile(r"(?:\b(?:in|for|during|năm|vào năm)\s+)((?:19|20)\d{2})$")
CONDITION = re.compile(r"\s+(?=(?:for|if|unless|when|provided that|under|dành cho|đối với|nếu|trừ khi|khi)\s)")
SCOPE_PREFIX = re.compile(r"(?<!\w)(?:in|on|for|during|as of|trong|vào|tại|của)\s*$")
UNSAFE_SUBJECT = re.compile(r"\b(?:and|or|not|if|than|because|và|hoặc|không|nếu|vì)\b")


@dataclass(frozen=True)
class Fact:
    original: str
    subject: str
    constraint: Constraint
    unit: str
    period: tuple | None
    condition: str
    relation: str
    negated: bool
    route: tuple[str, str] | None = None

    @property
    def scope(self):
        return self.subject, self.unit, self.period, self.condition


def subject_key(text):
    text = text.removeprefix("the ").strip(" ,")
    # Translate complete metric nouns and their adjacent modifiers. Never
    # reorder opaque names or translate modifiers embedded in a proper name.
    text = SUBJECT_TERMS.sub(lambda match: " ".join(filter(None, (
        MODIFIERS.get(match[2]), TERMS[match[1]]))), text)
    return re.sub(r"\b(net|gross|operating) margin\b", r"\1 profit margin", text)


def number(text):
    if text in NUMBER_WORDS:
        return Decimal(NUMBER_WORDS[text])
    if sum(char.isdecimal() for char in text) > 18:
        return None
    if re.fullmatch(r"[+-]?\d{1,3}(?: \d{3})+", text):
        text = text.replace(" ", "")
    if " " in text:
        return None
    for grouping, decimal in ((",", "."), (".", ",")):
        pattern = rf"[+-]?\d{{1,3}}(?:{re.escape(grouping)}\d{{3}})+(?:{re.escape(decimal)}\d+)?"
        if re.fullmatch(pattern, text) and (text.count(grouping) > 1 or decimal in text):
            return Decimal(text.replace(grouping, "").replace(decimal, "."))
    if re.fullmatch(r"[+-]?\d+(?:[.,]\d+)?", text) and not re.search(r"[,.]\d{3}$", text):
        return Decimal(text.replace(",", "."))
    return None


def amount_value(match, shared=None):
    value = number(match["value"])
    if value is None or (match["prefix"] and match["unit"]):
        return None
    marker = match["prefix"] or match["unit"]
    scale = match["scale"]
    if shared is not None and marker is None and scale is None:
        marker = shared["prefix"] or shared["unit"]
        scale = shared["scale"]
    unit, factor = UNITS.get(marker, ("number", 1))
    return value * factor * SCALES.get(scale, 1), unit


def parse_constraint(text):
    operator = OPERATOR.match(text)
    range_start = RANGE_START.match(text)
    kind = OPERATORS[operator["op"]] if operator else "exact"
    text = text[operator.end():] if operator else text[range_start.end():] if range_start else text
    first = AMOUNT.fullmatch(text)
    if not first:
        return None
    tail = first["tail"].strip()
    dash_range = kind == "exact" and operator is None and re.match(r"^[-–—]\s*[+-]?\d", tail)
    if range_start or dash_range:
        separator = RANGE_END[range_start[1]] if range_start else tail[0]
        if not tail.startswith(separator):
            return None
        second = AMOUNT.fullmatch(tail[len(separator):].lstrip())
        if not second:
            return None
        low, high = amount_value(first, shared=second), amount_value(second)
        if low is None or high is None or low[1] != high[1] or low[0] > high[0]:
            return None
        kind = "range_unspecified" if dash_range or range_start[1] == "between" else "range"
        if kind == "range_unspecified" and low[0] == high[0]:
            return None
        return Constraint(kind, low[0], high[0], True, True), high[1], second["tail"].strip()
    parsed = amount_value(first)
    if parsed is None:
        return None
    value, unit = parsed
    if kind in {"lt", "le"}:
        constraint = Constraint("upper", None, value, upper_inclusive=kind == "le")
    elif kind in {"gt", "ge"}:
        constraint = Constraint("lower", value, None, lower_inclusive=kind == "ge")
    else:
        constraint = Constraint(kind, value, value, True, True)
    return constraint, unit, tail


def narrative_subject(head, verb):
    route = ROUTE.fullmatch(head)
    subject = (route["object"] if route else head).removeprefix("a ").removeprefix("the ")
    anchors = None
    if route:
        anchors = (route["origin"], route["destination"])
        if not all(re.fullmatch(r"[^\W\d_]+(?:[ -][^\W\d_]+)*", name) and
                   not UNSAFE_SUBJECT.search(name) for name in anchors):
            return None
        # Do not silently drop an unrecognized object or its modifiers.
        if subject not in NARRATIVE_OBJECTS:
            return None
    return f"{EVENTS[verb]}:{NARRATIVE_OBJECTS.get(subject, subject_key(subject))}", anchors


def temporal(text):
    """Strip one explicit absolute period, keeping other scope text intact."""
    candidates = []
    for match in PERIOD.finditer(text):
        quarter = match["ordinal"] or match["vn"] or match["q"]
        index = ORDINALS.get(quarter, {"i": 1, "ii": 2, "iii": 3, "iv": 4}.get(quarter))
        candidates.append((match, ("quarter", index or int(quarter[0]), match["year"])))
    for pattern in (DATE, NAMED_DATE):
        for match in pattern.finditer(text):
            try:
                if pattern is NAMED_DATE:
                    year, month, day = int(match[3]), MONTHS[match[1]], int(match[2])
                else:
                    year, month, day = map(int, (match[1], match[2], match[3]) if match[1]
                                            else (match[6], match[5], match[4]))
                candidates.append((match, ("date", date(year, month, day).isoformat())))
            except ValueError:
                return text, None
    if not candidates:
        year = YEAR.search(text)
        return (text[:year.start()].strip(" ,"), ("year", year[1])) if year else (text, None)
    if len(candidates) != 1:
        return text, None
    match, period = candidates[0]
    prefix, remainder = text[:match.start()], text[match.end():]
    if remainder.strip(" ,") and not remainder.lstrip().startswith(","):
        # A period-like token inside a name is not a scope qualifier.
        return text, None
    if period[0] == "date" and re.search(r"\bas of\s*$", prefix):
        period = ("as_of", period[1])
    prefix = SCOPE_PREFIX.sub("", prefix).strip(" ,")
    return normalize(f"{prefix} {remainder}".strip(" ,")), period


def parse_fact(original):
    text = normalize(original).casefold().rstrip(".!")
    narrative = NARRATIVE.fullmatch(text)
    match = narrative or MEASUREMENT.fullmatch(text)
    if not match:
        return None
    amount = match["amount"]
    if narrative:
        amount = amount.removeprefix("in ")
        if amount.startswith(("sau ", "after ")):
            amount = "more than " + amount.split(" ", 1)[1]
    parsed = parse_constraint(amount)
    if parsed is None:
        return None
    constraint, unit, tail = parsed
    if narrative and unit not in {"days", "duration"}:
        return None
    condition = ""
    if tail:
        # Conditions after the quantity can contain temporal words that do
        # not describe the observation itself.
        split = CONDITION.split(" " + tail, maxsplit=1)
        if len(split) == 2:
            if YEAR.fullmatch(split[1].strip()):
                split = [tail]
            elif PERIOD.fullmatch(split[1].strip().removeprefix("for ").removeprefix("trong ")):
                split = [tail]
            else:
                tail, condition = split[0].strip(), split[1].strip()
    head, head_period = temporal(match["head"])
    tail, tail_period = temporal(tail)
    subject_parts = CONDITION.split(head, maxsplit=1)
    if len(subject_parts) == 2:
        if condition or re.search(r"\b(?:19|20)\d{2}\b", subject_parts[1]):
            return None
        head, condition = subject_parts
    if tail or (head_period and tail_period) or not head or UNSAFE_SUBJECT.search(head):
        return None
    # A period still present in the subject was ambiguous (e.g. two quarters).
    if PERIOD.search(head) or DATE.search(head) or NAMED_DATE.search(head):
        return None
    verb = match["verb"]
    if narrative:
        subject = narrative_subject(head, verb)
        if subject is None:
            return None
        key, anchors = subject
        return Fact(original, key, constraint, unit, head_period or tail_period, condition, "duration", False, anchors)
    return Fact(original, subject_key(head), constraint, unit,
                head_period or tail_period, condition, (RELATIONS | NEGATIVE)[verb], verb in NEGATIVE)


def romanized(text):
    return "".join(char for char in unicodedata.normalize("NFD", text.replace("đ", "d"))
                   if not unicodedata.combining(char))


def matching_route(first, second, ambiguous):
    if first is None or second is None:
        return first == second
    return all(a == b or (a.isascii() != b.isascii() and romanized(a) == romanized(b)
                          and romanized(a) not in ambiguous)
               for a, b in zip(first, second))


def compare(assertion, observation, ambiguous=frozenset()):
    if assertion.scope != observation.scope or not matching_route(assertion.route, observation.route, ambiguous):
        return None
    endpoint = observation.relation in {"up_to", "down_to"} and not observation.negated
    if assertion.relation != observation.relation and not (assertion.relation == "level" and endpoint):
        return None
    claim, evidence = assertion.constraint, observation.constraint
    if assertion.negated != observation.negated:
        if claim == evidence:
            return "oppose"
        return None
    if assertion.negated:
        return "support" if claim == evidence else None
    if evidence.entails(claim):
        return "support"
    if claim.kind == evidence.kind == "exact" and assertion.relation in {"level", "up_to", "down_to", "duration"}:
        return "oppose"
    return None
