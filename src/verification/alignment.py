"""Evidence guards for explicit names, identifiers and jointly cited claims."""
import re

from src.query import normalize
from src.verification.facts import romanized


IDENTIFIER = re.compile(r"\b(?:[A-Z]{3,}[0-9]*|[A-Z]{2,}[0-9][A-Z0-9-]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b")
METRIC = re.compile(r"\b(?:credits?|revenue|profit|salary|price|capacity|weight|population|"
                    r"tín chỉ|doanh thu|lợi nhuận|lương|giá|công suất|khối lượng)\b", re.I)
ORG = re.compile(r"\b([A-ZÀ-Ỹ][\w-]*(?: [A-ZÀ-Ỹ][\w-]*){0,4}) (University|College|Corporation|Inc\.|Ltd\.)"
                 r"|\b(?:Trường )?Đại học ([A-ZÀ-Ỹ][\w-]*(?: [A-ZÀ-Ỹ][\w-]*){0,4})")
BRAND = re.compile(r"\b([A-ZÀ-Ỹ][a-zà-ỹ]+(?:[ -][A-ZÀ-Ỹ][a-zà-ỹ]+){0,2})"
                   r"(?=(?:['’]s)?\s+(?:revenue|profit|salary|price|capacity|weight|recorded|reported)\b)")
YEAR = re.compile(r"\b(?:FY\s*)?((?:19|20)\d{2})\b", re.I)
NUMBER = re.compile(r"\b\d+(?:[.,]\d+)?\b")
NON_ENTITY = {"VND", "USD", "EUR", "GBP", "PDF", "FY", "UTC", "ICT", "GDP", "VAT", "CPI"}


def key(text):
    return romanized(normalize(text).casefold()).replace("’", "'").strip(" .")


def explicit_names(text):
    names = {f"{match[1]} {match[2]}" if match[1] else match[3] for match in ORG.finditer(text)}
    names.update(BRAND.findall(text))
    names.update(match[0] for match in IDENTIFIER.finditer(text) if match[0] not in NON_ENTITY)
    return names


def aliases(name):
    words = key(name).split()
    variants = {key(name)}
    if len(words) > 2 and words[-1] in {"university", "college", "corporation", "inc", "ltd"}:
        variants.add(" ".join(words[:-1]))
    if len(words) >= 2:
        initials = "".join(word[0] for word in words)
        if len(initials) >= 3:
            variants.add(initials)
    return variants


def mentions(name, text):
    value = key(text)
    return any(re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", value) for alias in aliases(name))


def alignment_issue(claim, passages, question="", *, require_anchors=True):
    """Return a reason when explicit quantitative scope cannot be grounded."""
    if not METRIC.search(claim) and not YEAR.search(claim):
        return None
    names = explicit_names(claim)

    def grounded(name):
        return any(mentions(name, passage) or any(key(name) in aliases(other) for other in explicit_names(passage))
                   for passage in passages)

    if require_anchors and not all(map(grounded, names)):
        return "Cited evidence does not establish the claimed entity or identifier"
    requested = explicit_names(question)
    if require_anchors and len(requested) == 1 and not names and not grounded(next(iter(requested))):
        return "Cited evidence does not establish the single entity requested"
    if len(requested) == len(names) == 1:
        asked, stated = next(iter(requested)), next(iter(names))
        if not aliases(asked) & aliases(stated) and not any(mentions(asked, p) and mentions(stated, p) for p in passages):
            return "Requested and claimed entities could not be aligned"
    years = set(YEAR.findall(claim))
    if years and not years <= set(YEAR.findall(" ".join(passages))):
        return "Cited evidence does not establish the claimed reporting period"
    if require_anchors and len(years) == 1 and METRIC.search(claim):
        competing_periods = set(YEAR.findall(" ".join(passages))) - years
        values = set(NUMBER.findall(claim)) - years
        if competing_periods and values and not any(
            (years <= set(YEAR.findall(line)) and not set(YEAR.findall(line)) & competing_periods
             and values <= set(NUMBER.findall(line)))
            for passage in passages for line in re.split(r"(?<=[.!?])\s+|\n+", passage)
        ):
            return "Multiple reporting periods leave the claimed value unaligned"
    requested_years = set(YEAR.findall(question))
    if len(requested_years) == len(years) == 1 and requested_years != years:
        return "Claim does not address the requested reporting period"
    if require_anchors and len(requested_years) == 1 and not years and not requested_years <= set(
            YEAR.findall(" ".join(passages))):
        return "Cited evidence does not establish the requested reporting period"
    return None
