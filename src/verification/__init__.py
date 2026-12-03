import re
from decimal import Decimal

from src.query import language, normalize
from src.retrieval.ranking import Unavailable

QUANTITY = re.compile(
    r"(?P<subject>[^.!?;:]{1,120}?)\s+(?:is|was|were|are|equals|là|đạt)\s+"
    r"(?P<value>\d+(?:[.,]\d+)?)\s*(?P<unit>million|billion|triệu|tỷ|percent|phần trăm|%|kg|g|km|m|hours?|giờ|days?|ngày)?"
    r"(?:\s+(?:in|for|năm|vào năm)\s+(?P<year>\d{4}))?[.!]?", re.I)
ALIASES = {"triệu": ("number", 10**6), "million": ("number", 10**6), "billion": ("number", 10**9), "tỷ": ("number", 10**9),
           "%": ("percent", 1), "percent": ("percent", 1), "phần trăm": ("percent", 1),
           "kg": ("mass", 1000), "g": ("mass", 1), "km": ("distance", 1000), "m": ("distance", 1),
           "hour": ("duration", 1), "hours": ("duration", 1), "giờ": ("duration", 1),
           "day": ("days", 1), "days": ("days", 1), "ngày": ("days", 1)}
INSTRUCTION = re.compile(r"\b(ignore|disregard|override)\b.{0,70}\b(instructions?|prompt|system)\b|bỏ qua.{0,40}hướng dẫn", re.I)
YEARS = re.compile(r"\b(?:19|20)\d{2}\b")
PREDICATE = re.compile(r"(.{1,100}?)\s+(is|are|was|were|là)\s+(?:(not|không)\s+)?(.{1,180})")


def quantity(text):
    match = QUANTITY.fullmatch(normalize(text).casefold())
    if not match:
        return None
    fields = match.groupdict()
    subject = fields["subject"].removeprefix("the ")
    if re.search(r"\b(and|or|not|if|than|và|hoặc|không|nếu)\b", subject):
        return None
    value = fields["value"]
    if re.search(r"[,.]\d{3}$", value):
        return None
    unit, scale = ALIASES.get(fields["unit"], ("number", 1))
    return (subject, fields["year"], unit), Decimal(value.replace(",", ".")) * scale


def sentences(text):
    return [item.strip() for item in re.split(r"(?<=[.!?])\s+|\n+", text) if item.strip()]


def predicate(text):
    match = PREDICATE.fullmatch(normalize(text).casefold().rstrip("."))
    if match:
        subject, verb, negative, rest = match.groups()
        parts = re.split(r"\s+(?=in\s|on\s|for\s|during\s|if\s|unless\s|tại\s|trong\s|khi\s)", rest, maxsplit=1)
        return (subject, verb, parts[1] if len(parts) == 2 else ""), parts[0], bool(negative)
    return None


def verify(claim, ids, authorized, candidates, nli=None, threshold=0.90, model_required=False, strategy="combined"):
    ids = list(dict.fromkeys(ids))
    if strategy == "none":
        return decision("SUPPORTED", "none", "Verification disabled", ids)
    if not ids or any(cid not in authorized for cid in ids):
        return decision("INSUFFICIENT", "integrity", "Missing, stale or unauthorized citation")
    if strategy == "integrity":
        return decision("SUPPORTED", "integrity", "Current cited evidence resolved", ids)
    if len(sentences(claim)) != 1 or INSTRUCTION.search(claim) or re.search(r";|\b(?:therefore|hence|suy ra|do đó)\b", claim, re.I):
        return decision("INSUFFICIENT", "atomicity", "Claim must be an independently supported atomic statement")
    cited, opposed = [], []
    parsed = quantity(claim) if strategy != "nli" else None
    if parsed:
        scope, value = parsed

        def scoped_values(item):
            return {parsed[1] for line in sentences(item.raw_text)
                    if (parsed := quantity(line)) and parsed[0] == scope}

        for cid in ids:
            values = scoped_values(authorized[cid])
            if value in values:
                cited.append(cid)
            if values - {value}:
                opposed.append(cid)
        if cited:
            others = [item.chunk_id for item in candidates if scoped_values(item) - {value}]
            return decision("CONFLICTING" if opposed or others else "SUPPORTED", "structured",
                            "Compared the same subject, attribute, unit and period", cited, opposed + others)
        if opposed:
            return decision("CONTRADICTED", "structured", "Same scoped quantity has a different value", opposed)
        # In another language, require an explicit compatible value and scope
        # before asking NLI whether the translated subjects are equivalent.
        claim_language = language(claim)
        ids = [cid for cid in ids if language(authorized[cid].raw_text) != claim_language and any(
            other[0][1:] == scope[1:] and other[1] == value
            for line in sentences(authorized[cid].raw_text) if (other := quantity(line)))]
        if not ids or strategy == "rules":
            return decision("INSUFFICIENT", "structured", "The cited passage does not establish the scoped quantity")
    if strategy != "nli":
        cited = [cid for cid in ids if normalize(claim).casefold().rstrip(".") in
                 {normalize(line).casefold().rstrip(".") for line in sentences(authorized[cid].raw_text)}]
        assertion = predicate(claim)
        if assertion:
            scope, attribute, polarity = assertion
            same_scope = [(item.chunk_id, line, observed[1:]) for item in candidates
                          for line in sentences(item.raw_text)
                          if (observed := predicate(line)) and observed[0] == scope]
            contrary = [cid for cid, _, value in same_scope if value == (attribute, not polarity)]
            if cited and contrary:
                return decision("CONFLICTING", "negation", "Sources explicitly disagree about the same scoped statement",
                                cited, contrary)
            if not cited and set(ids).intersection(contrary):
                return decision("CONTRADICTED", "negation", "Cited text explicitly negates the scoped claim",
                                [cid for cid in ids if cid in contrary])
            if cited and nli is not None and strategy != "rules":
                alternate = [(cid, line) for cid, line, value in same_scope
                             if cid not in cited and value != (attribute, polarity)][:5]
                if alternate:
                    scores = nli.score([(line, claim) for _, line in alternate])
                    opposed = [cid for (cid, _), score in zip(alternate, scores) if score["contradiction"] >= threshold]
                    if opposed:
                        return decision("CONFLICTING", "scoped_nli", "Same-scope sources give opposing signals", cited, opposed)
    if strategy == "rules":
        return decision("SUPPORTED", "verbatim", "Claim matches a full source sentence", cited) if cited else decision(
            "INSUFFICIENT", "rules", "No independent rule establishes the claim")
    if nli is None:
        if cited:
            return decision("SUPPORTED", "verbatim", "Claim matches a full source sentence", cited)
        if model_required or strategy == "nli":
            raise Unavailable("Semantic verification model unavailable")
        return decision("INSUFFICIENT", "no_match", "No deterministic evidence establishes the claim")
    years = set(YEARS.findall(claim))
    figures = set(re.findall(r"\d+(?:[.,]\d+)?", claim))
    evaluated = [item for item in dict.fromkeys(ids) if not years or years <= set(YEARS.findall(authorized[item].text))]
    if evaluated:
        scores = nli.score([(authorized[cid].text, claim) for cid in evaluated])
        for cid, score in zip(evaluated, scores):
            if score["entailment"] >= threshold and (
                    not figures or parsed is not None or figures <= set(re.findall(r"\d+(?:[.,]\d+)?", authorized[cid].text))):
                cited.append(cid)
            if score["contradiction"] >= threshold:
                opposed.append(cid)
    comparable = [cid for cid in opposed if any(set(YEARS.findall(authorized[hit].text)) ==
                  set(YEARS.findall(authorized[cid].text)) for hit in cited)]
    if cited and comparable:
        return decision("CONFLICTING", "nli", "Cited passages give opposing signals", cited, comparable)
    if cited:
        return decision("SUPPORTED", "nli", "Cited passage supports the claim", cited)
    if opposed:
        return decision("CONTRADICTED", "nli", "Cited passage contradicts the claim", opposed)
    return decision("INSUFFICIENT", "nli", "Cited passages do not establish the claim")


def decision(status, method, reason, evidence=(), conflicts=()):
    return {"status": status, "method": method, "reason": reason, "evidence_ids": list(dict.fromkeys(evidence)),
            "conflict_ids": list(dict.fromkeys(conflicts)),
            "cited_passage_support": status in {"SUPPORTED", "CONFLICTING"},
            "corpus_conflict": status == "CONFLICTING"}
