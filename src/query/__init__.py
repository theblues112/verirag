import json
import re
import unicodedata
from pathlib import Path
from typing import NamedTuple

CODE = re.compile(r"\b[A-Z]{3,4}\d{4}[A-Z]?\b", re.I)
TERMINOLOGY = json.loads(
    (Path(__file__).resolve().parents[2] / "data/terminology.json").read_text(encoding="utf-8")
)
ALIASES = TERMINOLOGY["aliases"]


class Query(NamedTuple):
    text: str
    language: str
    expanded: str
    entities: tuple[str, ...]
    intent: str


def analyze(question, override=None):
    original = unicodedata.normalize("NFC", " ".join(question.split()))
    original = CODE.sub(lambda match: match[0].upper(), original)
    lower = original.casefold()
    found = [value for alias, value in ALIASES.items() if re.search(rf"\b{alias}\b", lower)]
    vietnamese = bool(found or re.search(r"[ăâđêôơưạ-ỹ]", lower))
    english = bool(re.search(r"\b(credits?|hours?|fall|what|how|track|prerequisites?)\b", lower))
    if not vietnamese and not english and len(lower.split()) >= 4:
        from langdetect import DetectorFactory, LangDetectException, detect

        DetectorFactory.seed = 0
        try:
            vietnamese = detect(CODE.sub("", lower)) == "vi"
        except LangDetectException:
            pass
    language = override or ("mixed" if vietnamese and english else "vi" if vietnamese else "en")
    expanded = " ".join(dict.fromkeys([original, *found]))
    entities = tuple(dict.fromkeys(code.upper() for code in CODE.findall(expanded)))
    intent = next((key for key in ("prerequisites", "credits", "hours") if key in expanded.casefold()), "general")
    return Query(original, language, expanded, entities, intent)
