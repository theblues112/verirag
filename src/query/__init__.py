import re
import unicodedata
from dataclasses import dataclass
from collections import Counter

from langdetect import DetectorFactory, LangDetectException, detect

DetectorFactory.seed = 0
VI = set("của và có là bao nhiêu tăng giảm năm ngoái không trong một với cho từ được giá bản báo cáo những này trên theo đã cần gì tại nào số thời gian".split())
EN = set("the is are was were how much many what when which for from with not revenue percent report total during year compared expenses policy must and of in to".split())


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def language(text):
    words = re.findall(r"[^\W\d_]+", normalize(text).casefold())
    vi = sum(word in VI or bool(re.search(r"[ăđơưạ-ỹ]", word)) for word in words)
    en = sum(word in EN for word in words)
    if en and vi:
        return "mixed"
    if vi:
        return "vi"
    if en:
        return "en"
    if len(words) >= 3:
        try:
            result = detect(" ".join(words))
            return result if result in {"en", "vi"} else "unknown"
        except LangDetectException:
            pass
    return "unknown"


@dataclass(frozen=True)
class Query:
    original_query: str
    text: str
    language: str

    def response_language(self, preference):
        if preference != "auto":
            return preference
        labels = Counter(language(sentence) for sentence in re.split(r"[.!?]+", self.text) if sentence.strip())
        if labels["en"] > labels["vi"] and labels["en"] >= labels["mixed"]:
            return "en"
        return "vi" if labels["vi"] or labels["mixed"] else "en"


def analyze(text):
    return Query(text, normalize(text), language(text))
