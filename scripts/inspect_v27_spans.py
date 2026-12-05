"""Compare parse coverage with traceable span candidates on development passages."""
import json
import re
from pathlib import Path

from src.verification.alignment import BRAND, IDENTIFIER, ORG, YEAR
from src.verification.facts import parse_fact


PATTERNS = {
    "subject": re.compile("|".join(f"(?:{item.pattern})" for item in (ORG, BRAND, IDENTIFIER))),
    "attribute": re.compile(r"\b(?:lợi nhuận trước thuế|doanh thu thuần|thị phần|tín chỉ|net revenue|"
                            r"profit before tax|market share|credits?|readiness probes?|startup probes?)\b", re.I),
    "relation": re.compile(r"\b(?:reached|reported|requires?|waits?|execute|đạt|ghi nhận|yêu cầu|không thực hiện)\b", re.I),
    "quantity": re.compile(r"[+-]?\d+(?:[.,]\d+)*\s*(?:%|tỷ đồng|tín chỉ|credits?|billion|kg)(?!\w)", re.I),
    "period": YEAR,
    "qualifier": re.compile(r"\b(?:net|gross|consolidated|export|before tax|within|more than|"
                            r"thuần|hợp nhất|xuất khẩu|trước thuế|trong vòng|hơn)\b", re.I),
    "condition": re.compile(r"\b(?:if|unless|when|except|only|nếu|trừ khi|khi|chỉ)\b", re.I),
    "polarity": re.compile(r"\b(?:not|never|không|chưa)\b", re.I),
}
PASSAGES = ("dntu:006", "dntu:008", "vnm-vi:035", "ht1:002", "fpt-release:001", "fpt-agm:017", "k-probe:004")


def main():
    root = Path("results")
    corpus = json.loads((root / "v26-source-cache/passages.json").read_bytes())
    passages = {item["id"]: item for doc in corpus for item in doc["passages"]}
    rows = []
    for pid in PASSAGES:
        passage = passages[pid]
        raw = passage["text"]
        slots = {name: [{"start": match.start(), "end": match.end(), "text": match[0]}
                        for match in pattern.finditer(raw)] for name, pattern in PATTERNS.items()}
        rows.append({"id": pid, "page": passage["page"], "complete_deterministic_parse": parse_fact(raw) is not None,
                     "candidate_spans": slots})
    result = {"method": "Unlinked, character-offset candidates. Presence does not establish scope, truth or extraction accuracy.",
              "cases": rows, "coverage": {name: sum(bool(row["candidate_spans"][name]) for row in rows)
                                         for name in PATTERNS},
              "complete_deterministic_parses": sum(row["complete_deterministic_parse"] for row in rows)}
    (root / "v27-extraction-spans.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(result["complete_deterministic_parses"], result["coverage"])


if __name__ == "__main__":
    main()
