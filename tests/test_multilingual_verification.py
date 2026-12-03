import pytest

from src.schemas import Evidence
from src.verification import verify
from src.verification.facts import parse_fact

ENGLISH_SOURCE = "The operating margin increased to 18 percent in the second quarter."


def evidence(text, cid="current"):
    return Evidence(chunk_id=cid, document_id="report", document_version=1, text=text, raw_text=text,
                    content_type="paragraph", source_locator={"kind": "lines", "start": 1, "end": 1})


def rule(claim, source, nli=None):
    item = evidence(source)
    return verify(claim, [item.chunk_id], {item.chunk_id: item}, [item], nli=nli)


class OverconfidentNLI:
    def score(self, pairs):
        return [{"entailment": 0.999, "contradiction": 0.0005, "neutral": 0.0005} for _ in pairs]


@pytest.mark.parametrize("claim", [
    "Biên lợi nhuận hoạt động trong quý hai là 18 phần trăm.",
    "Operating margin quý hai là 18 phần trăm.",
])
def test_recorded_cross_language_failures(claim):
    result = rule(claim, ENGLISH_SOURCE)
    assert result["status"] == "SUPPORTED"
    assert result["method"] == "structured"
    assert result["evidence_ids"] == ["current"]
    trace = result["normalization"]
    assert trace["claim"]["original"] == claim
    assert trace["aligned_evidence"][0]["fact"]["original"] == ENGLISH_SOURCE
    assert trace["claim"]["period"] == ("quarter", 2, None)


@pytest.mark.parametrize("claim,source", [
    ("Mass was 2500 g on June 14, 2025.", "Khối lượng là 2,5 kg vào ngày 14/06/2025."),
    ("Doanh thu quý II năm 2024 là 3,5 triệu USD.", "Revenue is USD 3.5 million in Q2 2024."),
    ("Khoảng cách là 20 km.", "Distance is 20000 m."),
    ("Thời lượng là hai giờ.", "Duration is 120 minutes."),
    ("Voltage is 12.5 V.", "Điện áp là 12,5 V."),
    ("Chi phí là 3 triệu EUR.", "Cost is €3,000,000."),
    ("Chi phí tăng thêm 6 phần trăm.", "Cost increased by 6 percent."),
    ("Temperature in Q4 2025 was 31 °C.", "Nhiệt độ trong quý bốn năm 2025 giảm xuống 31 °C."),
    ("Northstar revenue is 3 million for members.", "Northstar revenue is 3 million for members."),
    ("Northstar revenue is 3 million for members.", "Northstar revenue for members is 3 million."),
    ("Mass was 2.5 kg.", "Khối lượng là 2.5 kg."),
])
def test_equivalent_quantities(claim, source):
    assert rule(claim, source)["status"] == "SUPPORTED"


@pytest.mark.parametrize("claim,source,expected", [
    ("Biên lợi nhuận hoạt động quý hai là 19 phần trăm.", ENGLISH_SOURCE, "CONTRADICTED"),
    ("Biên lợi nhuận hoạt động quý ba là 18 phần trăm.", ENGLISH_SOURCE, "INSUFFICIENT"),
    ("Biên lợi nhuận hoạt động quý hai năm 2024 là 18 phần trăm.", ENGLISH_SOURCE, "INSUFFICIENT"),
    ("Biên lợi nhuận ròng quý hai là 18 phần trăm.", ENGLISH_SOURCE, "INSUFFICIENT"),
    ("Lợi nhuận hoạt động quý hai là 18 phần trăm.", ENGLISH_SOURCE, "INSUFFICIENT"),
    ("Doanh thu quý hai là 18 phần trăm.", ENGLISH_SOURCE, "INSUFFICIENT"),
    ("Chi phí là 3 triệu EUR.", "Cost is USD 3 million.", "INSUFFICIENT"),
    ("Cost is USD 3 million.", "Cost is $3 million.", "INSUFFICIENT"),
    ("Mass is 3 kg.", "Mass is 3 g.", "CONTRADICTED"),
    ("Nhiệt độ là 20 °C.", "Temperature is 20 °F.", "INSUFFICIENT"),
    ("Cost increased by 6 percentage points.", "Chi phí tăng thêm 6 phần trăm.", "INSUFFICIENT"),
    ("Chi phí tăng thêm 6 phần trăm.", "Cost increased to 6 percent.", "INSUFFICIENT"),
    ("Chi phí giảm xuống 6 phần trăm.", "Cost increased to 6 percent.", "INSUFFICIENT"),
    ("Cost is 6 percent.", "Chi phí không phải là 6 phần trăm.", "CONTRADICTED"),
    ("Northstar revenue is 3 million.", "Southstar revenue is 3 million.", "INSUFFICIENT"),
    ("Northstar revenue is 3 million.", "Northstar revenue is 3 million for members.", "INSUFFICIENT"),
    ("Northstar revenue is 3 million for members.", "Northstar revenue is 3 million for all customers.", "INSUFFICIENT"),
    ("Mass was 2500 g on June 15, 2025.", "Khối lượng là 2,5 kg vào ngày 14/06/2025.", "INSUFFICIENT"),
    ("Mass was 2500 g as of June 14, 2025.", "Khối lượng là 2,5 kg vào ngày 14/06/2025.", "INSUFFICIENT"),
    ("Warehouse mass is 3 kg.", "Q2 Warehouse mass is 3 kg.", "INSUFFICIENT"),
    ("Cost is 6 percent because of higher wages.", "Cost is 6 percent.", "INSUFFICIENT"),
    ("Cost is at least 6 percent.", "Cost is 5 percent.", "INSUFFICIENT"),
    ("Mass is 1000 g.", "Mass is 1,000 g.", "INSUFFICIENT"),
    ("Mass is 3 kg.", "Mass is 3 kg. This applies only to premium orders.", "INSUFFICIENT"),
    ("It takes two days to deliver a parcel from Da Nang to Hue.",
     "Bưu kiện gửi từ Đà Nẵng đến Huế được giao trong vòng hai ngày.", "INSUFFICIENT"),
])
def test_hard_negatives_reject_even_with_overconfident_nli(claim, source, expected):
    assert rule(claim, source, nli=OverconfidentNLI())["status"] == expected


def test_mismatched_citation_cannot_use_collection_level_support():
    good = evidence(ENGLISH_SOURCE, "gold")
    wrong = evidence("Net profit margin rose to 18 percent in the second quarter.", "wrong")
    registry = {row.chunk_id: row for row in (good, wrong)}
    claim = "Biên lợi nhuận hoạt động trong quý hai là 18 phần trăm."
    assert verify(claim, ["wrong"], registry, (good, wrong), nli=OverconfidentNLI())["status"] == "INSUFFICIENT"
    for stale in ("unknown", "report:v0:p1"):
        assert verify(claim, [stale], registry, (good, wrong))["method"] == "integrity"


def test_scoped_cross_language_conflict_preserves_both_citations():
    good = evidence("Cost is USD 3 million in Q2 2024.", "a")
    conflict = evidence("Chi phí quý hai năm 2024 là 4 triệu USD.", "b")
    other_quarter = evidence("Cost is USD 7 million in Q3 2024.", "c")
    registry = {row.chunk_id: row for row in (good, conflict, other_quarter)}
    result = verify("Chi phí quý II năm 2024 là 3 triệu USD.", ["a"], registry, registry.values())
    assert result["status"] == "CONFLICTING"
    assert result["evidence_ids"] == ["a"]
    assert result["conflict_ids"] == ["b"]


def test_narrative_without_a_parsed_measurement_uses_existing_nli():
    result = rule("The warehouse opens at noon.", "Kho hàng mở cửa vào buổi trưa.", nli=OverconfidentNLI())
    assert result["method"] == "nli"


def test_ambiguous_currency_and_scope_are_not_inferred():
    assert parse_fact("Mass is 1.000 kg.") is None
    assert parse_fact("Mass is 1 kg in Q2 and Q3.") is None
    assert parse_fact("Cost is $3 million.").unit != parse_fact("Cost is USD 3 million.").unit
