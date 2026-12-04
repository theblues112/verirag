import pytest

from src.schemas import Evidence
from src.verification import verify
from src.verification.facts import parse_fact

SOURCE = "Bưu kiện gửi từ Đà Nẵng đến Huế được giao trong vòng hai ngày."
BOUNDED = "A parcel sent from Da Nang to Hue is delivered within two days."


def item(text, cid="citation"):
    return Evidence(chunk_id=cid, document_id=cid, document_version=1, text=text, raw_text=text,
                    content_type="paragraph", source_locator={"kind": "lines", "start": 1, "end": 1})


class Overconfident:
    def score(self, pairs):
        return [{"entailment": .999, "contradiction": 0, "neutral": .001} for _ in pairs]


def check(claim, source):
    row = item(source)
    return verify(claim, [row.chunk_id], {row.chunk_id: row}, [row], nli=Overconfident())


@pytest.mark.parametrize(("claim", "source"), [
    (BOUNDED, SOURCE),
    ("Bưu kiện gửi từ Da Nang đến Hue được giao within 3 ngày.", SOURCE),
    ("Mass is at most 5 kg.", "Khối lượng là dưới 5 kg."),
    ("Mass is under 6 kg.", "Mass is at most 5 kg."),
    ("Mass is at least 3 kg.", "Khối lượng là hơn 3000 g."),
    ("Mass is over 3 kg.", "Mass is 4 kg."),
    ("Mass is ≤5 kg.", "Mass is from 3 to 5 kg."),
    ("Khối lượng là từ 3 đến 5 kg.", "Mass is from 3.5 to 4.5 kg."),
    ("Mass is between 3 and 5 kg.", "Mass is exactly 4 kg."),
    ("Mass is at least 3 kg.", "Mass is 3–5 kg."),
    ("Chi phí là khoảng 3 triệu USD.", "Cost is about USD 3 million."),
    ("Cost is about 3 million EUR.", "Chi phí là 3 triệu EUR."),
    ("Task is completed within 60 minutes.", "Nhiệm vụ được hoàn thành trong vòng một giờ."),
    ("Điện áp quý hai năm 2025 là tối đa 12 V.", "Voltage in Q2 2025 was under 12 V."),
    ("Application is processed within three days for premium accounts.",
     "Application is processed within two days for premium accounts."),
])
def test_evidence_entails_constraint(claim, source):
    result = check(claim, source)
    assert result["status"] == "SUPPORTED"
    assert result["method"] == "structured"
    assert result["normalization"]["claim"]["original"] == claim


@pytest.mark.parametrize(("claim", "source"), [
    ("It takes two days to deliver a parcel from Da Nang to Hue.", SOURCE),
    ("A parcel sent from Da Nang to Hue is delivered in two days.", SOURCE),
    ("A parcel sent from Da Nang to Hue is delivered within one day.", SOURCE),
    ("A parcel sent from Da Nang to Vinh is delivered within two days.", SOURCE),
    ("A parcel sent from Hue to Da Nang is delivered within two days.", SOURCE),
    ("Bưu kiện gửi từ Đà Nẵng đến Huê được giao trong vòng hai ngày.", SOURCE),
    ("A parcel sent from Da Nang to Hue is delivered within 24 hours.", SOURCE),
    (BOUNDED, SOURCE.replace("hai ngày.", "hai ngày for premium accounts.")),
    ("Task is processed within three days.", "Task is completed within two days."),
    ("Task is completed within three days.", "Task is completed within two days for premium accounts."),
    ("Task is completed within two days.", "Nhiệm vụ được hoàn thành sau hai ngày."),
    ("Mass is less than 5 kg.", "Mass is at most 5 kg."),
    ("Mass is more than 5 kg.", "Mass is at least 5 kg."),
    ("Mass is at most 5 kg.", "Mass is from 3 to 7 kg."),
    ("Mass is from 3 to 5 kg.", "Mass is from 4 to 6 kg."),
    ("Mass is between 3 and 5 kg.", "Mass is exactly 5 kg."),
    ("Mass is less than 5 kg.", "Mass is between 3 and 5 kg."),
    ("Mass is exactly 5 kg.", "Mass is approximately 5 kg."),
    ("Mass is less than 6 kg.", "Mass is approximately 5 kg."),
    ("Mass is about 5 kg.", "Mass is about 6 kg."),
    ("Mass is at least 5 kg.", "Mass is at most 5 kg."),
    ("Mass is at most 5 kg.", "Mass is at most 5 km."),
    ("Mass is at most 5 kg.", "Mass is from 3 kg to 5000 km."),
    ("Mass is at most 5 kg.", "Mass is from 5 to 3 kg."),
    ("Mass is at most 5 kg.", "Mass is not more than 5 km."),
    ("Mass is at most 5 kg.", "Mass is not less than 5 kg."),
    ("Revenue in Q2 2024 was under USD 5 million.", "Revenue in Q2 2025 was under USD 5 million."),
    ("Cost rose by at most 5 percent.", "Cost rose to 4 percent."),
    ("Cost is at most 5 percent.", "Cost is not at most 5 percent."),
])
def test_compatible_or_mismatched_is_not_support(claim, source):
    assert check(claim, source)["status"] != "SUPPORTED"


def test_citation_gate_and_collision():
    correct = item(SOURCE, "correct")
    ambiguous = item("Bưu kiện gửi từ Đà Nẵng đến Huê được giao trong vòng hai ngày.", "other")
    registry = {row.chunk_id: row for row in (correct, ambiguous)}
    assert verify(BOUNDED, ["stale"], registry, list(registry.values()))["method"] == "integrity"
    assert verify(BOUNDED, ["correct"], registry, list(registry.values()))["status"] == "INSUFFICIENT"
    exact = "Bưu kiện gửi từ Đà Nẵng đến Huế được giao trong vòng ba ngày."
    assert verify(exact, ["correct"], registry, list(registry.values()))["status"] == "SUPPORTED"


def test_unrecognized_constraint_without_units_cannot_borrow_nli_support():
    claim = "Count is at most 1,000."
    assert parse_fact(claim) is None
    assert check(claim, "Count is at most 2,000.")["status"] == "INSUFFICIENT"
    assert check(claim, claim)["status"] == "INSUFFICIENT"
    assert check("Mass is 7–3 kg.", "Mass is 7–3 kg.")["status"] == "INSUFFICIENT"
