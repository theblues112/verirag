"""Interval containment for explicitly stated numerical constraints."""
from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class Constraint:
    kind: str
    lower: Decimal | None
    upper: Decimal | None
    lower_inclusive: bool = False
    upper_inclusive: bool = False

    def entails(self, claim):
        if claim.kind == "approximate":
            return self.kind in {"exact", "approximate"} and self.lower == claim.lower
        if self.kind == "approximate":
            return False
        # "Between" and dash ranges leave endpoint inclusion unspecified.
        # Use the outer envelope for a premise and the strict interior for a claim.
        claim_left = claim.lower_inclusive and claim.kind != "range_unspecified"
        claim_right = claim.upper_inclusive and claim.kind != "range_unspecified"
        return (
            contains_edge(self.lower, self.lower_inclusive, claim.lower, claim_left)
            and contains_edge(
                self.upper.copy_negate() if self.upper is not None else None, self.upper_inclusive,
                claim.upper.copy_negate() if claim.upper is not None else None, claim_right,
            )
        )


def contains_edge(evidence, evidence_inclusive, claim, claim_inclusive):
    if claim is None:
        return True
    if evidence is None:
        return False
    return evidence > claim or (evidence == claim and (claim_inclusive or not evidence_inclusive))
