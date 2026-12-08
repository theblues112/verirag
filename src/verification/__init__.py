import re
from dataclasses import asdict

from src.query import normalize
from src.retrieval.ranking import Unavailable

from src.verification.facts import POTENTIAL_CONSTRAINT, POTENTIAL_MEASUREMENT, compare, parse_fact, romanized
from src.verification.alignment import alignment_issue
from src.verification.recovery import EXPLICIT_TIME, canonical, recovered_fact

LIMITING_CONTEXT = re.compile(r"^(?:this (?:only )?applies|only (?:if|for|when)|except|"
                              r"chỉ áp dụng|ngoại trừ|trừ khi)", re.I)
CAUSAL = re.compile(r"\b(?:because|due to|caused by|caused|result(?:ed|s) in|vì|do đó|dẫn đến)\b", re.I)
SENSITIVE_SCOPE = re.compile(r"\d|\b(?:not|no|never|only|if|unless|except|under|when|"
                             r"không|chỉ|nếu|trừ|khi|ngoại trừ)\b", re.I)
INSTRUCTION = re.compile(r"\b(ignore|disregard|override)\b.{0,70}\b(instructions?|prompt|system)\b|bỏ qua.{0,40}hướng dẫn", re.I)
YEARS = re.compile(r"\b(?:19|20)\d{2}\b")
PREDICATE = re.compile(r"(.{1,100}?)\s+(is|are|was|were|là)\s+(?:(not|không)\s+)?(.{1,180})")


def sentences(text):
    return [item.strip() for item in re.split(r"(?<=[.!?])\s+|\n+", text) if item.strip()]


def predicate(text):
    match = PREDICATE.fullmatch(normalize(text).casefold().rstrip("."))
    if match:
        subject, verb, negative, rest = match.groups()
        parts = re.split(r"\s+(?=in\s|on\s|for\s|during\s|if\s|unless\s|tại\s|trong\s|khi\s)", rest, maxsplit=1)
        return (subject, verb, parts[1] if len(parts) == 2 else ""), parts[0], bool(negative)
    return None


def verify(claim, ids, authorized, candidates, nli=None, threshold=0.90, model_required=False, strategy="combined",
           *, question=""):
    ids, candidates = list(dict.fromkeys(ids)), tuple(candidates)

    def evaluate(text, citations):
        return verify_v25(text, citations, authorized, candidates, nli, threshold, model_required, strategy)

    result = evaluate(claim, ids)
    if strategy != "combined" or not ids or any(cid not in authorized for cid in ids):
        return result
    if result["status"] in {"SUPPORTED", "INSUFFICIENT"} and result["method"] != "atomicity" and len(ids) > 1:
        clauses = re.split(r",?\s+(?:and|và)\s+", claim)
        if (len(clauses) == 2 and all(predicate(piece) or parse_fact(piece) for piece in clauses)
                and not YEARS.search(claim)
                and not re.search(r"\b(?:if|unless|except|only|than|because|when|under|provided|"
                                  r"nếu|trừ|chỉ|vì|khi|đối với|trong trường hợp)\b", claim, re.I)):
            proofs = [verify(piece, ids, authorized, candidates, nli, threshold, model_required, question=question)
                      for piece in clauses]
            if all(proof["status"] == "SUPPORTED" for proof in proofs):
                retained = {cid for proof in proofs for cid in proof["evidence_ids"]}
                return decision("SUPPORTED", "joint_clauses", "Retained citations support each independent conjunct",
                                [cid for cid in ids if cid in retained])
            for status in ("CONFLICTING", "CONTRADICTED"):
                if contrary := next((proof for proof in proofs if proof["status"] == status), None):
                    return contrary | {"method": "joint_clauses"}
            return decision("INSUFFICIENT", "joint_clauses", "At least one independent conjunct lacks support")
    if result["status"] == "SUPPORTED":
        kept = result["evidence_ids"]
        if kept != ids:
            checked = evaluate(claim, kept)
            if checked["status"] == "SUPPORTED" and checked["evidence_ids"] != kept:
                return decision("INSUFFICIENT", "citation_consistency", "Citation support changed during final verification")
            result = checked if checked["status"] != "INSUFFICIENT" else decision(
                "INSUFFICIENT", "citation_consistency", "Retained citations do not independently support the original claim")
        if result["status"] == "SUPPORTED":
            issue = alignment_issue(claim, [authorized[cid].raw_text for cid in kept], question,
                                    require_anchors=result["method"] in {"nli", "sentence_nli"})
            if issue:
                return decision("INSUFFICIENT", "entity_scope", issue)
        return result
    return result


def verify_v25(claim, ids, authorized, candidates, nli=None, threshold=0.90, model_required=False, strategy="combined"):
    candidates = tuple(candidates)
    base = baseline_verify(claim, ids, authorized, candidates, nli, threshold, model_required, strategy)
    if strategy != "combined" or base["status"] == "CONFLICTING" or base["method"] not in {
        "structured", "nli", "no_match"
    }:
        return base
    if base["status"] != "INSUFFICIENT" and base["method"] != "nli":
        return base
    if CAUSAL.search(claim):
        return base
    if assertion := recovered_fact(claim):
        result = verify_quantity(assertion, ids, authorized, candidates, parser=recovered_fact)
        # A sentence that becomes quantitative after normalization needs
        # grounded scope checks even if the original NLI score was decisive.
        if base["method"] == "nli" and base["status"] != "INSUFFICIENT":
            if base["status"] == "CONTRADICTED" and result["status"] == "SUPPORTED":
                return decision("INSUFFICIENT", "recovered_quantity",
                                "Semantic and scoped factual comparison disagree")
            return result | {"method": "recovered_quantity"}
        if result["status"] != "INSUFFICIENT":
            return result | {"method": "recovered_quantity"}
        return base
    if base["status"] != "INSUFFICIENT":
        return base
    normalized = canonical(claim)
    if not EXPLICIT_TIME.search(normalized):
        return recover_sentence(claim, ids, authorized, nli, threshold, base)
    if SENSITIVE_SCOPE.search(EXPLICIT_TIME.sub("", normalized)):
        return base
    matches = [cid for cid in ids if
               any(canonical(line) == normalized for line in sentences(authorized[cid].raw_text)) and
               not any(LIMITING_CONTEXT.search(line) for line in sentences(authorized[cid].raw_text))]
    if matches:
        # Clock or date equality establishes the full statement only when
        # there are no explicit competing times in the same frame.
        frame = EXPLICIT_TIME.sub("", normalized)
        alternatives = []
        for item in candidates:
            lines = sentences(item.raw_text)
            if any(LIMITING_CONTEXT.search(line) for line in lines):
                continue
            for line in lines:
                current = canonical(line)
                if current != normalized and EXPLICIT_TIME.search(current) and EXPLICIT_TIME.sub("", current) == frame:
                    alternatives.append(item.chunk_id)
        if alternatives:
            return decision("CONFLICTING", "recovered_time", "Sources give different times for the same statement",
                            matches, alternatives)
        return decision("SUPPORTED", "recovered_time", "Original source and claim state the same normalized time",
                        matches) | {"normalization": {"claim": claim, "canonical": normalized,
                                                     "sources": [authorized[cid].raw_text for cid in matches]}}
    return base


def recover_sentence(claim, ids, authorized, nli, threshold, base):
    # A long passage can dilute a faithful individual sentence. Use its raw
    # text in both directions to guard against losing scope during isolation.
    if nli is None or base["method"] != "nli" or SENSITIVE_SCOPE.search(claim):
        return base
    samples = []
    for cid in ids:
        passage = authorized[cid].raw_text
        lines = sentences(passage)
        if len(lines) > 1 and not (SENSITIVE_SCOPE.search(passage) or CAUSAL.search(passage)
                                   or POTENTIAL_MEASUREMENT.search(passage.casefold())
                                   or POTENTIAL_CONSTRAINT.search(passage.casefold())):
            samples.extend((cid, line) for line in lines)
    if not samples or len(samples) > 12:
        return base
    pairs = [(premise, hypothesis) for _, line in samples
             for premise, hypothesis in ((line, claim), (claim, line))]
    scores = nli.score(pairs)
    recovered, opposed = [], []
    for (cid, _), forward, reverse in zip(samples, scores[::2], scores[1::2]):
        if forward["contradiction"] >= threshold:
            opposed.append(cid)
        elif min(forward["entailment"], reverse["entailment"]) >= threshold:
            recovered.append(cid)
    if recovered and not opposed:
        return decision("SUPPORTED", "sentence_nli", "Original source sentence and claim mutually entail", recovered)
    return base


def baseline_verify(claim, ids, authorized, candidates, nli=None, threshold=0.90, model_required=False,
                    strategy="combined"):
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
    parsed = parse_fact(claim) if strategy != "nli" else None
    if parsed:
        return verify_quantity(parsed, ids, authorized, candidates)
    if strategy != "nli" and POTENTIAL_CONSTRAINT.search(claim.casefold()):
        return decision("INSUFFICIENT", "structured", "The numerical constraint could not be aligned safely")
    if strategy != "nli" and (POTENTIAL_MEASUREMENT.search(claim.casefold()) or CAUSAL.search(claim)):
        exact = [cid for cid in ids if any(normalize(line).casefold().rstrip(".") ==
                 normalize(claim).casefold().rstrip(".") for line in sentences(authorized[cid].raw_text))
                 and not any(LIMITING_CONTEXT.search(line) for line in sentences(authorized[cid].raw_text))]
        if exact:
            return decision("SUPPORTED", "verbatim", "Claim matches an explicit source statement", exact)
        return decision("INSUFFICIENT", "structured",
                        "The asserted relation or quantitative scope could not be aligned safely")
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
                    not figures or figures <= set(re.findall(r"\d+(?:[.,]\d+)?", authorized[cid].text))):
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


def verify_quantity(assertion, ids, authorized, candidates, parser=parse_fact):
    def observations(item):
        lines = sentences(item.raw_text)
        constrained = any(LIMITING_CONTEXT.search(line) for line in lines)
        return [fact for line in lines if (fact := parser(line)) and (not constrained or fact.condition)]

    if assertion.route:
        candidates = list(candidates)
        observed = {item.chunk_id: observations(item) for item in candidates}
        observed.update({cid: observations(authorized[cid]) for cid in ids if cid not in observed})
        names = {}
        for item in [assertion, *(fact for facts in observed.values() for fact in facts)]:
            for name in item.route or ():
                if not name.isascii():
                    names.setdefault(romanized(name), set()).add(name)
        ambiguous = {name for name, spellings in names.items() if len(spellings) > 1}
    else:
        observed, ambiguous = {}, set()

    def matches(items):
        return [(item.chunk_id, fact, relation) for item in items
                for fact in (observed[item.chunk_id] if item.chunk_id in observed else observations(item))
                if (relation := compare(assertion, fact, ambiguous))]

    def serialize(fact):
        result = asdict(fact)
        for edge in ("lower", "upper"):
            value = result["constraint"][edge]
            result["constraint"][edge] = str(value) if value is not None else None
        if fact.constraint.kind == "exact":
            result["value"] = result["constraint"]["lower"]
        return result

    aligned = matches(authorized[cid] for cid in ids)
    support = [cid for cid, _, relation in aligned if relation == "support"]
    oppose = [cid for cid, _, relation in aligned if relation == "oppose"]
    if support:
        opposed_elsewhere = [row for row in matches(item for item in candidates if item.chunk_id not in ids)
                             if row[2] == "oppose"]
        oppose.extend(cid for cid, _, _ in opposed_elsewhere)
        aligned.extend(opposed_elsewhere)
        verdict = decision("CONFLICTING" if oppose else "SUPPORTED", "structured",
                           "Compared the normalized metric, quantity, scope and relation", support, oppose)
    elif oppose:
        verdict = decision("CONTRADICTED", "structured",
                           "Cited evidence gives an incompatible scoped measurement", oppose)
    else:
        verdict = decision("INSUFFICIENT", "structured",
                           "Cited evidence does not establish the same scoped measurement")
    return verdict | {"normalization": {"claim": serialize(assertion),
                                        "aligned_evidence": [{"evidence_id": cid, "fact": serialize(fact), "relation": relation}
                                                             for cid, fact, relation in aligned]}}


def decision(status, method, reason, evidence=(), conflicts=()):
    return {"status": status, "method": method, "reason": reason, "evidence_ids": list(dict.fromkeys(evidence)),
            "conflict_ids": list(dict.fromkeys(conflicts)),
            "cited_passage_support": status in {"SUPPORTED", "CONFLICTING"},
            "corpus_conflict": status == "CONFLICTING"}
