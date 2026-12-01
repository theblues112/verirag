import re
import unicodedata
from collections import defaultdict

from src.query import CODE
from src.schemas import Fact, Verification

ENTITY = r"(?:[A-Z]{3,4}\d{4}[A-Z]?|(?:Main|Pathway) Track Year \d (?:Fall|Spring|Summer)|VinCore|Graduation|Data Analytics|Artificial Intelligence|Software Construction|OASIS)"
CREDIT = re.compile(
    rf"(?P<entity>{ENTITY})(?:\s*:\s*|\s+(?:has|requires|có|cần|is|is worth)\s+)"
    r"(?P<value>\d+(?:\.\d+)?)\s*(?P<part>total|theory|practice)?\s*"
    r"(?P<unit>credits?|tín chỉ|hours?|hrs?|giờ)(?:\s+in total)?[.!]?", re.I
)
IDENTITY = re.compile(
    r"(HASS10[12]0|Software Construction|OASIS)\s+"
    r"(?:is|là|has code|có mã)\s+(?:unambiguously\s+)?"
    r"([\w/ -]+?)[.!]?", re.I
)
COHORT = re.compile(r"(?:cohort|khóa)\s*(20\d{2})\s*[-–—/]\s*(20\d{2})", re.I)
ACADEMIC_YEAR = re.compile(r"(?:academic year|AY|năm học)\s*(20\d{2})\s*[-–—/]\s*(20\d{2})", re.I)


def scope_supported(text):
    return all(year == ("2024", "2028") for year in COHORT.findall(text)) and all(
        year == ("2024", "2025") for year in ACADEMIC_YEAR.findall(text))


def normalize(value):
    return " ".join(unicodedata.normalize("NFC", str(value)).casefold().split())


def key(fact):
    return normalize(fact.entity), fact.attribute


def signature(fact):
    value = normalize(fact.value) if isinstance(fact.value, str) else fact.value
    return value, fact.unit


def conflicts(observations):
    groups = defaultdict(list)
    for observation in observations:
        scope = observation.scope
        scope_key = scope.cohort, scope.ay, scope.track, tuple(sorted(scope.conditions))
        groups[(*key(observation), scope_key)].append(observation)
    return [group for group in groups.values() if len({signature(item) for item in group}) > 1]


def conflict_index(observations):
    return [{"entity": group[0].entity, "attribute": group[0].attribute,
             "scope": group[0].scope.model_dump(),
             "observations": [item.model_dump() for item in group]} for group in conflicts(observations)]


def parse_claim(text):
    text = unicodedata.normalize("NFC", " ".join(text.split()))
    match = CREDIT.fullmatch(text)
    if match:
        fields = match.groupdict()
        unit = "hours" if normalize(fields["unit"]) in {"hours", "hour", "hrs", "hr", "giờ"} else "credits"
        attribute = f"{normalize(fields['part'] or 'total')}_credits" if unit == "credits" else "required_hours"
        value = float(fields["value"]) if "." in fields["value"] else int(fields["value"])
        return Fact(entity=fields["entity"], attribute=attribute, value=value, unit=unit)
    match = IDENTITY.fullmatch(text)
    if match:
        entity, value = match.groups()
        attribute = "course_name" if entity.upper().startswith("HASS") else "course_code"
        if attribute == "course_code" and not re.fullmatch(r"[A-Z]{3,4}\d{4}[A-Z]?(?:/[A-Z])?", value, re.I):
            return None
        return Fact(entity=entity, attribute=attribute, value=value)
    return None


class Verifier:
    def __init__(self, chunks, observations, nli=None, threshold=0.8):
        self.chunks = chunks
        self.observations = observations
        self.nli = nli
        self.threshold = threshold
        self.groups = defaultdict(list)
        for observation in observations:
            self.groups[key(observation)].append(observation)
        names = defaultdict(set)
        for chunk in chunks.values():
            if chunk.type in {"course_table_row", "course_description"} and len(chunk.entities) == 2:
                code, name = chunk.entities
                if CODE.fullmatch(code):
                    names[normalize(name)].add(code.upper())
        self.aliases = sorted(((name, next(iter(codes))) for name, codes in names.items()
                               if len(codes) == 1 and not re.fullmatch(ENTITY, name, re.I)),
                              key=lambda item: (-len(item[0]), item[0]))

    def parse(self, claim):
        parsed = parse_claim(claim)
        if parsed is not None:
            return parsed
        text = " ".join(claim.split())
        lower = normalize(text)
        for name, code in self.aliases:
            if lower.startswith(name + " ") or lower.startswith(name + ":"):
                return parse_claim(code + text[len(name):])
        return None

    def verify(self, claim, evidence_ids, allowed_ids=None, strategy="combined"):
        ids = list(dict.fromkeys(evidence_ids))
        invalid = not ids or any(cid not in self.chunks or
                                 (allowed_ids is not None and cid not in allowed_ids) for cid in ids)
        if strategy == "none":
            return Verification(status="SUPPORTED", method="none", reason="Verification disabled")
        if invalid:
            return Verification(status="INSUFFICIENT", method="integrity",
                                reason="Missing evidence or citation outside supplied context")
        evidence = [self.chunks[cid] for cid in ids]
        if any(chunk.document_id != "bscs_2024_v1" or not chunk.source_refs or
               any(not 1 <= ref.page <= 37 or ref.page == 11 or not
                   chunk.page_start <= ref.page <= chunk.page_end for ref in chunk.source_refs)
               for chunk in evidence):
            return Verification(status="INSUFFICIENT", method="integrity", reason="Invalid document or source page")
        if not scope_supported(claim):
            return Verification(status="INSUFFICIENT", method="integrity",
                                reason="The cited curriculum does not cover the stated cohort or academic year")
        if strategy == "integrity":
            return Verification(status="SUPPORTED", method="integrity", reason="Citation identifiers are valid",
                                evidence_ids=ids)

        parsed = self.parse(claim)
        if parsed and strategy != "nli":
            applicable = self.groups.get(key(parsed), [])
            unqualified = [observation for observation in applicable if not observation.scope.conditions]
            cited = [observation for observation in unqualified if observation.evidence_id in ids]
            disagreement = conflicts(unqualified)
            if cited and disagreement:
                conflict_ids = list(dict.fromkeys(item.evidence_id for group in disagreement for item in group))
                return Verification(status="CONFLICTING", method="structured_fact",
                                    reason="Applicable source records disagree. Check with VinUniversity for clarification.",
                                    evidence_ids=[item.evidence_id for item in cited], conflict_ids=conflict_ids)
            if cited:
                matches = [item.evidence_id for item in cited if signature(item) == signature(parsed)]
                if matches:
                    return Verification(status="SUPPORTED", method="structured_fact",
                                        reason="Cited observation matches the entity, attribute, value and unit",
                                        evidence_ids=matches)
                if parsed.attribute != "course_name":
                    return Verification(status="CONTRADICTED", method="structured_fact",
                                        reason="Cited observation gives a different value or unit",
                                        evidence_ids=[item.evidence_id for item in cited])
            if parsed.attribute == "total_credits":
                hours = self.groups.get((normalize(parsed.entity), "required_hours"), [])
                cited_hours = [item.evidence_id for item in hours if item.evidence_id in ids and
                               item.value == parsed.value and self.chunks[item.evidence_id].type == "course_table_row"]
                if cited_hours:
                    return Verification(status="CONTRADICTED", method="structured_fact",
                                        reason="The cited table reports this quantity in hours",
                                        evidence_ids=cited_hours)
            if unqualified and not cited:
                return Verification(status="INSUFFICIENT", method="structured_fact",
                                    reason="No cited observation establishes this attribute for the specified entity")

        if self.nli is not None and strategy != "rules":
            mentioned = {code.upper() for code in CODE.findall(claim)}
            if mentioned:
                evidence = [chunk for chunk in evidence if mentioned <=
                            {code.upper() for code in CODE.findall(chunk.text)}]
                ids = [chunk.chunk_id for chunk in evidence]
            if not evidence:
                return Verification(status="INSUFFICIENT", method="integrity",
                                    reason="No cited passage identifies the course codes stated in the claim")
            pairs = [(chunk.text, claim) for chunk in evidence]
            labels = self.nli.score(pairs)
            entailment = [cid for cid, scores in zip(ids, labels) if scores["entailment"] >= self.threshold]
            contradiction = [cid for cid, scores in zip(ids, labels) if scores["contradiction"] >= self.threshold]
            if entailment and contradiction:
                return Verification(status="CONFLICTING", method="nli",
                                    reason="Cited passages give opposing signals. Check with VinUniversity for clarification.",
                                    evidence_ids=entailment, conflict_ids=contradiction)
            if entailment or contradiction:
                return Verification(status="SUPPORTED" if entailment else "CONTRADICTED", method="nli",
                                    reason="A cited passage crosses the configured multilingual NLI threshold",
                                    evidence_ids=entailment or contradiction)
        return Verification(status="INSUFFICIENT", method="no_match",
                            reason="The cited passages do not establish the complete claim")


class MultilingualNLI:
    def __init__(self, model_id, revision=None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision).eval()
        mapping = self.model.config.id2label
        self.labels = {str(label).lower(): int(index) for index, label in mapping.items()}
        if not {"entailment", "contradiction", "neutral"} <= self.labels.keys():
            raise ValueError("The NLI model must expose entailment, contradiction and neutral labels")
        self.revision = getattr(self.model.config, "_commit_hash", None) or revision

    def score(self, pairs):
        import torch

        premises, claims = zip(*pairs)
        inputs = self.tokenizer(list(premises), list(claims), return_tensors="pt",
                                padding=True, truncation="only_first", max_length=512)
        with torch.inference_mode():
            probabilities = self.model(**inputs).logits.softmax(dim=-1).tolist()
        return [{label: row[index] for label, index in self.labels.items()} for row in probabilities]
