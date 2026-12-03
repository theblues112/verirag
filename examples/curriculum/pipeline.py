import os
import re
from collections import defaultdict
from time import perf_counter

from examples.curriculum.generation import PROMPT_VERSION, MockProvider, OpenAIProvider
from examples.curriculum.query import analyze
from examples.curriculum.retrieval import Retriever, Unavailable, elapsed
from examples.curriculum.storage import INDEXES, PROCESSED, load_corpus
from examples.curriculum.verification import MultilingualNLI, Verifier, conflicts, scope_supported

NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
POLICY_CONTEXT = (
    (("national defense education", "vcor1030", "international students", "hass1010", "hass1020"),
     ("p010_clause_5",)),
    (("working with others", "engl1030", "engl1011"), ("p010_clause_2", "p010_clause_3")),
    (("creative arts", "arts1010", "musi1010"), ("p010_clause_2", "p010_clause_4")),
    (("single major", "free electives", "graduation"), ("p006_total", "p004_clause_6", "p004_clause_7")),
)
LIMITS = {
    "en": {"partial": "The available evidence does not support a complete answer.",
           "abstained": "The curriculum evidence is insufficient for an answer.",
           "conflicting": "Applicable sources disagree. Contact VinUniversity for clarification."},
    "vi": {"partial": "Bằng chứng hiện có chưa đủ để trả lời đầy đủ.",
           "abstained": "Tài liệu chương trình chưa cung cấp đủ bằng chứng để trả lời.",
           "conflicting": "Các nguồn áp dụng có thông tin mâu thuẫn. Vui lòng liên hệ VinUniversity để được làm rõ."},
}


class Pipeline:
    def __init__(self, processed=PROCESSED, indexes=INDEXES, load_models=True, variant="structured"):
        chunks, self.observations, self.manifest = load_corpus(processed, variant)
        self.retriever = Retriever(chunks, self.manifest, indexes / variant, load_models, variant)
        self.chunks = self.retriever.chunks
        self.related = defaultdict(list)
        self.conflicts = defaultdict(list)
        self.conflict_groups = conflicts(self.observations)
        for observation in self.observations:
            self.related[observation.evidence_id].append(observation.entity)
        for group in self.conflict_groups:
            for item in group:
                self.conflicts[item.evidence_id].extend(ob.evidence_id for ob in group)
        self.nli_model = os.getenv("VERIRAG_NLI_MODEL", NLI_MODEL)
        self.nli_threshold = float(os.getenv("VERIRAG_NLI_THRESHOLD", "0.80"))
        if not 0.5 < self.nli_threshold <= 1:
            raise ValueError("VERIRAG_NLI_THRESHOLD must be above 0.5 and at most 1")
        self.nli_error = None
        nli = None
        if load_models:
            try:
                nli = MultilingualNLI(self.nli_model, os.getenv("VERIRAG_NLI_REVISION"))
            except Exception as error:
                self.nli_error = type(error).__name__ + ": " + str(error)
        self.verifier = Verifier(self.chunks, self.observations, nli, self.nli_threshold)
        self.provider = None
        provider = os.getenv("VERIRAG_PROVIDER", "mock")
        if provider == "openai" and os.getenv("OPENAI_API_KEY"):
            self.provider = OpenAIProvider(os.getenv("VERIRAG_LLM_MODEL", "gpt-4.1-mini"),
                                           float(os.getenv("VERIRAG_TIMEOUT", "45")))
        elif provider == "mock":
            self.provider = MockProvider(self.observations)

    def context(self, ranked, budget=3000):
        ids = list(dict.fromkeys(cid for hit in ranked for cid in
                                [hit["chunk_id"], *self.conflicts.get(hit["chunk_id"], [])]))
        entities = {entity for cid in ids for entity in self.related.get(cid, [])}
        text = " ".join(self.chunks[cid].text.casefold() for cid in ids)
        policy = [cid for terms, related_ids in POLICY_CONTEXT if any(term in text for term in terms)
                  for cid in related_ids]
        ids = [*ids[:2], *policy, *ids[2:]]
        ids.extend(ob.evidence_id for ob in self.observations if ob.entity in entities and
                   (ob.scope.conditions or ob.attribute == "prerequisites"))
        return self.pack_context(ids, budget)

    def pack_context(self, ids, budget):
        context, seen = [], set()
        encoder = self.retriever.encoder
        tokenizer = encoder.tokenizer if encoder is not None else None
        for cid in dict.fromkeys(ids):
            if cid not in self.chunks:
                continue
            chunk = self.chunks[cid]
            normalized = " ".join(chunk.text.casefold().split())
            if normalized in seen:
                continue
            cost = (len(tokenizer(chunk.text, add_special_tokens=False)["input_ids"])
                    if tokenizer is not None else len(re.findall(r"\w+|[^\w\s]", chunk.text))) + 40
            if cost > budget:
                continue
            budget -= cost
            seen.add(normalized)
            scopes = [item.scope.model_dump() for item in self.observations if item.evidence_id == cid]
            context.append({"chunk_id": cid, "text": chunk.text, "section": chunk.section,
                            "pages": [chunk.page_start, chunk.page_end],
                            "cohort": self.manifest["cohort"], "ay": self.manifest["ay"],
                            "applicability": list({str(scope): scope for scope in scopes}.values())})
        return context

    def citations(self, ids, structured=False):
        return [{"chunk_id": cid, "document_id": self.chunks[cid].document_id,
                 "page": page, "source_refs": [ref.model_dump() for ref in self.chunks[cid].source_refs if ref.page == page]}
                for cid in dict.fromkeys(ids) for page in
                dict.fromkeys(ref.page for ref in self.chunks[cid].source_refs)
                if not structured or page == self.chunks[cid].page_start]

    def conflict_details(self, ids):
        matched = set(ids)
        return [item.model_dump() for group in self.conflict_groups
                if {item.evidence_id for item in group} <= matched for item in group]

    def verify_claim(self, claim, ids, allowed=None):
        verdict = self.verifier.verify(claim, ids, allowed)
        if self.nli_error is not None and verdict.method == "no_match":
            raise Unavailable("Multilingual verification model unavailable")
        return verdict

    def independent_verify(self, claim, ids):
        if ids is None:
            parsed = self.verifier.parse(claim)
            ranked = self.retriever.search(claim, "sparse")["results"]
            ids = [hit["chunk_id"] for hit in ranked]
            if parsed:
                same_entity = [item.evidence_id for item in self.observations if
                               item.entity.casefold() == parsed.entity.casefold()]
                ids = list(dict.fromkeys(same_entity + ids))[:12]
        verdict = self.verify_claim(claim, ids)
        structured = verdict.method == "structured_fact"
        return {**verdict.model_dump(), "citations": self.citations(verdict.evidence_ids, structured),
                "conflicts": self.citations(verdict.conflict_ids, structured),
                "conflict_observations": self.conflict_details(verdict.conflict_ids)}

    def query_conflicts(self, query, allowed, trace):
        seen = {cite["chunk_id"] for claim in trace for cite in claim["conflicts"]}
        for group in self.conflict_groups:
            entity, attribute = group[0].entity, group[0].attribute
            ids = {item.evidence_id for item in group}
            relevant = (attribute == "total_credits" and query.intent == "credits" or
                        attribute in {"course_code", "course_name"} and query.intent == "general")
            if relevant and (entity.upper() in query.entities or
                             re.search(rf"\b{re.escape(entity)}\b", query.expanded, re.I)) and (
                    ids & allowed) and not ids <= seen:
                trace.append({"text": entity, "status": "conflicting", "method": "structured_fact",
                              "reason": "Applicable source records disagree. Check with VinUniversity for clarification.",
                              "citations": [], "conflicts": self.citations([item.evidence_id for item in group], True),
                              "conflict_observations": [item.model_dump() for item in group]})

    def ask(self, question, language, mode, top_k=5, include_draft=False, initial_hits=None):
        if self.provider is None:
            raise Unavailable("Generation provider unavailable")
        start = perf_counter()
        query = analyze(question, language)
        language = "vi" if query.language in {"vi", "mixed"} else "en"
        timings = dict(retrieval=0.0, reranking=0.0, generation=0.0, verification=0.0)
        if not scope_supported(query.text):
            timings["total"] = elapsed(start)
            response = {"answer": LIMITS[language]["abstained"], "language": language, "status": "abstained",
                        "claims": [], "citations": [], "timing_ms": timings}
            if include_draft:
                response["drafts"] = [{"claims": []}]
            return response
        trace, accepted = [], {}
        partial = False
        drafts = []
        replayed_ms = 0.0
        for attempt in range(2):
            round_mode = "hybrid" if attempt and mode == "hybrid_rerank" else mode
            limit = top_k if not attempt else min(20, top_k * 2)
            if not attempt and initial_hits is not None:
                hits = initial_hits
                replayed_ms = hits["timing_ms"]["total"]
            else:
                hits = self.retriever.search(question, round_mode, limit)
            times = hits["timing_ms"]
            timings["retrieval"] += times["total"] - times["reranking"]
            timings["reranking"] += times["reranking"]
            evidence = self.context(hits["results"][:limit])
            stage = perf_counter()
            draft = self.provider.generate(question, language, evidence)
            timings["generation"] += elapsed(stage)
            drafts.append(draft.model_dump())
            stage = perf_counter()
            allowed = {item["chunk_id"] for item in evidence}
            partial = draft.missing or not draft.claims
            for claim in draft.claims:
                verdict = self.verify_claim(claim.text, claim.evidence_ids, allowed)
                structured = verdict.method == "structured_fact"
                item = {"text": claim.text, "status": verdict.status.lower(), "method": verdict.method,
                        "reason": verdict.reason, "citations": self.citations(verdict.evidence_ids, structured),
                        "conflicts": self.citations(verdict.conflict_ids, structured),
                        "conflict_observations": self.conflict_details(verdict.conflict_ids)}
                trace.append(item)
                if verdict.status == "SUPPORTED":
                    accepted[claim.text] = item
                else:
                    partial = True
            self.query_conflicts(query, allowed, trace)
            timings["verification"] += elapsed(stage)
            if not partial or any(item["status"] == "conflicting" for item in trace):
                break
        conflicting = any(item["status"] == "conflicting" for item in trace)
        status = ("partial" if partial or conflicting else "supported") if accepted else (
            "conflicting" if conflicting else "abstained")
        lines = [f"{item['text']} " + " ".join(
            f"[{cite['chunk_id']}, p. {cite['page']}]" for cite in item["citations"]) for item in accepted.values()]
        if status != "supported":
            lines.append(LIMITS[language][status])
        if conflicting and status == "partial":
            lines.append(LIMITS[language]["conflicting"])
        timings["total"] = round(elapsed(start) + replayed_ms, 3)
        response = {"answer": "\n".join(lines), "language": language, "status": status,
                    "claims": trace, "citations": [cite for item in accepted.values() for cite in item["citations"]],
                    "timing_ms": timings, "generation": {"provider": self.provider.name,
                         "model": self.provider.model, "model_version": draft._model_version or self.provider.model,
                         "prompt_version": PROMPT_VERSION}}
        if include_draft:
            response["drafts"] = drafts
        return response
