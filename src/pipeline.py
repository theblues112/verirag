import os
import re
from dataclasses import asdict
from time import perf_counter

from src.generation import OpenAIProvider
from src.generation.evidence_first import exact_difference, run as evidence_first
from src.query import analyze
from src.retrieval import elapsed
from src.retrieval.ranking import Models, Unavailable, search
from src.schemas import MODES, Claim, Draft
from src.storage import CollectionStore
from src.verification import INSTRUCTION, decision, sentences, verify
from src.verification.nli import MultilingualNLI

NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"


class MockProvider:
    name = "mock"
    model = "extractive-fixture-v2"

    def generate(self, question, language, evidence):
        stop = set("what when where was were is are does do did the a an to at on in for of how much many "
                   "là gì nào của có bao nhiêu vào trong ở lúc để cho không được từ và".split())
        query = set(re.findall(r"\w+", analyze(question).text.casefold())) - stop
        candidates = [(len(query & set(re.findall(r"\w+", line.casefold()))), line, item["chunk_id"])
                      for item in evidence for line in sentences(item["text"])
                      if 5 < len(line) < 400 and not INSTRUCTION.search(line) and analyze(line).language == language]
        if not candidates or max(candidates)[0] < max(2, 0.6 * len(query)):
            return Draft(language=language, claims=[], missing=True)
        _, text, cid = max(candidates)
        return Draft(language=language, claims=[Claim(id="c1", text=text, evidence_ids=[cid])])


class Pipeline:
    def __init__(self, database, enabled=True, models=None, provider=None):
        self.models = models or Models(enabled)
        self.store = CollectionStore(database, self.models)
        self.nli = None
        self.nli_error = None
        self.threshold = float(os.getenv("VERIRAG_V2_NLI_THRESHOLD", "0.90"))
        if not 0.5 < self.threshold <= 1:
            raise ValueError("NLI threshold must be above 0.5 and at most 1")
        if enabled:
            try:
                self.nli = MultilingualNLI(os.getenv("VERIRAG_NLI_MODEL", NLI_MODEL), os.getenv("VERIRAG_NLI_REVISION"))
            except Exception as error:
                self.nli_error = type(error).__name__
        configured = os.getenv("VERIRAG_PROVIDER", "mock")
        self.provider_mode = getattr(provider, "name", configured)
        self.provider_error = None
        if provider is not None:
            self.provider = provider
        elif configured == "mock":
            self.provider = MockProvider()
        elif configured == "openai":
            try:
                self.provider = OpenAIProvider.configured()
            except ValueError as error:
                self.provider = None
                self.provider_error = str(error)
        else:
            self.provider = None
            self.provider_error = "Set VERIRAG_PROVIDER to mock or openai"

    def provider_session(self):
        return self.provider.session() if isinstance(self.provider, OpenAIProvider) else self.provider

    def search(self, request, compare=False):
        snapshot = self.store.snapshot(request.collection_id, request.document_ids)
        session = self.provider_session()
        args = (request.top_k, request.document_ids, request.expansion, session)
        if not compare:
            return search(snapshot, self.models, request.question, request.mode, *args) | {"usage": usage(session)}
        result = {}
        for mode in MODES:
            try:
                offset = len(getattr(session, "calls", ()))
                result[mode] = search(snapshot, self.models, request.question, mode, *args) | {"usage": usage(session, offset)}
            except Unavailable as error:
                result[mode] = {"error": str(error)}
        return result

    def evidence(self, request, snapshot):
        return {item.chunk_id: item for item in snapshot[0]
                if request.document_ids is None or item.document_id in request.document_ids}

    def citations(self, ids, chunks):
        return [{"chunk_id": cid, "document_id": chunks[cid].document_id,
                 "version": chunks[cid].document_version, "locator": chunks[cid].source_locator}
                for cid in ids if cid in chunks]

    def verify(self, request):
        snapshot = self.store.snapshot(request.collection_id, request.document_ids)
        chunks = self.evidence(request, snapshot)
        ids = request.evidence_ids
        if ids is None:
            ranked = search(snapshot, self.models, request.claim, "sparse", 5, request.document_ids)
            ids = [hit["chunk_id"] for hit in ranked["results"]]
        return self.check(request.claim, ids, chunks, chunks)

    def check(self, text, ids, allowed, chunks, *, question=""):
        verdict = verify(text, ids, allowed, chunks.values(), self.nli, self.threshold, self.nli_error is not None,
                         question=question)
        return verdict | {"citations": self.citations(verdict["evidence_ids"], chunks),
                          "conflicts": self.citations(verdict["conflict_ids"], chunks),
                          "conflict_passages": [{"citation": citation, "excerpt": chunks[citation["chunk_id"]].raw_text[:800]}
                                                for citation in self.citations(
                                                    verdict["evidence_ids"] + verdict["conflict_ids"], chunks)
                                                if verdict["status"] == "CONFLICTING"],
                          "semantic_model": "ready" if self.nli is not None else
                          "unavailable" if self.nli_error else "disabled"}

    def ask(self, request, *, correction=True, observe_draft=None, snapshot=None, evidence_override=None):
        if self.provider is None:
            raise Unavailable(self.provider_error or "Generation provider unavailable")
        session = self.provider_session()
        experimental = request.architecture == "evidence_first"
        if experimental and not callable(getattr(session, "call", None)):
            raise Unavailable("Evidence-first answering requires a structured provider")
        if evidence_override is not None:
            correction = False
        live = isinstance(self.provider, OpenAIProvider)
        if live and self.nli is None:
            raise Unavailable("Independent semantic verifier unavailable. Enable and load the multilingual NLI model.")
        started = perf_counter()
        if snapshot is None:
            snapshot = self.store.snapshot(request.collection_id, request.document_ids)
        chunks = self.evidence(request, snapshot)
        if evidence_override is not None and (snapshot[2] is None or not set(evidence_override) <= chunks.keys()):
            raise ValueError("Oracle evidence must reference current selected chunks")
        language = analyze(request.question).response_language(request.response_language)
        timings = dict(translation=0.0, retrieval=0.0, reranking=0.0, generation=0.0, verification=0.0, correction=0.0)
        accepted, unresolved, blocked, trace = {}, {}, set(), []
        warnings = []
        queries = []
        correction_plan = None
        experiment = None
        tokenizer = getattr(self.models.encoder, "tokenizer", None)
        for attempt in range(2 if correction and not experimental else 1):
            attempt_start = perf_counter()
            if attempt and live and not session.remaining:
                warnings.append("Correction skipped because the provider call budget was reached.")
                break
            if evidence_override is not None:
                result = {"revision": snapshot[2]["revision"],
                          "results": [{"chunk_id": cid} for cid in dict.fromkeys(evidence_override)]}
            elif not attempt or correction_plan != "scoped_regeneration":
                mode = "hybrid" if attempt and request.mode == "hybrid_rerank" else request.mode
                depth = min(20, request.top_k * (attempt + 1))
                result = search(snapshot, self.models, request.question, mode, depth,
                                request.document_ids, request.expansion, session)
                times = result["timing_ms"]
                queries.append({key: result[key] for key in ("original_query", "normalized_query", "variants", "warning")})
                if result["warning"] and result["warning"] not in warnings:
                    warnings.append(result["warning"])
                timings["translation"] += times["translation"]
                timings["retrieval"] += max(0, times["total"] - times["reranking"] - times["translation"])
                timings["reranking"] += times["reranking"]
            ids = [hit["chunk_id"] for hit in result["results"]]
            # Add adjacent sections of the same document after primary hits.
            ordered = list(chunks)
            context, allowed, seen = [], {}, set()
            budget = 3000
            neighbors = {cid: i for i, cid in enumerate(ordered)}
            adjacent = [] if evidence_override is not None else [
                ordered[j] for cid in ids for j in (neighbors[cid]-1, neighbors[cid]+1)
                if 0 <= j < len(ordered) and chunks[ordered[j]].document_id == chunks[cid].document_id]
            limit = 8 if re.search(r"\b(?:and|và|còn|compare|so sánh)\b", request.question, re.I) else 5
            packed_ids = ids[:limit] if experimental and evidence_override is None else ids
            for cid in [*packed_ids, *adjacent]:
                if experimental and evidence_override is None and len(context) >= limit:
                    break
                item = chunks[cid]
                original = item.raw_text if live else item.text
                packed = original + (item.section or "")
                cost = (len(tokenizer(packed, add_special_tokens=False)["input_ids"])
                        if tokenizer is not None else len(packed.encode("utf-8"))) + 64
                if item.text not in seen and cost <= budget:
                    budget -= cost
                    seen.add(item.text)
                    allowed[cid] = item
                    context.append({"chunk_id": cid, "text": original, "section": item.section})
            if (live or experimental) and not context:
                incomplete, conflicting = True, False
                break
            stage = perf_counter()
            rejected = [{"text": item["text"], "status": item["status"], "reason": item["reason"]}
                        for item in trace if item["status"] != "SUPPORTED"]
            try:
                if experimental:
                    def check_source(text, cited):
                        return self.check(text, cited, allowed, chunks, question=request.question)

                    def check_records(text, records):
                        premises = {rid: allowed[record["source_id"]].model_copy(update={
                            "chunk_id": rid, "text": record["assertion"], "raw_text": record["assertion"],
                        }) for rid, record in records.items()}
                        return verify(text, list(premises), premises, premises.values(), self.nli, self.threshold,
                                      self.nli_error is not None, question=request.question)

                    draft, experiment = evidence_first(session, request.question, language, context, allowed,
                                                       check_source, check_records)
                    experiment["packing"] = {"candidate_depth": len(ids), "packed_ids": list(allowed)}
                elif live and attempt:
                    draft = session.generate(request.question, language, context, rejected=rejected)
                else:
                    draft = session.generate(request.question, language, context)
            except (Unavailable, TimeoutError):
                if not attempt or not accepted:
                    raise
                warnings.append("The correction provider did not complete. Showing verified claims only.")
                timings["generation"] += elapsed(stage)
                timings["correction"] += elapsed(attempt_start)
                break
            timings["generation"] += elapsed(stage)
            stage = perf_counter()
            incomplete = draft.missing or not draft.claims
            for claim in draft.claims:
                computed = experimental and experiment.get("computation") == "absolute_difference"
                if computed:
                    operands = {row["id"]: row for row in experiment["validated"]}
                    sound = all(check_source(row["assertion"], [row["source_id"]])["status"] == "SUPPORTED"
                                for row in operands.values())
                    sound = sound and exact_difference(request.question, language, operands) == (
                        claim.text, claim.evidence_ids)
                    item = decision("SUPPORTED" if sound else "INSUFFICIENT", "deterministic_arithmetic",
                                    "Rechecked both cited operands and recomputed the absolute difference",
                                    claim.evidence_ids if sound else [])
                    item["citations"] = self.citations(item["evidence_ids"], chunks)
                    if sound:
                        item["record_ids"] = list(operands)
                else:
                    item = self.check(claim.text, claim.evidence_ids, allowed, chunks, question=request.question)
                item |= {"text": claim.text, "claim_id": claim.id}
                if experimental and not computed and item["status"] == "SUPPORTED":
                    binding = next(entry for entry in experiment["bindings"] if entry["claim_id"] == claim.id)
                    retained = {row["id"]: row for row in experiment["validated"]
                                if row["id"] in binding["record_ids"] and row["source_id"] in item["evidence_ids"]}
                    proof = check_records(claim.text, retained)
                    if proof["status"] != "SUPPORTED" or set(proof["evidence_ids"]) != retained.keys():
                        item = decision("INSUFFICIENT", "record_consistency", "Final citations lost supporting records") | {
                            "text": claim.text, "claim_id": claim.id, "citations": []}
                    else:
                        item["record_ids"] = list(retained)
                trace.append(item)
                if item["status"] == "SUPPORTED":
                    accepted[claim.text] = item
                else:
                    incomplete = True
                    if item["status"] in {"CONTRADICTED", "CONFLICTING"}:
                        accepted.pop(claim.text, None)
                    if item["status"] != "INSUFFICIENT" or item["method"] in {"integrity", "atomicity"}:
                        blocked.add(claim.text)
                    elif request.answering_mode == "assisted":
                        unresolved[claim.text] = {
                            "text": claim.text, "status": "UNRESOLVED", "reason": item["reason"],
                            "review_sources": self.citations(claim.evidence_ids, allowed),
                        }
            timings["verification"] += elapsed(stage)
            if observe_draft is not None:
                observe_draft(attempt, draft, trace[:])
            if attempt:
                timings["correction"] += elapsed(attempt_start)
            conflicting = any(item["status"] == "CONFLICTING" for item in trace) or (
                experimental and any((item["source_verdict"] or {}).get("status") == "CONFLICTING"
                                     for item in experiment["rejected"]))
            if not incomplete or conflicting:
                break
            if not attempt and live and correction and not experimental:
                correction_plan = plan_correction(draft, trace)
                if correction_plan == "abstain":
                    break
        state = ("conflicting" if conflicting else "partial" if accepted and incomplete else
                 "supported" if accepted else "abstained")
        lines = [text + " " + " ".join(f"[{cid}]" for cid in item["evidence_ids"]) for text, item in accepted.items()]
        notices = {"en": {"conflicting": "Applicable sources disagree.", "partial": "Evidence supports only part of the answer.",
                          "abstained": "The selected evidence is insufficient."},
                   "vi": {"conflicting": "Các nguồn áp dụng có thông tin mâu thuẫn.", "partial": "Bằng chứng chỉ hỗ trợ một phần câu trả lời.",
                          "abstained": "Bằng chứng được chọn chưa đủ để trả lời."}}
        if state != "supported":
            lines.append(notices[language][state])
        if self.store.revision(request.collection_id) != result["revision"]:
            raise Unavailable("The collection changed while answering. Retry against the current revision.")
        calls = usage(session)
        actual = next((item["model"] for item in reversed(calls["calls"]) if not item["error_code"]), None)
        return {"answer": "\n".join(lines), "status": state, "language": language, "claims": trace,
                "verified_claims": list(accepted.values()), "warnings": warnings, "usage": calls,
                "unresolved_claims": [item for text, item in unresolved.items() if text not in accepted and text not in blocked],
                "citations": [citation for item in accepted.values() for citation in item["citations"]],
                "timing_ms": timings | {"total": elapsed(started)},
                "provider": self.provider.name, "model": actual or getattr(self.provider, "model", None),
                "revision": result["revision"], "queries": queries, "correction_plan": correction_plan,
                "evidence_experiment": experiment}


def plan_correction(draft, trace):
    if draft.abstention_reason == "out_of_scope":
        return "abstain"
    if not trace or draft.missing or any(item["method"] in {"entity_scope", "structured", "no_match"}
                                        for item in trace if item["status"] == "INSUFFICIENT"):
        return "evidence_expansion"
    return "scoped_regeneration"


def usage(session, offset=0):
    calls = [asdict(item) for item in getattr(session, "calls", [])[offset:]]
    totals = {field: sum(item[field] or 0 for item in calls)
              for field in ("input_tokens", "output_tokens", "cached_input_tokens", "reasoning_tokens")}
    return totals | {"calls": calls, "estimated_cost": None}
