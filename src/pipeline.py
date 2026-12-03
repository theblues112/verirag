import os
import re
from time import perf_counter

from src.generation import OpenAIProvider
from src.query import analyze
from src.retrieval import elapsed
from src.retrieval.ranking import Models, Unavailable, search
from src.schemas import MODES, Claim, Draft
from src.storage import CollectionStore
from src.verification import INSTRUCTION, sentences, verify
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
        if provider is not None:
            self.provider = provider
        elif configured == "mock":
            self.provider = MockProvider()
        elif configured == "openai" and os.getenv("OPENAI_API_KEY"):
            self.provider = OpenAIProvider(os.getenv("VERIRAG_LLM_MODEL", "gpt-4.1-mini"),
                                           float(os.getenv("VERIRAG_TIMEOUT", "45")))
        else:
            self.provider = None

    def search(self, request, compare=False):
        snapshot = self.store.snapshot(request.collection_id, request.document_ids)
        args = (request.top_k, request.document_ids, request.expansion, self.provider)
        if not compare:
            return search(snapshot, self.models, request.question, request.mode, *args)
        result = {}
        for mode in MODES:
            try:
                result[mode] = search(snapshot, self.models, request.question, mode, *args)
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

    def check(self, text, ids, allowed, chunks):
        verdict = verify(text, ids, allowed, chunks.values(), self.nli, self.threshold, self.nli_error is not None)
        return verdict | {"citations": self.citations(verdict["evidence_ids"], chunks),
                          "conflicts": self.citations(verdict["conflict_ids"], chunks),
                          "semantic_model": "ready" if self.nli is not None else
                          "unavailable" if self.nli_error else "disabled"}

    def ask(self, request):
        if self.provider is None:
            raise Unavailable("Generation provider unavailable")
        started = perf_counter()
        snapshot = self.store.snapshot(request.collection_id, request.document_ids)
        chunks = self.evidence(request, snapshot)
        language = analyze(request.question).response_language(request.response_language)
        timings = dict(retrieval=0.0, reranking=0.0, generation=0.0, verification=0.0)
        accepted, trace = {}, []
        queries = []
        tokenizer = getattr(self.models.encoder, "tokenizer", None)
        for attempt in range(2):
            mode = "hybrid" if attempt and request.mode == "hybrid_rerank" else request.mode
            result = search(snapshot, self.models, request.question, mode, min(20, request.top_k * (attempt + 1)),
                            request.document_ids, request.expansion, self.provider)
            times = result["timing_ms"]
            queries.append({key: result[key] for key in ("original_query", "normalized_query", "variants", "warning")})
            timings["retrieval"] += times["total"] - times["reranking"]
            timings["reranking"] += times["reranking"]
            ids = [hit["chunk_id"] for hit in result["results"]]
            # Add adjacent sections of the same document after primary hits.
            ordered = list(chunks)
            context, allowed, seen = [], {}, set()
            budget = 3000
            neighbors = {cid: i for i, cid in enumerate(ordered)}
            for cid in [*ids, *(ordered[j] for cid in ids for j in (neighbors[cid]-1, neighbors[cid]+1)
                               if 0 <= j < len(ordered) and chunks[ordered[j]].document_id == chunks[cid].document_id)]:
                item = chunks[cid]
                cost = (len(tokenizer(item.text, add_special_tokens=False)["input_ids"])
                        if tokenizer is not None else len(item.text) // 3) + 32
                if item.text not in seen and cost <= budget:
                    budget -= cost
                    seen.add(item.text)
                    allowed[cid] = item
                    context.append({"chunk_id": cid, "text": item.text,
                                    "section": item.section, "source_locator": item.source_locator})
            stage = perf_counter()
            draft = self.provider.generate(request.question, language, context)
            timings["generation"] += elapsed(stage)
            stage = perf_counter()
            incomplete = draft.missing or not draft.claims
            for claim in draft.claims:
                item = self.check(claim.text, claim.evidence_ids, allowed, chunks) | {"text": claim.text}
                trace.append(item)
                if item["status"] == "SUPPORTED":
                    accepted[claim.text] = item
                else:
                    incomplete = True
            timings["verification"] += elapsed(stage)
            conflicting = any(item["status"] == "CONFLICTING" for item in trace)
            if not incomplete or conflicting:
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
        return {"answer": "\n".join(lines), "status": state, "language": language, "claims": trace,
                "citations": [citation for item in accepted.values() for citation in item["citations"]],
                "timing_ms": timings | {"total": elapsed(started)},
                "provider": self.provider.name, "revision": result["revision"], "queries": queries}
