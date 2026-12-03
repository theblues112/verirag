import json
import os
import re
from pathlib import Path
from time import perf_counter

from src.query import VI, analyze, normalize
from src.retrieval import EMBED_MODEL, RERANK_MODEL, elapsed, embedder, maybe_quantize, model_revision
from src.retrieval.fusion import fuse
from src.retrieval.sparse import Sparse, tokenize


class Unavailable(Exception):
    pass


def multilingual_tokens(text):
    text = normalize(text)
    tokens = tokenize(text)
    for phrase in re.findall(r"[^\W\d_]+(?: [^\W\d_]+)+", text.casefold()):
        words = phrase.split()
        for left, right in zip(words, words[1:]):
            if any(word in VI or re.search(r"[ăđơưạ-ỹ]", word) for word in (left, right)):
                tokens.append(left + "_" + right)
    return tokens


class Models:
    def __init__(self, enabled=True):
        self.encoder = self.reranker = None
        self.signature = None
        self.errors = {}
        self.depth = int(os.getenv("VERIRAG_RERANK_DEPTH", "15"))
        if not 1 <= self.depth <= 20:
            raise ValueError("Invalid rerank depth")
        if enabled:
            model = os.getenv("VERIRAG_EMBED_MODEL", EMBED_MODEL)
            revision = os.getenv("VERIRAG_EMBED_REVISION")
            try:
                self.encoder = embedder(model, revision)
                self.signature = {"id": model, "revision": model_revision(self.encoder) or revision,
                                  "int8": os.getenv("VERIRAG_CPU_INT8") == "1"}
            except Exception as error:
                self.errors["embedding"] = type(error).__name__
            try:
                from sentence_transformers import CrossEncoder

                self.reranker = CrossEncoder(os.getenv("VERIRAG_RERANK_MODEL", RERANK_MODEL),
                                             revision=os.getenv("VERIRAG_RERANK_REVISION"), max_length=512)
                maybe_quantize(self.reranker)
            except Exception as error:
                self.errors["reranker"] = type(error).__name__

    def build(self, chunks):
        if not chunks:
            return None, None
        if self.encoder is None:
            if "embedding" in self.errors:
                raise Unavailable("Embedding model unavailable")
            return None, None
        import faiss

        vectors = self.encoder.encode([item["text"] for item in chunks], normalize_embeddings=True, batch_size=8)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return faiss.serialize_index(index).tobytes(), index.d


def query_variants(query, expansion, provider):
    variants = [query.text]
    warning = None
    if expansion == "dictionary" and os.getenv("VERIRAG_DICTIONARY"):
        dictionary = json.loads(Path(os.environ["VERIRAG_DICTIONARY"]).read_text(encoding="utf-8"))
        translations = [translation for term, translation in dictionary.items() if term.casefold() in query.text.casefold()]
        if translations:
            variants.append(" ".join([query.text, *translations]))
    elif expansion == "translation":
        try:
            variants.extend(provider.translate(query.original_query))
        except Exception:
            warning = "Translation unavailable. Searched the original query."
    unique = {}
    for item in variants:
        text = normalize(item)
        if text:
            unique.setdefault(text.casefold(), text)
    return list(unique.values()), warning


def weighted_fuse(branches):
    scores = {}
    weights = [2 if i == 0 else 1 for i in range(len(branches))]
    total = sum(weights)
    for weight, branch in zip(weights, branches):
        for rank, (cid, _) in enumerate(branch, 1):
            scores[cid] = scores.get(cid, 0) + (weight / total) / (60 + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:20]


def search(snapshot, models, question, mode, top_k, document_ids=None, expansion="off", provider=None):
    start = perf_counter()
    chunks, vectors, manifest = snapshot
    query = analyze(question)
    variant_start = perf_counter()
    variants, warning = query_variants(query, expansion, provider)
    translation = elapsed(variant_start) if expansion == "translation" else 0.0
    eligible = [i for i, item in enumerate(chunks) if document_ids is None or item.document_id in document_ids]
    lookup = {chunks[i].chunk_id: chunks[i] for i in eligible}
    times = dict(query=elapsed(start), translation=translation, sparse=0.0, dense=0.0, fusion=0.0, reranking=0.0)
    sparse, dense = [], []
    if eligible and mode != "dense":
        stage = perf_counter()
        index = Sparse([{"chunk_id": chunks[i].chunk_id, "text": chunks[i].text} for i in eligible],
                       multilingual_tokens, positive_idf=True)
        branches = [index.search(text, range(len(eligible)), 20) for text in variants]
        sparse = weighted_fuse(branches) if len(branches) > 1 else branches[0]
        times["sparse"] = elapsed(stage)
    if eligible and mode != "sparse":
        if not vectors or models.encoder is None or manifest["model"] != models.signature:
            raise Unavailable("Compatible dense index unavailable")
        import numpy as np
        import faiss

        stage = perf_counter()
        index = faiss.deserialize_index(np.frombuffer(vectors, dtype=np.uint8))
        if index.ntotal != len(chunks) or index.d != manifest["dimension"]:
            raise ValueError("Index dimensions do not match manifest")
        filtered = faiss.IndexFlatIP(index.d)
        filtered.add(index.reconstruct_batch(np.asarray(eligible, dtype=np.int64)))
        encoded = models.encoder.encode([query.text], normalize_embeddings=True)
        scores, positions = filtered.search(encoded, len(eligible))
        dense = sorted(((chunks[eligible[i]].chunk_id, float(score)) for i, score in zip(positions[0], scores[0])),
                       key=lambda pair: (-pair[1], pair[0]))[:20]
        times["dense"] = elapsed(stage)
    stage = perf_counter()
    ranked = sparse if mode == "sparse" else dense if mode == "dense" else fuse((sparse, dense), limit=40)
    times["fusion"] = elapsed(stage)
    pre_rerank = dict(ranked) if mode.startswith("hybrid") else {}
    if ranked and mode == "hybrid_rerank":
        if models.reranker is None:
            raise Unavailable("Reranker unavailable")
        stage = perf_counter()
        candidates = ranked[:models.depth]
        scores = models.reranker.predict([(query.text, lookup[cid].text) for cid, _ in candidates],
                                         show_progress_bar=False)
        ranked = sorted(((cid, float(score)) for (cid, _), score in zip(candidates, scores)),
                        key=lambda pair: (-pair[1], pair[0]))
        times["reranking"] = elapsed(stage)
    bs, ds = dict(sparse), dict(dense)
    return {"mode": mode, "language": query.language, "original_query": query.original_query,
            "normalized_query": query.text, "variants": variants, "warning": warning,
            "revision": manifest["revision"] if manifest else 0,
            "results": [{"rank": i, "chunk_id": cid, "score": score,
                         "scores": {"sparse": bs.get(cid), "dense": ds.get(cid), "rrf": pre_rerank.get(cid)},
                         "evidence": lookup[cid].model_dump()}
                        for i, (cid, score) in enumerate(ranked[:top_k], 1)],
            "timing_ms": times | {"total": elapsed(start)}}
