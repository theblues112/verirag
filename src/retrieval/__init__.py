import os
from time import perf_counter

from src.query import TERMINOLOGY, analyze
from src.retrieval.fusion import fuse
from src.retrieval.sparse import Sparse
from src.storage import dump, read

EMBED_MODEL = "BAAI/bge-m3"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"


def elapsed(start):
    return round((perf_counter() - start) * 1000, 3)


def embedder(model, revision=None):
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(model, revision=revision)
    maybe_quantize(encoder[0])
    return encoder


def maybe_quantize(owner):
    if os.getenv("VERIRAG_CPU_INT8", "0") != "1":
        return
    import torch

    # Dynamic quantization keeps the checkpoint and tokenizer multilingual.
    model = getattr(owner, "auto_model", None)
    if model is None:
        model = owner.model
    if next(model.parameters()).device.type != "cpu":
        raise ValueError("VERIRAG_CPU_INT8 requires a CPU model")
    if "fbgemm" in torch.backends.quantized.supported_engines:
        torch.backends.quantized.engine = "fbgemm"
    torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)


def model_revision(model):
    transformer = getattr(model[0], "auto_model", None)
    if transformer is None:
        transformer = model[0].model
    config = transformer.config
    return getattr(config, "_commit_hash", None)


def build_index(chunks, manifest, directory, variant, model, revision=None):
    import faiss

    directory.mkdir(parents=True, exist_ok=True)
    encoder = embedder(model, revision)
    vectors = encoder.encode([chunk.text for chunk in chunks], normalize_embeddings=True,
                             show_progress_bar=True, batch_size=8)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    temporary = directory / "dense.faiss.tmp"
    faiss.write_index(index, str(temporary))
    temporary.replace(directory / "dense.faiss")
    from src.storage import sha256

    dump(directory / "manifest.json", {
        "model": model, "revision": model_revision(encoder) or revision, "variant": variant,
        "cpu_int8": os.getenv("VERIRAG_CPU_INT8", "0") == "1",
        "corpus_sha256": manifest["pdf_sha256"], "files": manifest["files"],
        "faiss_sha256": sha256(directory / "dense.faiss"),
        "chunk_ids": [chunk.chunk_id for chunk in chunks], "terminology": TERMINOLOGY["version"],
    })


class Unavailable(Exception):
    pass


class Retriever:
    def __init__(self, chunks, manifest, directory, load_models=True, variant="structured"):
        self.chunks = {chunk.chunk_id: chunk for chunk in chunks}
        self.index_ids = list(self.chunks)
        self.sparse = Sparse([{"chunk_id": chunk.chunk_id, "text": chunk.text} for chunk in chunks])
        self.sparse.index(tuple(range(len(chunks))))
        self.encoder = self.index = self.reranker = self.index_metadata = None
        self.errors = {}
        self.depth = int(os.getenv("VERIRAG_RERANK_DEPTH", "15"))
        if not 1 <= self.depth <= 20:
            raise ValueError("VERIRAG_RERANK_DEPTH must be between 1 and 20")
        if load_models:
            try:
                import faiss
                from src.storage import sha256

                metadata = read(directory / "manifest.json")
                path = directory / "dense.faiss"
                if (metadata["chunk_ids"] != self.index_ids or metadata["files"] != manifest["files"] or
                        metadata["variant"] != variant or metadata["faiss_sha256"] != sha256(path)):
                    raise ValueError("Dense index does not match the extracted corpus")
                index = faiss.read_index(str(path))
                configured = os.getenv("VERIRAG_EMBED_MODEL", EMBED_MODEL)
                if metadata["model"] != configured:
                    raise ValueError("Dense index uses a different embedding model")
                if metadata["cpu_int8"] != (os.getenv("VERIRAG_CPU_INT8", "0") == "1"):
                    raise ValueError("Dense index uses a different precision setting")
                self.encoder = embedder(configured, metadata["revision"])
                self.index = index
                self.index_metadata = metadata
            except Exception as error:
                self.errors["dense"] = type(error).__name__ + ": " + str(error)
            try:
                from sentence_transformers import CrossEncoder

                self.reranker = CrossEncoder(os.getenv("VERIRAG_RERANK_MODEL", RERANK_MODEL),
                                             revision=os.getenv("VERIRAG_RERANK_REVISION"), max_length=512)
                maybe_quantize(self.reranker)
            except Exception as error:
                self.errors["reranker"] = type(error).__name__ + ": " + str(error)

    def search(self, question, mode, top_k=5, expand=True):
        start = perf_counter()
        query = analyze(question)
        times = dict(query=elapsed(start), sparse=0.0, dense=0.0, fusion=0.0, reranking=0.0)
        sparse, dense = [], []
        if mode != "dense":
            stage = perf_counter()
            sparse = self.sparse.search(query.expanded if expand else query.text,
                                        range(len(self.index_ids)), 20)
            times["sparse"] = elapsed(stage)
        if mode != "sparse":
            if self.index is None:
                raise Unavailable("Dense index or embedding model unavailable")
            stage = perf_counter()
            vector = self.encoder.encode([query.text], normalize_embeddings=True)
            scores, positions = self.index.search(vector, len(self.index_ids))
            dense = sorted(((self.index_ids[i], float(score))
                            for i, score in zip(positions[0], scores[0]) if i >= 0),
                           key=lambda pair: (-pair[1], pair[0]))[:20]
            times["dense"] = elapsed(stage)
        stage = perf_counter()
        ranked = sparse if mode == "sparse" else dense if mode == "dense" else fuse((sparse, dense), limit=40)
        times["fusion"] = elapsed(stage)
        rrf = dict(ranked) if mode.startswith("hybrid") else {}
        if mode == "hybrid_rerank":
            if self.reranker is None:
                raise Unavailable("Reranker unavailable")
            stage = perf_counter()
            candidates = ranked[:self.depth]
            scores = self.reranker.predict([(query.text, self.chunks[cid].text) for cid, _ in candidates],
                                           show_progress_bar=False)
            ranked = sorted(((cid, float(score)) for (cid, _), score in zip(candidates, scores)),
                            key=lambda pair: (-pair[1], pair[0]))
            times["reranking"] = elapsed(stage)
        sparse_scores, dense_scores = dict(sparse), dict(dense)
        results = [{"rank": i, "chunk_id": cid, "score": score,
                    "scores": {"sparse": sparse_scores.get(cid), "dense": dense_scores.get(cid),
                               "rrf": rrf.get(cid), "reranker": score if mode == "hybrid_rerank" else None},
                    "evidence": self.chunks[cid].model_dump()}
                   for i, (cid, score) in enumerate(ranked[:top_k], 1)]
        times["total"] = elapsed(start)
        return {"mode": mode, "language": query.language, "results": results, "timing_ms": times}
