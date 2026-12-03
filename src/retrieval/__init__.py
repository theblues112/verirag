import os
from time import perf_counter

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
