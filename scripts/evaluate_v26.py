"""Offline passage retrieval and verifier ablations on the frozen authentic suite."""
import argparse
import json
import os
import platform
import re
import subprocess
from collections import defaultdict
from hashlib import sha256
from importlib.metadata import version
from math import log2
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from dotenv import load_dotenv

import src.verification as verifier
import src.verification.facts as facts
from scripts.ablate_v24 import CachedNLI, evidence, metrics
from src.evaluation.metrics import latency, mean
from src.ingestion import chunk_blocks, extract
from src.pipeline import NLI_MODEL, MockProvider, Pipeline
from src.retrieval import EMBED_MODEL
from src.retrieval.ranking import search
from src.schemas import MODES
from src.verification.nli import MultilingualNLI

DATA = Path("data/benchmarks")
OUT = Path("results")


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def retrieve_metrics(rows):
    summary = {}
    for k in (1, 5, 10):
        summary[f"recall_at_{k}"] = mean([len(set(row["ranking"][:k]) & set(row["gold"])) / len(row["gold"])
                                         for row in rows if row.get("gold")])
        summary[f"complete_evidence_at_{k}"] = mean([set(row["gold"]) <= set(row["ranking"][:k])
                                                    for row in rows if len(row.get("gold", [])) > 1])
    summary["mrr_at_10"] = mean([row["rr"] for row in rows if row.get("gold")])
    summary["ndcg_at_5"] = mean([row["ndcg"] for row in rows if row.get("gold")])
    return summary | {"count": len(rows), "answerable": sum(bool(row.get("gold")) for row in rows),
                      "multiple_passages": sum(len(row.get("gold", [])) > 1 for row in rows),
                      "latency_ms": latency([row["timing_ms"]["total"] for row in rows])}


def retrieve(pipe, snapshot, questions, locators, eligible, modes=MODES, filename="v26-retrieval.json"):
    rows, summary = [], {}
    for mode in modes:
        groups = defaultdict(list)
        for question in questions:
            row = {key: question[key] for key in ("id", "pair", "domain", "category")}
            try:
                result = search(snapshot, pipe.models, question["question"], mode, 10, document_ids=eligible)
            except (ValueError, RuntimeError) as error:
                rows.append(row | {"mode": mode, "error": str(error)})
                continue
            ranking = list(dict.fromkeys(locators[hit["chunk_id"]] for hit in result["results"]))
            gold = {passage for claim in question["claims"] for passage in claim["evidence"]}
            ranks = [1 + index for index, cid in enumerate(ranking) if cid in gold]
            normalizer = sum(1 / log2(rank + 1) for rank in range(1, min(len(gold), 5) + 1))
            row |= {"mode": mode, "ranking": ranking, "gold": sorted(gold), "timing_ms": result["timing_ms"],
                    "raw_hits": [{"chunk_id": hit["chunk_id"], "score": hit["score"]} for hit in result["results"]],
                    "rr": 1 / ranks[0] if ranks else 0,
                    "ndcg": sum(1 / log2(rank + 1) for rank in ranks if rank <= 5) / normalizer if gold else None}
            rows.append(row)
            for key in ("all", "pair:" + row["pair"], "domain:" + row["domain"], "type:" + row["category"]):
                groups[key].append(row)
        summary[mode] = {group: retrieve_metrics(items) for group, items in groups.items()}
        write(OUT / filename, {"cases": rows, "metrics": summary, "complete_modes": list(summary)})
        print(f"Completed {mode} on {len(questions)} frozen questions", flush=True)


def ablate(pipe, cases, passages):
    original_parser = verifier.parse_fact
    original_recovery = verifier.recovered_fact
    model = CachedNLI(pipe.nli)
    rows = []
    for spec in cases:
        sources = [evidence(passages[pid]["text"], i) for i, pid in enumerate(spec["sources"])]
        allowed = {item.chunk_id: item for item in sources}
        ids = [sources[0].chunk_id] if spec.get("valid_citation", True) else ["stale:1:1"]

        def check(nli=model):
            return verifier.verify(spec["claim"], ids, allowed, sources, nli, pipe.threshold)

        predictions = {"full": check(), "no_nli": check(None)}
        with patch.object(facts, "subject_key", lambda text: text.removeprefix("the ").strip(" ,")), \
             patch.object(verifier, "canonical", lambda text: text), \
             patch.object(verifier, "recovered_fact", lambda text: None):
            predictions["no_multilingual_normalization"] = check()
        with patch.object(verifier, "parse_fact", lambda text: exact_only(original_parser, text)), \
             patch.object(verifier, "recovered_fact", lambda text: exact_only(original_recovery, text)):
            predictions["no_constraints"] = check()
        for method, function, replacement in (
            ("no_quantity_recovery", "recovered_fact", lambda text: None),
            ("no_temporal_recovery", "EXPLICIT_TIME", re.compile(r"(?!)")),
            ("no_sentence_recovery", "recover_sentence", lambda *args: args[-1]),
        ):
            with patch.object(verifier, function, replacement):
                predictions[method] = check()
        rows.append(spec | {"decisions": predictions, "predictions": {name: item["status"] for name, item in predictions.items()}})
    summary = {name: metrics(rows, name) for name in rows[0]["predictions"]} if rows else {}
    write(OUT / "v26-ablation.json", {"metrics": summary, "cases": rows})


def exact_only(parser, text):
    fact = parser(text)
    return fact if fact and fact.constraint.kind == "exact" else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sparse-only", action="store_true")
    parser.add_argument("--ablation-only", action="store_true")
    parser.add_argument("--reuse-index", action="store_true")
    args = parser.parse_args()
    if args.sparse_only and args.ablation_only:
        parser.error("Choose one partial run")
    load_dotenv()
    os.environ["HF_HUB_OFFLINE"] = "1"
    fixture = DATA / "v26-test.json"
    fixture_hash = sha256(fixture.read_bytes()).hexdigest()
    if fixture_hash != (DATA / "v26-test.sha256").read_text(encoding="utf-8").split()[0]:
        raise ValueError("Frozen test checksum changed")
    benchmark = json.loads(fixture.read_bytes())
    corpus = json.loads((OUT / "v26-source-cache/passages.json").read_bytes())
    by_id = {item["id"]: item for item in corpus}
    passages, lines, uploads = {}, {}, []
    manifest_bytes = (DATA / "v26-manifest.json").read_bytes()
    if sha256(manifest_bytes).hexdigest() != benchmark["manifest_sha256"]:
        raise ValueError("Frozen source manifest changed")
    manifest = json.loads(manifest_bytes)
    for record in manifest:
        source = by_id[record["id"]]
        if source.get("source_sha256") != record["source_sha256"]:
            raise ValueError(f"Source bytes changed for {record['id']}")
        items = source["passages"][:record["included_passages"]]
        serialized = json.dumps(items, ensure_ascii=False, sort_keys=True).encode()
        if sha256(serialized).hexdigest() != record["passage_sha256"]:
            raise ValueError(f"Passage extraction changed for {record['id']}")
        for index, item in enumerate(items):
            passages[item["id"]] = item
            lines[record["id"], 2 * index + 1] = item["id"]
        uploads.append((f"{record['id']}.txt", "text/plain", "\n\n".join(item["text"] for item in items).encode(), record["id"]))
    eligible = {record["id"] for record in manifest if record["group"] not in benchmark["dev_source_groups"]}
    if args.sparse_only:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(os.getenv("VERIRAG_EMBED_MODEL", EMBED_MODEL),
                                                  revision=os.getenv("VERIRAG_EMBED_REVISION"))
        chunks = [chunk for filename, media, data, doc_id in uploads
                  for chunk in chunk_blocks(extract(filename, media, data)[1], doc_id, 1, tokenizer)]
        locators = {item.chunk_id: lines[item.document_id, item.source_locator["start"]] for item in chunks}
        retrieve(SimpleNamespace(models=None), (chunks, None, None), benchmark["questions"], locators, eligible,
                 modes=("sparse",), filename="v26-retrieval-sparse.json")
        return
    if args.ablation_only:
        threshold = float(os.getenv("VERIRAG_V2_NLI_THRESHOLD", "0.90"))
        if threshold != 0.90:
            raise ValueError("The original NLI threshold is required")
        model = MultilingualNLI(os.getenv("VERIRAG_NLI_MODEL", NLI_MODEL), os.getenv("VERIRAG_NLI_REVISION"))
        ablate(SimpleNamespace(nli=model, threshold=threshold), benchmark["verification"], passages)
        return
    with TemporaryDirectory(dir=OUT) as temporary:
        database = OUT / "v26-index.sqlite3" if args.reuse_index else Path(temporary) / "collection.sqlite3"
        if args.reuse_index and not database.is_file():
            raise ValueError("No local V2.6 index cache exists")
        pipe = Pipeline(database, enabled=True, provider=MockProvider())
        if pipe.nli is None or pipe.models.encoder is None or pipe.models.reranker is None or pipe.threshold != .90:
            raise RuntimeError("The complete configured V2.5 baseline is required")
        cid = fixture_hash[:32]
        if not args.reuse_index:
            pipe.store.create("V2.6 authentic offline benchmark", cid)
            pipe.store.put_many(cid, uploads)
        snapshot = pipe.store.snapshot(cid)
        expected = {doc_id: sha256(data).hexdigest() for _, _, data, doc_id in uploads}
        if snapshot[2]["documents"] != expected or snapshot[2]["model"] != pipe.models.signature:
            raise ValueError("Index is incompatible with frozen corpus or configured model")
        locators = {item.chunk_id: lines[item.document_id, item.source_locator["start"]] for item in snapshot[0]}
        write(OUT / "v26-configuration.json", {
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "fixture_sha256": fixture_hash, "index_manifest": snapshot[2], "sources": len(uploads),
            "chunks": len(locators), "platform": platform.platform(), "python": platform.python_version(),
            "reranker": os.getenv("VERIRAG_RERANK_MODEL", "BAAI/bge-reranker-v2-m3"), "rerank_depth": pipe.models.depth,
            "reranker_revision": getattr(pipe.models.reranker.model.config, "_commit_hash", None),
            "nli": os.getenv("VERIRAG_NLI_MODEL", NLI_MODEL), "nli_revision": pipe.nli.revision,
            "nli_threshold": pipe.threshold, "paid_requests": 0,
            "dependencies": {name: version(name) for name in ("torch", "transformers", "sentence-transformers",
                                                              "faiss-cpu", "rank-bm25", "pymupdf")},
        })
        ablate(pipe, benchmark["verification"], passages)
        retrieve(pipe, snapshot, benchmark["questions"], locators, eligible)


if __name__ == "__main__":
    main()
