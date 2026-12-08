"""Frozen V2.3 evaluation with a transport-level request and spending guard."""
import argparse
import json
import os
import platform
import subprocess
from collections import defaultdict
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import httpx
from dotenv import load_dotenv
from openai import OpenAI

from scripts.evaluate_v21 import answer_metrics, load_collection, result_summary, source_fixture
from src.evaluation.metrics import latency, mean, retrieval_metrics
from src.generation import OpenAIProvider, PROMPT_VERSION, TRANSLATION_VERSION, Variants
from src.pipeline import NLI_MODEL, MockProvider, Pipeline
from src.retrieval.ranking import Unavailable, search
from src.schemas import AskRequest, MODES
from src.storage import RESULTS

MODEL = "gpt-4.1-mini-2025-04-14"
SOURCE = "https://developers.openai.com/api/docs/models/gpt-4.1-mini"
MAX_OUTPUT = 1500


def save(name, data):
    path = RESULTS / f"v24-{name}.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def charge(inp, cached, out):
    return (Decimal(".40") * (inp - cached) + Decimal(".10") * cached + Decimal("1.60") * out) / 1_000_000


class Budget:
    def __init__(self, cap, usd):
        self.cap, self.usd = cap, usd
        self.rows, self.contexts = [], []
        self.case, self.stop = "probe", None
        self.reserve = charge(1_047_576, 0, MAX_OUTPUT)
        self.started = None

    def save(self):
        settled = sum((Decimal(row["estimated_usd"]) for row in self.rows if "estimated_usd" in row), Decimal(0))
        unknown = sum("estimated_usd" not in row for row in self.rows) * self.reserve
        save("request-ledger", {"attempts": len(self.rows), "max_calls": self.cap, "max_usd": str(self.usd),
             "estimated_successful_usd": str(settled), "unsettled_reserve_usd": str(unknown),
             "per_request_reserve_usd": str(self.reserve), "stop_reason": self.stop, "transport_retries": 0,
             "pricing": {"source": SOURCE, "as_of": "2026-12-04", "rates_per_million": [0.40, 0.10, 1.60]},
             "reported_tokens": {key: sum(row.get("tokens", {}).get(key, 0) for row in self.rows)
                                 for key in ("input", "cached", "output")}, "ledger": self.rows})
        return settled + unknown

    def before(self, request):
        if request.url.scheme != "https" or request.url.host != "api.openai.com":
            raise Unavailable("Unexpected provider endpoint")
        if len(self.rows) >= self.cap:
            self.stop = "Request cap reached"
        if self.save() + self.reserve > self.usd:
            self.stop = self.stop or "Spending cap would be exceeded by maximum request reserve"
        if self.stop:
            self.save()
            raise Unavailable(self.stop)
        data = json.loads(request.content)
        if data.get("model") != MODEL or not 0 < data.get("max_completion_tokens", 0) <= MAX_OUTPUT:
            self.stop = "Unexpected model or output limit"
            raise Unavailable(self.stop)
        self.rows.append({"attempt": len(self.rows) + 1, "case": self.case})
        for message in data.get("messages", []):
            if message.get("role") != "user":
                continue
            try:
                payload = json.loads(message["content"])
            except (TypeError, ValueError):
                continue
            if isinstance(payload, dict) and "evidence" in payload:
                self.contexts.append({"request": len(self.rows), "correction": "correction" in payload,
                                      "evidence": payload["evidence"]})
        self.save()
        self.started = perf_counter()

    def after(self, response):
        response.read()
        row = self.rows[-1]
        row["http"] = response.status_code
        row["elapsed_ms"] = round((perf_counter() - self.started) * 1000, 3)
        try:
            data = response.json()
        except ValueError:
            data = {}
        if response.is_error:
            code = (data.get("error") or {}).get("code")
            allowed = {"insufficient_quota", "billing_hard_limit_reached", "billing_not_active",
                       "invalid_api_key", "model_not_found", "account_deactivated", "rate_limit_exceeded"}
            row["error_code"] = code if isinstance(code, str) and code in allowed else None
            if self.case == "probe" or response.status_code in {401, 402, 403, 429} or row["error_code"]:
                self.stop = f"Provider returned HTTP {response.status_code}"
        else:
            usage = data.get("usage") or {}
            inp, out = usage.get("prompt_tokens"), usage.get("completion_tokens")
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            row["model"] = data.get("model")
            if row["model"] == MODEL and all(type(n) is int and n >= 0 for n in (inp, out, cached)) and cached <= inp:
                row["tokens"] = {"input": inp, "cached": cached, "output": out}
                row["estimated_usd"] = str(charge(inp, cached, out))
            else:
                self.stop = "Returned model or token usage could not be verified"
        self.save()


def build_questions(fixture, docs):
    rows = [{"id": f"{i+1:02}-{lang}", "pair": f"{lang}->{record['language']}", "question": text,
             "gold": record["answer"], "document": item["document_id"]}
            for i, (record, item) in enumerate(zip(fixture["cases"], docs)) for lang, text in record["queries"].items()]
    rows.extend({"id": f"U{i+1}", "pair": "unanswerable", "question": text, "gold": None, "document": None}
                for i, text in enumerate(fixture.get("unanswerable", [])))
    return rows


def generation_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        for condition, data in row["summaries"].items():
            for pair in ("all", row["pair"]):
                groups[condition, pair].append(data)
    summary = defaultdict(dict)
    for (condition, pair), cases in groups.items():
        expected = [item for item in cases if item["answerable"]]
        summary[condition][pair] = answer_metrics(cases) | {
            "abstention_accuracy": mean([item["abstained"] != item["answerable"] for item in cases]),
            "false_abstention_rate": mean([item["abstained"] for item in expected]),
            "semantic_correctness": None, "semantic_completeness": None, "citation_completeness": None}
    return summary


def generation(pipe, provider, budget, cid, snapshot, cases, live):
    completed = []
    lookup = {item.chunk_id: item for item in snapshot[0]}
    for spec in cases:
        row = dict(spec, summaries={}, drafts=[])
        req = AskRequest(collection_id=cid, question=spec["question"], mode="dense")
        pipe.provider = MockProvider()
        row["A_mock"] = pipe.ask(req, snapshot=snapshot, correction=False)
        row["summaries"]["A_mock"] = result_summary(row["A_mock"], spec["gold"], spec["document"])
        pipe.provider = provider
        if live and not budget.stop:
            budget.case = spec["id"]
            start, offset = len(budget.rows), len(budget.contexts)
            try:
                def record(attempt, draft, trace):
                    row["drafts"].append({"attempt": attempt, "draft": draft.model_dump(), "trace": trace})
                row["D_live"] = pipe.ask(req, snapshot=snapshot, observe_draft=record)
                row["summaries"]["D_live"] = result_summary(row["D_live"], spec["gold"], spec["document"])
            except (Unavailable, TimeoutError, ValueError) as error:
                row["live_error"] = str(error) if isinstance(error, (Unavailable, TimeoutError)) else "Local validation error"
            row["attempt_numbers"] = [item["attempt"] for item in budget.rows[start:]]
            row["provider_evidence"] = budget.contexts[offset:]
            if row["drafts"]:
                draft, trace = row["drafts"][0]["draft"], row["drafts"][0]["trace"]
                raw = [{"text": item["text"], "citations": [
                        {"document_id": lookup[cid].document_id, "chunk_id": cid} for cid in item["evidence_ids"]
                        if cid in lookup]} for item in draft["claims"]]
                verified = [item for item in trace if item["status"] == "SUPPORTED"]
                row["initial_claims_rejected_by_gate"] = len(raw) - len(verified)
                for name, items in (("B_unverified", raw), ("C_verified", verified)):
                    status = "partial" if items and (draft["missing"] or len(items) < len(raw)) else "supported"
                    if not items:
                        status = "conflicting" if name == "C_verified" and any(
                            item["status"] == "CONFLICTING" for item in trace) else "abstained"
                    row[name] = {"status": status, "answer": " ".join(item["text"] for item in items),
                                 "verified_claims": items, "citations": [cite for item in items for cite in item["citations"]],
                                 "usage": None, "timing_ms": {"total": 0}}
                    row["summaries"][name] = result_summary(row[name], spec["gold"], spec["document"])
                    row[name]["timing_ms"] = row["summaries"][name]["timing_ms"] = None
        completed.append(row)
        save("generation", {"cases": completed, "metrics": generation_summary(completed), "status": "in_progress"})
        if len(completed) % 10 == 0:
            print(f"Generation {len(completed)}/{len(cases)}; requests {len(budget.rows)}", flush=True)
    save("generation", {"cases": completed, "metrics": generation_summary(completed),
                        "status": "partial" if live and any("D_live" not in row for row in completed) else "complete"})


def summarize_retrieval(scored):
    groups = defaultdict(list)
    for row in scored:
        if row["gold_rank"] is not None:
            for pair in ("all", row["pair"]):
                groups[row["mode"], pair].append(row)
    summary = defaultdict(dict)
    for (mode, pair), group in groups.items():
        summary[mode][pair] = {"count": len(group),
            **{f"recall_at_{k}": mean([0 < row["gold_rank"] <= k for row in group]) for k in (1, 5, 10)},
            "mrr": mean([1 / row["gold_rank"] if row["gold_rank"] else 0 for row in group]),
            "ndcg_at_5": mean([row["ndcg_at_5"] for row in group]),
            "latency_ms": latency([row["timing_ms"]["total"] for row in group])}
    return summary


def retrieval(pipe, snapshot, cases, budget, live):
    scored = []
    for mode in (*MODES, "sparse_translation"):
        for spec in cases:
            translated = mode == "sparse_translation"
            if translated and (not live or budget.stop or spec["document"] is None):
                continue
            budget.case = "translation-" + spec["id"]
            result = search(snapshot, pipe.models, spec["question"], "sparse" if translated else mode, 10,
                            expansion="translation" if translated else "off", provider=pipe.provider_session())
            found = [item["evidence"]["document_id"] for item in result["results"]]
            target = spec["document"]
            scored.append(dict(spec, mode=mode, gold_rank=(found.index(target) + 1 if target in found else 0) if target else None,
                               ndcg_at_5=retrieval_metrics(found,{target},5)["ndcg"] if target else None,
                               timing_ms=result["timing_ms"], ranking=result["results"],
                               variants=result["variants"], warning=result["warning"]))
            if translated:
                save("retrieval", {"cases": scored, "metrics": summarize_retrieval(scored)})
        save("retrieval", {"cases": scored, "metrics": summarize_retrieval(scored)})
        print(f"Retrieval complete: {mode}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--max-calls", type=int)
    parser.add_argument("--max-usd", type=Decimal)
    args = parser.parse_args()
    if args.live and not (args.max_calls and 0 < args.max_calls <= 250 and args.max_usd and 0 < args.max_usd <= 1):
        parser.error("Live mode requires caps of at most 250 requests and $1 USD")
    if args.live and (RESULTS / "v24-request-ledger.json").exists():
        parser.error("An attempt ledger already exists. Review its recorded usage before further calls.")
    fixture, sha = source_fixture("v2-heldout.json")
    metadata = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "branch": subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
                "fixture_sha256": sha, "platform": platform.platform(), "python": platform.python_version(),
                "dependencies": {name: version(name) for name in ("openai", "torch", "transformers",
                    "sentence-transformers", "rank-bm25", "faiss-cpu", "pydantic", "httpx")},
                "generation_prompt": PROMPT_VERSION, "translation_prompt": TRANSLATION_VERSION,
                "snapshot": MODEL, "generation_mode": "dense", "generation_top_k": 5, "retrieval_top_k": 10}
    load_dotenv()
    os.environ["HF_HUB_OFFLINE"] = "1"
    RESULTS.mkdir(exist_ok=True)
    budget = Budget(args.max_calls or 0, args.max_usd or Decimal(0))
    save("configuration", metadata)
    with httpx.Client(follow_redirects=False, event_hooks={"request": [budget.before], "response": [budget.after]}) as http:
        provider = MockProvider()
        if args.live:
            client = OpenAI(base_url="https://api.openai.com/v1", timeout=30, max_retries=0, http_client=http)
            provider = OpenAIProvider(MODEL, 30, retries=0, output_tokens=MAX_OUTPUT, max_run_calls=args.max_calls, client=client)
        with TemporaryDirectory(dir=RESULTS) as temporary:
            pipe = Pipeline(Path(temporary) / "collection.sqlite3", enabled=True, provider=provider)
            if pipe.models.encoder is None or pipe.models.reranker is None or pipe.nli is None:
                raise RuntimeError("Pinned dense, reranker and NLI models are required")
            cid, docs, snapshot = load_collection(pipe, fixture, sha)
            config = getattr(pipe.models.reranker.model, "config", None)
            metadata |= {"index_manifest": snapshot[2], "rerank_depth": pipe.models.depth,
                         "reranker": os.getenv("VERIRAG_RERANK_MODEL", "BAAI/bge-reranker-v2-m3"),
                         "reranker_revision": getattr(config, "_commit_hash", None) or os.getenv("VERIRAG_RERANK_REVISION"),
                         "nli": os.getenv("VERIRAG_NLI_MODEL", NLI_MODEL),
                         "nli_threshold": pipe.threshold, "nli_revision": pipe.nli.revision,
                         "torch_threads": __import__("torch").get_num_threads()}
            save("configuration", metadata)
            cases = build_questions(fixture, docs)
            if args.live:
                budget.save()
                try:
                    provider.session().call(Variants, "credential_probe", [
                        {"role": "user", "content": "Return JSON with brief en and vi greetings."}])
                except (Unavailable, TimeoutError, ValueError):
                    budget.stop = budget.stop or "Structured credential probe failed"
                budget.save()
                print(f"Credential check: {budget.stop or 'passed'}", flush=True)
            generation(pipe, provider, budget, cid, snapshot, cases, args.live)
            retrieval(pipe, snapshot, cases, budget, args.live)
            if args.live:
                budget.save()


if __name__ == "__main__":
    main()
