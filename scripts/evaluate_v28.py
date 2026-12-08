"""Offline depth and packing diagnostics, plus the separately authorized A–F run."""
import argparse
import json
import os
import re
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import httpx
from dotenv import load_dotenv
from openai import OpenAI

from scripts.evaluate_v24 import MODEL, SOURCE, Budget, charge
from src.evaluation.metrics import latency
from src.generation import OpenAIProvider, Variants
from src.generation.evidence_first import PROMPT_VERSION
from src.pipeline import MockProvider, Pipeline
from src.retrieval.ranking import Unavailable, search
from src.schemas import AskRequest

OUT = Path("results")
FIXTURE = Path("data/benchmarks/v28-fresh.json")
CAP, INPUT, OUTPUT, REQUEST_OUTPUT = 133, 800_000, 133_000, 1000
USD = Decimal(".60")


def save(name, value):
    path = OUT / f"v28-{name}.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


class ExperimentBudget(Budget):
    def __init__(self):
        super().__init__(CAP, USD)

    def totals(self):
        actual = {key: sum(r.get("tokens", {}).get(key, 0) for r in self.rows) for key in ("input", "cached", "output")}
        held = {key: sum(r["reservation"][key] for r in self.rows if "tokens" not in r) for key in ("input", "output")}
        cost = charge(actual["input"], actual["cached"], actual["output"])
        return actual, held, cost

    def save(self):
        actual, held, cost = self.totals()
        save("request-ledger", {"authorized": True, "model": MODEL, "attempts": len(self.rows),
             "limits": {"attempts": CAP, "input_tokens": INPUT, "output_tokens": OUTPUT, "estimated_usd": str(USD)},
             "reported_tokens": actual, "unsettled_tokens": held, "estimated_usd": str(cost), "stop_reason": self.stop,
             "pricing": SOURCE, "ledger": self.rows})

    def before(self, request):
        if (request.url.scheme, request.url.host, request.url.path) != ("https", "api.openai.com", "/v1/chat/completions"):
            raise Unavailable("Unexpected paid endpoint")
        payload = json.loads(request.content)
        maximum = payload.get("max_completion_tokens", 0)
        if payload.get("model") != MODEL or not 0 < maximum <= REQUEST_OUTPUT or len(payload["messages"]) > 2:
            raise Unavailable("Unexpected model, output limit or repair attempt")
        reservation = {"input": len(request.content) + 1024, "output": maximum}
        actual, held, cost = self.totals()
        if (len(self.rows) >= CAP or actual["input"] + held["input"] + reservation["input"] > INPUT
                or actual["output"] + held["output"] + maximum > OUTPUT
                or cost + charge(held["input"] + reservation["input"], 0, held["output"] + maximum) > USD):
            self.stop = self.stop or "Authorized budget reached"
        if self.stop:
            self.save()
            raise Unavailable(self.stop)
        self.rows.append({"attempt": len(self.rows) + 1, "case": self.case, "reservation": reservation})
        if self.case != "probe":
            contents = json.loads(payload["messages"][-1]["content"])
            self.contexts.append(contents)
        self.save()
        self.started = perf_counter()

    def after(self, response):
        super().after(response)
        row = self.rows[-1]
        if any(row.get("tokens", {}).get(key, 0) > value for key, value in row["reservation"].items()):
            self.stop = "Provider consumption exceeded the recorded reservation"
            self.save()


def inputs():
    raw = FIXTURE.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != FIXTURE.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Frozen V2.8 fixture checksum changed")
    data = json.loads(raw)
    database = OUT / "v28-index.sqlite3"
    pipe = Pipeline(database, enabled=True, provider=MockProvider())
    if pipe.models.encoder is None:
        raise RuntimeError("Configured local dense encoder is unavailable")
    cid = digest[:32]
    docs = [(f"{sid}.txt", "text/plain", row["text"].replace("\n", " ").encode(), sid)
            for sid, row in data["sources"].items()]
    existing = next((row for row in pipe.store.collections() if row["collection_id"] == cid), None)
    if existing is None:
        pipe.store.create("V2.8 authentic excerpt comparison", cid)
    if existing is None or existing["revision"] == 0:
        pipe.store.put_many(cid, docs)
    snapshot = pipe.store.snapshot(cid)
    expected = {sid: sha256(content).hexdigest() for _, _, content, sid in docs}
    if snapshot[2]["documents"] != expected or snapshot[2]["model"] != pipe.models.signature:
        raise ValueError("Index does not match frozen sources and configured encoder")
    if len(snapshot[0]) != len(docs):
        raise ValueError("The passage-level fixture expects exactly one chunk per source")
    save("configuration", {"fixture_sha256": digest, "index": snapshot[2],
                           "nli_revision": pipe.nli.revision if pipe.nli else None, "threshold": pipe.threshold,
                           "extraction_prompt_version": PROMPT_VERSION, "model_requested": MODEL})
    return data, pipe, cid, snapshot


def dense_diagnostics(data, pipe, snapshot):
    rows = []
    for item in data["questions"]:
        result = search(snapshot, pipe.models, item["question"], "dense", 20)
        ids = list(dict.fromkeys(hit["evidence"]["document_id"] for hit in result["results"]))
        multi = bool(re.search(r"\b(?:and|và|còn|compare|so sánh)\b", item["question"], re.I))
        limit = 8 if multi else 5
        # This fixture has one short chunk per source, so document IDs are passage IDs.
        gold = set(item["gold"])
        rows.append({"id": item["id"], "gold": sorted(gold), "ranking": ids,
                     "complete": {str(k): gold <= set(ids[:k]) if gold else None for k in (5, 10, 20)},
                     "packed_ids": ids[:limit], "adaptive_complete": gold <= set(ids[:limit]) if gold else None,
                     "timing_ms": result["timing_ms"]})
    answerable = [row for row in rows if row["gold"]]
    multiple = [row for row in answerable if len(row["gold"]) > 1]
    summary = {name: {"count": len(group), "complete": {str(k): sum(row["complete"][str(k)] for row in group)
                                                       for k in (5, 10, 20)},
                      "adaptive_complete": sum(row["adaptive_complete"] for row in group)}
               for name, group in (("answerable", answerable), ("multi_passage", multiple))}
    save("offline-retrieval", {"summary": summary, "depth20_latency_ms": latency([row["timing_ms"]["total"] for row in rows]),
                               "cases": rows})
    print(summary, flush=True)


def compare(data, pipe, cid, snapshot, budget):
    if pipe.nli is None or pipe.threshold != .90:
        raise ValueError("The baseline verifier and unchanged threshold are required")
    with httpx.Client(follow_redirects=False, event_hooks={"request": [budget.before], "response": [budget.after]}) as http:
        client = OpenAI(base_url="https://api.openai.com/v1", timeout=30, max_retries=0, http_client=http)
        pipe.provider = OpenAIProvider(MODEL, 30, retries=0, output_tokens=REQUEST_OUTPUT,
                                      max_run_calls=CAP, client=client)
        try:
            pipe.provider.session().call(Variants, "credential_probe", [{"role": "user", "content": "Return en and vi greetings as JSON."}])
        except (Unavailable, ValueError, TimeoutError):
            budget.stop = budget.stop or "Credential or pinned model probe failed"
        budget.save()
        rows = []
        for item in data["questions"]:
            if budget.stop:
                break
            row = {"id": item["id"], "gold": item["gold"], "arms": {}}
            row_start = len(budget.rows)
            oracle = [chunk.chunk_id for chunk in snapshot[0] if chunk.document_id in item["gold"]]
            # Use the same packed inputs for the two architectures in each
            # evidence arm. The production default remains V2.7.
            ranked = search(snapshot, pipe.models, item["question"], "dense", 20)
            row["retrieval_ms"] = ranked["timing_ms"]["total"]
            retrieved = ranked["results"]
            limit = 8 if re.search(r"\b(?:and|và|còn|compare|so sánh)\b", item["question"], re.I) else 5
            retrieved = [hit["chunk_id"] for hit in retrieved[:limit]]
            for name, architecture, context in (("AC", "v27", retrieved), ("BD", "v27", oracle),
                                                 ("E", "evidence_first", retrieved), ("F", "evidence_first", oracle)):
                if budget.stop:
                    break
                budget.case, budget.contexts = f"{item['id']}:{name}", []
                start, drafts = perf_counter(), []
                request = AskRequest(collection_id=cid, question=item["question"], architecture=architecture, top_k=20)
                try:
                    result = pipe.ask(request, snapshot=snapshot, correction=False, evidence_override=context,
                                      observe_draft=lambda attempt, draft, trace: drafts.append(draft.model_dump()))
                    arm = {"final": result, "initial_draft": drafts[0] if drafts else None}
                except (Unavailable, TimeoutError, ValueError) as error:
                    arm = {"error": str(error)}
                row["arms"][name] = arm | {"source_chunks": context, "provider_payloads": budget.contexts,
                                             "latency_ms": (perf_counter()-start)*1000}
            row["attempts"] = list(range(row_start+1, len(budget.rows)+1))
            rows.append(row)
            save("live-drafts", {"rows": rows, "stop_reason": budget.stop, "expected_cases": len(data["questions"])})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorized-live", action="store_true")
    args = parser.parse_args()
    load_dotenv()
    os.environ["HF_HUB_OFFLINE"] = "1"
    OUT.mkdir(exist_ok=True)
    ledger = OUT / "v28-request-ledger.json"
    if args.authorized_live and ledger.exists() and json.loads(ledger.read_bytes())["attempts"]:
        raise ValueError("Existing paid ledger prevents duplicate runs")
    data, pipe, cid, snapshot = inputs()
    if not args.authorized_live:
        if not ledger.exists():
            save("request-ledger", {"authorized": False, "attempts": 0, "reported_tokens": None, "ledger": []})
        dense_diagnostics(data, pipe, snapshot)
    else:
        compare(data, pipe, cid, snapshot, ExperimentBudget())


if __name__ == "__main__":
    main()
