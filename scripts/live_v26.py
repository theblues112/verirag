"""Credentialed paired V2.6 run. The transport guard owns all paid limits."""
import argparse
import json
import os
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import httpx
from dotenv import load_dotenv
from openai import OpenAI

from scripts.evaluate_v24 import MODEL, SOURCE, Budget, charge
from src.generation import OpenAIProvider, Variants
from src.pipeline import Pipeline
from src.retrieval.ranking import Unavailable
from src.schemas import AskRequest

OUT = Path("results")
DATA = Path("data/benchmarks")
CALLS, INPUT, OUTPUT, PER_OUTPUT = 241, 1_100_000, 250_000, 1000
USD = Decimal("1")


def save(name, data):
    path = OUT / f"v26-{name}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


class LiveBudget(Budget):
    def __init__(self):
        super().__init__(CALLS, USD)

    def totals(self):
        settled = {"input": 0, "cached": 0, "output": 0}
        reserved = {"input": 0, "output": 0}
        cost = Decimal(0)
        for row in self.rows:
            if "tokens" in row:
                for field in settled:
                    settled[field] += row["tokens"][field]
                cost += Decimal(row["estimated_usd"])
            else:
                for field in reserved:
                    reserved[field] += row["reservation"][field]
        return settled, reserved, cost

    def save(self):
        actual, reserved, cost = self.totals()
        save("request-ledger", {"authorized": True, "phase": "live", "model": MODEL, "attempts": len(self.rows),
             "limits": {"attempts": CALLS, "input_tokens": INPUT, "output_tokens": OUTPUT, "estimated_usd": str(USD)},
             "reported_tokens": actual, "unsettled_tokens": reserved, "estimated_successful_usd": str(cost),
             "unsettled_estimated_usd": str(charge(reserved["input"], 0, reserved["output"])),
             "stop_reason": self.stop, "retries": 0, "pricing_source": SOURCE, "ledger": self.rows})

    def before(self, request):
        if request.url.scheme != "https" or request.url.host != "api.openai.com" or request.url.path != "/v1/chat/completions":
            raise Unavailable("Unexpected provider endpoint")
        data = json.loads(request.content)
        messages = data["messages"]
        if len(messages) > 2:
            raise Unavailable("Structured-output repair disabled for the frozen paired run")
        output = data.get("max_completion_tokens", 0)
        if data.get("model") != MODEL or not 0 < output <= PER_OUTPUT:
            raise Unavailable("Unexpected model or output limit")
        # Byte-level tokenization cannot produce more text tokens than UTF-8
        # bytes. Reserve additional room for provider message framing.
        reservation = {"input": len(request.content) + 1024, "output": output}
        actual, held, cost = self.totals()
        needed = {key: actual[key] + held[key] + reservation[key] for key in held}
        if len(self.rows) >= CALLS or needed["input"] > INPUT or needed["output"] > OUTPUT:
            self.stop = self.stop or "Request or token cap reached"
        projected = cost + charge(held["input"] + reservation["input"], 0, held["output"] + output)
        if projected > USD:
            self.stop = self.stop or "Estimated spending cap reached"
        if self.stop:
            self.save()
            raise Unavailable(self.stop)
        payload = json.loads(messages[-1]["content"]) if self.case != "probe" else {}
        operation = "probe" if self.case == "probe" else "correction" if "correction" in payload else "generation"
        if any(row["case"] == self.case and row["operation"] == operation for row in self.rows):
            raise Unavailable("Duplicate operation blocked")
        self.rows.append({"attempt": len(self.rows) + 1, "case": self.case, "operation": operation,
                          "reservation": reservation})
        if "evidence" in payload:
            self.contexts.append({"operation": operation, "evidence": payload["evidence"]})
        self.save()
        self.started = perf_counter()

    def after(self, response):
        super().after(response)
        row = self.rows[-1]
        if any(row.get("tokens", {}).get(key, 0) > value for key, value in row["reservation"].items()):
            self.stop = "Provider token consumption exceeded its request reservation"
            self.save()


def validate_inputs():
    fixture = (DATA / "v26-test.json").read_bytes()
    digest = sha256(fixture).hexdigest()
    if digest != (DATA / "v26-test.sha256").read_text().split()[0]:
        raise ValueError("Frozen test check failed")
    frozen = json.loads(fixture)
    manifest = (DATA / "v26-manifest.json").read_bytes()
    config = json.loads((OUT / "v26-configuration.json").read_bytes())
    if sha256(manifest).hexdigest() != frozen["manifest_sha256"] or config["fixture_sha256"] != digest:
        raise ValueError("Frozen manifest and index metadata do not agree")
    db = OUT / "v26-index.sqlite3"
    if not db.is_file():
        raise ValueError("Frozen local index is missing")
    ids = sorted(row["id"] for row in json.loads(manifest) if row["group"] not in frozen["dev_source_groups"])
    return digest, frozen["questions"], ids, config, db


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorized-live", action="store_true", required=True)
    parser.parse_args()
    for name in ("request-ledger", "live"):
        path = OUT / f"v26-{name}.json"
        if path.exists() and (name == "live" or json.loads(path.read_text(encoding="utf-8-sig"))["attempts"]):
            raise ValueError("Existing live artifacts prevent duplicate paid execution")
    digest, questions, ids, config, db = validate_inputs()
    load_dotenv()
    os.environ["HF_HUB_OFFLINE"] = "1"
    budget = LiveBudget()
    budget.save()
    rows = []

    def checkpoint(status):
        save("live", {"status": status, "fixture_sha256": digest, "model": MODEL, "retrieval_mode": "dense",
                      "top_k": 5, "expected_cases": len(questions), "cases": rows})

    with httpx.Client(follow_redirects=False, event_hooks={"request": [budget.before], "response": [budget.after]}) as http:
        api = OpenAI(base_url="https://api.openai.com/v1", timeout=30, max_retries=0, http_client=http)
        provider = OpenAIProvider(MODEL, 30, retries=0, output_tokens=PER_OUTPUT, max_run_calls=CALLS, client=api)
        try:
            provider.session().call(Variants, "credential_probe", [{"role": "user", "content":
                                    'Return JSON: {"en":"Hello","vi":"Xin chào"}.'.strip()}])
        except (Unavailable, TimeoutError, ValueError):
            budget.stop = budget.stop or "Credential or structured model probe failed"
        budget.save()
        if budget.stop:
            checkpoint("blocked")
            print(budget.stop, flush=True)
            return
        print("Credential and pinned model probe passed", flush=True)
        pipe = Pipeline(db, enabled=True, provider=provider)
        snapshot = pipe.store.snapshot(digest[:32])
        if (snapshot[2] != config["index_manifest"] or pipe.models.signature != snapshot[2]["model"]
                or pipe.nli is None or pipe.nli.revision != config["nli_revision"] or pipe.threshold != .90):
            raise ValueError("Frozen index, embedding or verifier mismatch")
        for spec in questions:
            if budget.stop:
                break
            budget.case, budget.contexts = spec["id"], []
            row = {"id": spec["id"], "drafts": []}

            def observe(attempt, draft, trace):
                row["drafts"].append({"attempt": attempt, "draft": draft.model_dump(), "trace": trace})

            request = AskRequest(collection_id=digest[:32], question=spec["question"], document_ids=ids,
                                 mode="dense", answering_mode="assisted")
            start = perf_counter()
            try:
                answer = pipe.ask(request, snapshot=snapshot, observe_draft=observe)
                row["assisted_review"] = answer.pop("unresolved_claims")
                row["verified_with_correction"] = answer
            except (Unavailable, TimeoutError, ValueError) as error:
                row["error"] = str(error) if not isinstance(error, ValueError) else "Local structured validation failed"
            row["elapsed_ms"] = round((perf_counter() - start) * 1000, 3)
            row["evidence"] = budget.contexts
            row["attempt_numbers"] = [item["attempt"] for item in budget.rows if item["case"] == spec["id"]]
            if row["drafts"]:
                initial = row["drafts"][0]
                row["standard_rag"] = initial["draft"]["claims"]
                row["verified_initial"] = [item for item in initial["trace"] if item["status"] == "SUPPORTED"]
            rows.append(row)
            checkpoint("in_progress")
            if len(rows) % 10 == 0:
                print(f"{len(rows)}/{len(questions)} cases, {len(budget.rows)} attempted requests", flush=True)
        checkpoint("complete" if len(rows) == len(questions) and not budget.stop else "partial")
        budget.save()


if __name__ == "__main__":
    main()
