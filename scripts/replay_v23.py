"""Offline V2.3 replay using the recorded V2.1/V2.2 fixtures and local NLI."""
import hashlib
import json
import os
from pathlib import Path

from dotenv import dotenv_values

from src.schemas import Evidence
from src.verification import verify
from src.verification.nli import MultilingualNLI

RESULTS = Path("results")
FIXTURE = Path("data/benchmarks/v2-smoke.json")


def read(name):
    return json.loads((RESULTS / name).read_bytes())


def evidence(chunk_id, document_id, text):
    return Evidence(chunk_id=chunk_id, document_id=document_id, document_version=1, text=text,
                    raw_text=text, content_type="paragraph",
                    source_locator={"kind": "lines", "start": 1, "end": 1})


class OverconfidentNLI:
    def score(self, pairs):
        return [{"entailment": 0.999, "contradiction": 0.0005, "neutral": 0.0005} for _ in pairs]


def main():
    initial = read("v21-live-initial.json")
    retest = read("v22-live-revalidation.json")
    previous = {row["case"]: row["after"] for row in read("v22-neighbor-replay.json")["cases"]}
    frozen = FIXTURE.read_bytes()
    sha = hashlib.sha256(frozen).hexdigest()
    expected = {file: digest for digest, file in (line.split() for line in
                FIXTURE.with_name("v2-sha256.txt").read_text(encoding="utf-8").splitlines())}
    if sha != expected[FIXTURE.name] or initial["retrieval"]["fixture_sha256"] != sha or retest["fixture_sha256"] != sha:
        raise ValueError("Recorded or benchmark fixture checksum mismatch")

    config = dotenv_values(".env")
    os.environ["HF_HUB_OFFLINE"] = "1"
    if config.get("HF_HOME"):
        os.environ.setdefault("HF_HOME", config["HF_HOME"])
    model = config.get("VERIRAG_NLI_MODEL") or "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
    nli = MultilingualNLI(model, config.get("VERIRAG_NLI_REVISION"))
    threshold = initial["retrieval"]["nli_threshold"]
    fixtures = json.loads(frozen)["cases"]
    nine, bounded, negatives = [], [], []
    by_case = {row["id"]: row for row in initial["smoke"]}
    for i in range(1, 10):
        case = f"S{i:02}"
        detail = by_case[case]["detail"]
        index, fixture = next((j, item) for j, item in enumerate(fixtures) if detail["query"] in item["queries"].values())
        did = f"fixture-{index:03}"
        current = evidence(did + ":1:1", did, fixture["text"])
        registry = {current.chunk_id: current}
        before = detail["claims"][0]
        after = verify(before["text"], [current.chunk_id], registry, [current], nli=nli, threshold=threshold)
        nine.append({"case": case, "claim": before["text"], "passage": current.raw_text,
                     "v21": before["status"], "v22": previous[case], "v23": after["status"],
                     "decision": after,
                     "citation_basis": "Frozen gold passage, used because failed traces omit rejected evidence IDs"})
        if case == "S04":
            delivery = next(item for item in retest["cases"] if item["id"] == case)
            for draft in delivery["drafts"]:
                for claim in draft["claims"]:
                    answer = verify(claim["text"], claim["evidence_ids"], registry, [current], nli=nli, threshold=threshold)
                    bounded.append({"attempt": draft["attempt"], "claim": claim["text"],
                                    "recorded_citations": claim["evidence_ids"], "v22": "INSUFFICIENT",
                                    "v23": answer["status"], "decision": answer})
    for row in read("v22-hard-negatives.json")["rows"]:
        source = evidence("negative:1:1", "negative", row["source"])
        verdict = verify(row["claim"], [source.chunk_id], {source.chunk_id: source}, [source],
                         nli=OverconfidentNLI(), threshold=threshold)
        negatives.append({"claim": row["claim"], "source": row["source"], "expected": row["expected"],
                          "v21": row["before"], "v22": row["after"], "v23": verdict["status"]})
    counts = {
        phase: {"supported": sum(item[phase] == "SUPPORTED" for item in nine),
                "abstentions": sum(item[phase] == "INSUFFICIENT" for item in nine),
                "stress_false_supports": sum(item[phase] == "SUPPORTED" for item in negatives)}
        for phase in ("v21", "v22", "v23")
    }
    report = {"fixture_sha256": sha, "paid_api_requests": 0, "local_nli_model": model,
              "local_nli_revision": nli.revision, "nli_threshold": threshold,
              "counts": counts, "nine_cases": nine, "recorded_bounded_drafts": bounded,
              "hard_negatives": negatives, "hard_negative_scoring": "Deliberately overconfident NLI stub"}
    (RESULTS / "v23-replay.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
    print(json.dumps(counts))
    print(f"Recorded bounded drafts supported: {sum(row['v23'] == 'SUPPORTED' for row in bounded)}/{len(bounded)}")
    accepted = (bool(bounded) and all(row["v23"] == "SUPPORTED" for row in bounded)
                and all(row["v23"] == row["v22"] for row in nine)
                and all(row["v23"] == row["expected"] for row in negatives))
    return int(not accepted)


if __name__ == "__main__":
    raise SystemExit(main())
