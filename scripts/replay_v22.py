"""Replay the two recorded V2.1 failures without invoking a provider."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from src.schemas import Evidence
from src.verification import verify


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recorded", type=Path, default=Path("results/v21-live-initial.json"))
    parser.add_argument("--output", type=Path, default=Path("results/v22-replay.json"))
    args = parser.parse_args()

    raw = args.recorded.read_bytes()
    recorded = json.loads(raw)
    fixture_file = Path("data/benchmarks/v2-smoke.json")
    fixture_raw = fixture_file.read_bytes()
    expected = {file: checksum for checksum, file in (
        line.split() for line in fixture_file.with_name("v2-sha256.txt").read_text(encoding="utf-8").splitlines()
    )}
    if sha(fixture_raw) != expected[fixture_file.name]:
        raise ValueError("The frozen smoke fixture checksum changed")
    if recorded["retrieval"]["fixture_sha256"] != sha(fixture_raw):
        raise ValueError("The live run references a different smoke fixture")

    fixtures = json.loads(fixture_raw)["cases"]
    original = next(case for case in recorded["smoke"] if case["id"] == "S01")
    rows = []
    for case_id in ("S02", "S03"):
        detail = next(case["detail"] for case in recorded["smoke"] if case["id"] == case_id)
        assert detail["gold_rank"] == 1 and len(detail["claims"]) == 1
        before = detail["claims"][0]
        fixture = next(item for item in fixtures if detail["query"] in item["queries"].values())
        # Failed trace rows expose only accepted citation IDs. Recover the
        # stable gold ID from S01, which used the same frozen source.
        assert original["detail"]["query"] in fixture["queries"].values()
        citation = original["detail"]["claims"][0]["citations"][0]
        evidence = Evidence(chunk_id=citation["chunk_id"], document_id=citation["document_id"],
                            document_version=citation["version"], content_type="paragraph", language="en",
                            source_locator=citation["locator"], text=fixture["text"], raw_text=fixture["text"])
        start = perf_counter()
        after = verify(before["text"], [evidence.chunk_id], {evidence.chunk_id: evidence}, [evidence])
        rows.append({"case": case_id, "claim": before["text"], "source": evidence.raw_text,
                     "citation_basis": "Frozen gold passage and S01 citation; failed trace omitted draft evidence IDs",
                     "before": {key: before[key] for key in ("status", "method", "reason", "evidence_ids")},
                     "after": after, "verification_ms": round((perf_counter() - start) * 1000, 3)})

    report = {"recorded_sha256": sha(raw), "fixture_sha256": sha(fixture_raw),
              "provider_calls": 0, "nli_calls": 0, "cases": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        print(f"{row['case']}: {row['before']['status']} -> {row['after']['status']}")
    return int(not all(row["after"]["status"] == "SUPPORTED" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
