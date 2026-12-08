"""Materialize the benchmark and bind the frozen test to exact source passages."""
import csv
import json
from hashlib import sha256
from pathlib import Path

from scripts.evaluate_v26 import DATA, OUT, write

PASSAGE_LIMIT = 64


def main():
    frozen = DATA / "v26-test.sha256"
    if frozen.exists():
        raise ValueError("Test benchmark already frozen")
    cache = json.loads((OUT / "v26-source-cache/passages.json").read_bytes())
    sources = {doc["id"]: doc for doc in cache if not doc.get("error")}
    passages = {passage["id"]: (doc, passage) for doc in sources.values()
                for passage in doc["passages"][:PASSAGE_LIMIT]}
    with (DATA / "v26-annotations.tsv").open(encoding="utf-8", newline="") as stream:
        annotations = list(csv.DictReader(stream, delimiter="\t"))
    splits = {"dev": [], "test": []}
    split_groups = {"dev": set(), "test": set()}
    verification = []
    for no, row in enumerate(annotations, 1):
        fields = [part.split("=", 1) for part in row["claims"].split("^^")] if row["claims"] else []
        claims = [{"claim": claim, "evidence": ids.split(",")} for ids, claim in fields]
        ids = list(dict.fromkeys(pid for claim in claims for pid in claim["evidence"]))
        split_groups[row["split"]].update(passages[pid][0]["group"] for pid in ids)
        evidence = [{"id": pid, "document_id": passages[pid][0]["id"], "version": passages[pid][0]["version"],
                     "page": passages[pid][1]["page"], "section": passages[pid][1]["section"],
                     "text_sha256": sha256(passages[pid][1]["text"].encode()).hexdigest()} for pid in ids]
        for language in ("en", "vi", "mixed"):
            splits[row["split"]].append({
                "id": f"{row['split']}-{no:02}-{language}", "group": f"{row['split']}-{no:02}",
                "question": row[language], "language": language, "target_language": row["target_language"],
                "pair": f"{language}->{row['target_language']}", "domain": row["domain"],
                "category": row["category"], "difficulty": row["difficulty"], "answerable": bool(claims),
                "gold_answer": " ".join(claim["claim"] for claim in claims) or None,
                "claims": claims, "gold_evidence": evidence,
            })
        if row["split"] == "test" and row["category"] != "conflict":
            verification.extend({"id": f"gold-{no:02}-{index}", **claim, "sources": claim["evidence"],
                                 "label": "SUPPORTED", "category": row["category"]}
                                for index, claim in enumerate(claims))
    if split_groups["dev"] & split_groups["test"]:
        raise ValueError("Related document groups leaked across splits")
    manual = json.loads((DATA / "v26-verification-labels.json").read_bytes())
    for item in manual:
        for pid in item["sources"]:
            if passages[pid][0]["group"] in split_groups["dev"]:
                raise ValueError("Development source in frozen verifier evaluation")
    verification.extend(manual)
    manifest = []
    for doc in sources.values():
        selected = doc["passages"][:PASSAGE_LIMIT]
        manifest.append({key: value for key, value in doc.items() if key != "passages"} | {
            "included_passages": len(selected), "available_passages": len(doc["passages"]),
            "passage_sha256": sha256(json.dumps(selected, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
        })
    metadata = {"label_author": "Single bilingual assistant curator", "independent_review": False,
                "passage_limit_per_source": PASSAGE_LIMIT, "dev_source_groups": sorted(split_groups["dev"]),
                "test_source_groups": sorted(split_groups["test"])}
    write(DATA / "v26-manifest.json", manifest)
    write(DATA / "v26-dev.json", metadata | {"questions": splits["dev"]})
    test = DATA / "v26-test.json"
    write(test, metadata | {"questions": splits["test"], "verification": verification,
                           "manifest_sha256": sha256((DATA / "v26-manifest.json").read_bytes()).hexdigest()})
    frozen.write_text(f"{sha256(test.read_bytes()).hexdigest()}  v26-test.json\n", encoding="ascii")
    print(f"Frozen {len(splits['test'])} test and {len(splits['dev'])} development questions, {len(manifest)} sources")


if __name__ == "__main__":
    main()
