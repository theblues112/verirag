"""Fetch public sources into the ignored cache and extract numbered passages."""
import csv
import json
import re
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

import pymupdf
from bs4 import BeautifulSoup

ROOT = Path("results/v26-source-cache")


def extract(data, pages):
    if pages == "html":
        soup = BeautifulSoup(data, "html.parser")
        root = soup.select_one("#mw-content-text, article, main, div.body") or soup.body
        if root is None:
            raise ValueError("No HTML content")
        section = ""
        for node in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "tr"]):
            if node.find_parent(["nav", "header", "footer"]):
                continue
            if node.name.startswith("h"):
                section = node.get_text(" ", strip=True)
            elif node.find_parent(["li", "tr"]) is None:
                yield None, section, node.get_text(" ", strip=True)
        return
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        for part in pages.split(","):
            ends = [int(value) for value in part.split("-")]
            for page in range(ends[0], ends[-1] + 1):
                if page > len(pdf):
                    continue
                for block in pdf[page - 1].get_text("blocks", sort=True):
                    if block[6] == 0:
                        yield page, f"Source PDF page {page}", block[4]


def collect(source):
    path = ROOT / (source["id"] + (".html" if source["pages"] == "html" else ".pdf"))
    result = dict(source)
    try:
        if not path.exists():
            request = Request(source["url"], headers={"User-Agent": "VeriRAG research benchmark/2.6 (public source collection)"})
            with urlopen(request, timeout=35) as response:
                result["resolved_url"] = response.url
                result["last_modified"] = response.headers.get("Last-Modified")
                data = response.read(80_000_001)
            if len(data) > 80_000_000:
                raise ValueError("Source exceeded collection cap")
            if path.suffix == ".pdf" and not data.startswith(b"%PDF-"):
                raise ValueError("URL did not return PDF bytes")
            path.write_bytes(data)
        data = path.read_bytes()
        result["source_sha256"] = sha256(data).hexdigest()
        passages = []
        for page, section, value in extract(data, source["pages"]):
            text = re.sub(r"\s+", " ", value).strip()
            if len(text) >= 22:
                passages.append({"id": f"{source['id']}:{len(passages) + 1:03}", "page": page,
                                 "section": section, "text": text})
        if not passages:
            raise ValueError("No machine-readable passages")
        result["passages"] = passages
    except (OSError, ValueError, RuntimeError) as error:
        result["error"] = str(error)
    print(source["id"], len(result.get("passages", [])), result.get("error", ""), flush=True)
    return result


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    with Path("data/benchmarks/v26-sources.tsv").open(encoding="utf-8", newline="") as stream:
        sources = list(csv.DictReader(stream, delimiter="\t"))
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(collect, sources))
    (ROOT / "passages.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
