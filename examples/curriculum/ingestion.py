import re
from collections import defaultdict

import pdfplumber
import pymupdf

from examples.curriculum.query import CODE
from examples.curriculum.schemas import Evidence, Observation, Scope, SourceRef
from examples.curriculum.storage import dump, sha256, write_rows

DOCUMENT_ID = "bscs_2024_v1"
COURSE_HEADING = re.compile(r"^([A-Z]{3,4}\d{4}[A-Z]?(?:[/+][\w/]+)*)\s+(.+)")
NUMBER = re.compile(r"^(\d+(?:\.\d+)?)\s*(hrs?|hours?|credits?)?$", re.I)
SEMESTER = re.compile(r"(?:Year\s+\d\s+(?:Fall|Spring)|Summer\s+\d)", re.I)


def clean(text):
    return " ".join((text or "").split())


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.casefold()).strip("_")


def page_lines(page):
    for block in page.get_text("dict", sort=True)["blocks"]:
        for line in block.get("lines", []):
            spans = line["spans"]
            text = "".join(span["text"] for span in spans).strip()
            if text and not (text == str(page.number + 1) and
                             (line["bbox"][1] < 70 or line["bbox"][3] > page.rect.height - 60)):
                yield text, tuple(line["bbox"]), "Bold" in spans[0]["font"]


def ref(page, bbox):
    return SourceRef(page=page, bbox=bbox)


def number(text):
    match = NUMBER.fullmatch(clean(text))
    if match:
        value, unit = match.groups()
        return float(value) if "." in value else int(value), "hours" if (unit or "").lower().startswith("h") else "credits"


def token_windows(text, tokenizer, size, overlap):
    if tokenizer is None:
        offsets = [match.span() for match in re.finditer(r"\w+|[^\w\s]", text)]
    else:
        offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    for start in range(0, len(offsets), size - overlap):
        end = min(start + size, len(offsets))
        yield text[offsets[start][0]:offsets[end - 1][1]]
        if end == len(offsets):
            break


def extract(pdf, output, tokenizer=None, tokenizer_id=None):
    chunks, baseline, facts, pages = [], [], [], []
    ids = set()

    def add(label, kind, section, raw, refs, entities=(), text=None, target=None, parent=None):
        first, last = refs[0].page, refs[-1].page
        stem = f"p{first:03}_{slug(label)}"
        cid = stem
        suffix = 2
        while cid in ids:
            cid = f"{stem}_{suffix}"
            suffix += 1
        ids.add(cid)
        chunk = Evidence(chunk_id=cid, document_id=DOCUMENT_ID, page_start=first, page_end=last,
                         section=section, type=kind, entities=list(dict.fromkeys(entities)),
                         text=text or raw, raw_text=raw, source_refs=refs, parent_id=parent)
        (chunks if target is None else target).append(chunk)
        return chunk

    def fact(chunk, entity, attribute, raw, value, unit=None, track=None, conditions=None):
        facts.append(Observation(fact_id=f"{chunk.chunk_id}_{slug(entity)}_{attribute}",
                                 entity=entity, attribute=attribute, raw_value=raw, value=value,
                                 unit=unit, scope=Scope(track=track, conditions=conditions or []),
                                 evidence_id=chunk.chunk_id, source_page=chunk.page_start))

    def quantity(chunk, entity, attribute, raw, track=None):
        parsed = number(raw)
        if parsed:
            value, unit = parsed
            fact(chunk, entity, attribute if unit == "credits" else "required_hours",
                 raw, value, unit, track)

    with pymupdf.open(pdf) as doc, pdfplumber.open(pdf) as tables:
        if len(doc) != 37 or not all(re.search(pattern, doc[0].get_text()) for pattern in
                                    (r"7480101", r"477/2024", r"2024\s*[-–]\s*2028")):
            raise ValueError("Expected the 37-page VinUniversity BSCS Cohort 2024–2028 framework")
        description = []
        category = ""

        def close_description():
            if not description:
                return
            head = COURSE_HEADING.match(description[0][0])
            raw = "\n".join(item[0] for item in description)
            refs = [item[1] for item in description]
            code, name = head.groups()
            entity = code.split("/")[0]
            record = add(f"description_{code}", "course_description", "4", raw, refs, [entity, name])
            if len(list(token_windows(raw, tokenizer, 400, 0))) > 1:
                chunks.pop()
                for idx, window in enumerate(token_windows(raw, tokenizer, 320, 50), 1):
                    add(f"description_{code}_{idx}", "course_description", "4", window, refs,
                        [entity, name], text=f"{code} {name}\n{window}", parent=record.chunk_id)
                # Keep the heading and prerequisite evidence available as the parent.
                chunks.append(record)
            for line, source, _ in description[1:6]:
                if re.fullmatch(r"\d+ credits?", line, re.I):
                    quantity(record, entity, "total_credits", line)
                    break
            for index, (line, source, _) in enumerate(description):
                match = re.match(r"Pre[- ]?requisites?\s*:\s*(.*)", line, re.I)
                if match:
                    value = match[1]
                    for following, location, bold in description[index + 1:]:
                        same_paragraph = location.page == source.page and -2 <= location.bbox[1] - source.bbox[3] <= 4
                        if bold or not (same_paragraph or value.endswith((",", ";")) or not value):
                            break
                        value = clean(value + " " + following)
                        source = location
                    if value:
                        normalized = "None" if value.casefold() in {"n/a", "na", "none"} else value
                        fact(record, entity, "prerequisites", value, normalized)
                    break
            conflict_entity = {"HASS1010": "HASS1010", "HASS1020": "HASS1020"}.get(code)
            if conflict_entity:
                name_only = name.split(" (", 1)[0]
                fact(record, conflict_entity, "course_name", name, name_only)
            if name.startswith("Software Construction"):
                fact(record, "Software Construction", "course_code", code, code)
            if name.startswith("OASIS"):
                fact(record, "OASIS", "course_code", code, code)
            description.clear()

        for page in doc:
            n = page.number + 1
            lines = list(page_lines(page))
            raw = page.get_text()
            pages.append({"page": n, "raw_text": raw, "width": page.rect.width,
                          "height": page.rect.height, "excluded_from_retrieval": n == 11,
                          "lines": [{"text": text, "bbox": bbox} for text, bbox, _ in lines]})
            if n == 11:
                continue
            text = "\n".join(line[0] for line in lines)
            for index, window in enumerate(token_windows(text, tokenizer, 300, 50), 1):
                add(f"baseline_{index}", "fixed_window", "baseline", window,
                    [ref(n, tuple(page.rect))], CODE.findall(window), target=baseline)
            page_tables = tables.pages[n - 1].find_tables() if n in {6, 7, 8, 9, 10, 12, 13} else []
            if n in {6, 7, 8, 9, 10, 12, 13} and not page_tables:
                raise ValueError(f"Required table missing on page {n}")
            for table in page_tables:
                raw_rows = table.extract()
                if n >= 12:
                    track = "Main" if n == 12 else "Pathway"
                    items, raw_items, boxes, semester = [], [], [], None
                    headers = [clean(value) for value in raw_rows[0][2:]]
                    for cells, row in zip(raw_rows[1:], table.rows[1:]):
                        cells = [clean(cell) for cell in cells]
                        if SEMESTER.fullmatch(cells[0]):
                            semester = cells[0]
                            items, raw_items, boxes = [], [], []
                        if not semester:
                            continue
                        boxes.append(ref(n, row.bbox))
                        raw_items.append(" | ".join(cells))
                        values = ", ".join(f"{key}: {value}" for key, value in zip(headers, cells[2:]) if value)
                        if not values and not cells[1]:
                            continue
                        if "total semester credits" in " ".join(cells[:2]).casefold():
                            value = next((cell for cell in cells[2:] if number(cell)), "")
                            items.append(f"Total semester credits: {value or values}")
                            entity = f"{track} Track {semester}"
                            record = add(entity, "semester", "3.3", "\n".join(raw_items), boxes,
                                         [entity], f"{entity}\n" + "\n".join(items))
                            quantity(record, entity, "total_credits", value, track)
                            semester = None
                        elif cells[1]:
                            items.append(f"{cells[1]} {values}".strip())
                    continue
                for row_idx, (cells, row) in enumerate(zip(raw_rows, table.rows)):
                    cells = [clean(cell) for cell in cells]
                    if row_idx < (1 if n == 6 else 2):
                        continue
                    visible = [cell for cell in cells if cell]
                    if not visible:
                        continue
                    raw_row = " | ".join(cells)
                    refs = [ref(n, row.bbox)]
                    if n == 6:
                        _, name, total, distribution = cells
                        entity = "Graduation" if name == "TOTAL" else name
                        normalized = f"{name}. Number of credits or hours: {total}. Distribution: {distribution}."
                        record = add(name, "credit_distribution", "3.1", raw_row, refs, [entity], normalized)
                        quantity(record, entity, "total_credits", total)
                        if name == "TOTAL" and re.fullmatch(r"120\s*\(135\)\*", total):
                            fact(record, "Graduation", "total_credits", total, 120, "credits",
                                 conditions=["single major"])
                        continue
                    if len(cells) == 16 and CODE.match(cells[3]):
                        _, code, name, total, theory, practice = (cells[i] for i in (0, 3, 5, 7, 10, 13))
                    elif len(cells) == 6:
                        _, code, name, total, theory, practice = cells
                    else:
                        code, name, total, theory, practice = "", "", "", "", ""
                    match = CODE.match(code)
                    if match:
                        entity = match[0]
                        normalized = ". ".join(filter(None, [f"{code} {name}", category,
                            f"Total {number(total)[1]}: {number(total)[0]}" if number(total) else f"Total: {total}" if total else "",
                            f"Theory credits: {theory}" if theory else "",
                            f"Practice credits: {practice}" if practice else ""])) + "."
                        record = add(entity, "course_table_row", "3.2", raw_row, refs, [entity, name], normalized)
                        quantity(record, code.replace(" ", ""), "total_credits", total)
                        quantity(record, entity, "theory_credits", theory)
                        quantity(record, entity, "practice_credits", practice)
                        if entity in {"HASS1010", "HASS1020"}:
                            fact(record, entity, "course_name", name, name.split(" (", 1)[0])
                        if name.startswith(("Software Construction", "OASIS")):
                            key = "OASIS" if name.startswith("OASIS") else "Software Construction"
                            fact(record, key, "course_code", code, code.replace(" ", ""))
                    else:
                        category = next((value for value in visible if re.search(r"[a-z]{3}", value, re.I)), "")
                        if category:
                            label = next((value for value in reversed(visible) if number(value)), "")
                            record = add(f"category_{category}", "course_category", "3.2", raw_row, refs,
                                         [category], " ".join(visible))
                            quantity(record, category, "total_credits", label)
            if n >= 14:
                for line, bbox, bold in lines:
                    if bold and COURSE_HEADING.match(line):
                        close_description()
                    if description or (bold and COURSE_HEADING.match(line)):
                        description.append((line, ref(n, bbox), bold))
                    else:
                        add(f"line_{len(chunks)}", "policy_clause", "4", line, [ref(n, bbox)])
            else:
                # Preserve text outside table rectangles, including numbered footnotes.
                paragraphs = []
                for line, bbox, _ in lines:
                    if any(table.bbox[0] - 2 <= bbox[0] <= table.bbox[2] and
                           table.bbox[1] <= (bbox[1] + bbox[3]) / 2 <= table.bbox[3]
                           for table in page_tables):
                        continue
                    if not paragraphs or bbox[1] - paragraphs[-1][-1][1][3] > 5 or re.match(r"^(\[\d+\]|\*)", line):
                        paragraphs.append([])
                    paragraphs[-1].append((line, bbox))
                for index, paragraph in enumerate(paragraphs, 1):
                    raw = "\n".join(line for line, _ in paragraph)
                    add(f"clause_{index}", "policy_clause", f"page {n}", raw,
                        [ref(n, bbox) for _, bbox in paragraph], CODE.findall(raw))
        close_description()

    from examples.curriculum.verification import conflict_index

    files = {"pages.jsonl": pages,
             "chunks.jsonl": [chunk.model_dump() for chunk in chunks],
             "baseline.jsonl": [chunk.model_dump() for chunk in baseline],
             "facts.jsonl": [fact.model_dump() for fact in facts]}
    for name, records in files.items():
        write_rows(output / name, records)
        dump(output / "conflicts.json", conflict_index(facts))
    manifest = {"document_id": DOCUMENT_ID, "title": "VinUniversity BSCS Curriculum Framework",
                "program_code": "7480101", "decision": "477/2024/QĐ-VUNI", "version": "1.0",
                "cohort": "2024-2028", "ay": "2024-2025", "pages": 37, "pdf_sha256": sha256(pdf),
                "extraction": {"excluded_pages": [11], "tokenizer": tokenizer_id or "regex approximation",
                               "window": 300, "overlap": 50, "description_window": 320,
                               "pymupdf": pymupdf.__version__, "pdfplumber": pdfplumber.__version__},
                "files": {name: sha256(output / name) for name in (*files, "conflicts.json")},
                "counts": {"chunks": len(chunks), "baseline": len(baseline), "facts": len(facts)}}
    dump(output / "manifest.json", manifest)
    return manifest
