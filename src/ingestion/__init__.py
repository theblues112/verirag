import io
import re
import zipfile
from bisect import bisect_left, bisect_right
from pathlib import PurePath

import pymupdf
from docx import Document
from docx.table import Table
from lxml.etree import XMLSyntaxError

from src.query import language, normalize
from src.schemas import Block, Evidence

MAX_BYTES = 10 * 1024 * 1024
MAX_TEXT = 2_000_000


class InvalidDocument(ValueError):
    pass


def block(raw, kind, locator, section=None):
    return Block(text=normalize(raw), raw_text=raw, content_type=kind, language=language(raw),
                 source_locator=locator, section=section)


def pdf_blocks(data):
    warnings = []
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        if pdf.needs_pass:
            raise InvalidDocument("Encrypted PDF")
        if len(pdf) > 500:
            raise InvalidDocument("PDF exceeds 500 pages")
        blocks = []
        for n, page in enumerate(pdf, 1):
            entries = [item for item in page.get_text("blocks", sort=True) if item[6] == 0 and item[4].strip()]
            if not entries:
                warnings.append(f"Page {n} contains no extractable text")
            page_blocks, rectangles = [], []
            if entries and page.get_drawings():
                try:
                    for table in page.find_tables().tables:
                        rows = table.extract()
                        if len(rows) < 2 or not rows[0]:
                            continue
                        rectangles.append(pymupdf.Rect(table.bbox))
                        headers = [value or "" for value in rows[0]]
                        for i, (row, cells) in enumerate(zip(table.rows, rows)):
                            values = [value or "" for value in cells]
                            raw = " | ".join(values)
                            item = block(raw, "table_row", {"kind": "pdf", "page": n, "bbox": list(row.bbox)})
                            if i:
                                item.text = normalize(" | ".join(f"{key}: {value}" for key, value in zip(headers, values)))
                            page_blocks.append(item)
                except (ValueError, RuntimeError, IndexError):
                    page_blocks, rectangles = [], []
                    warnings.append(f"Page {n} table structure was unavailable")
            page_blocks.extend(block(item[4], "paragraph", {"kind": "pdf", "page": n, "bbox": list(item[:4])})
                               for item in entries if not any(pymupdf.Rect(item[:4]) in box for box in rectangles))
            blocks.extend(sorted(page_blocks, key=lambda item: (item.source_locator["bbox"][1],
                                                                 item.source_locator["bbox"][0])))
        return blocks, warnings


def docx_blocks(data):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = archive.infolist()
        if len(names) > 5000 or sum(item.file_size for item in names) > 65 * 1024 * 1024:
            raise InvalidDocument("DOCX expansion limit exceeded")
        if "word/document.xml" not in archive.namelist():
            raise InvalidDocument("Invalid DOCX package")
    document = Document(io.BytesIO(data))
    section = None
    result = []
    for n, item in enumerate(document.iter_inner_content(), 1):
        locator = {"kind": "docx", "block": n}
        if isinstance(item, Table):
            header = [cell.text for cell in item.rows[0].cells] if item.rows else []
            for row, data_row in enumerate(item.rows, 1):
                cells = [cell.text for cell in data_row.cells]
                raw = " | ".join(cells)
                entry = block(raw, "table_row", {**locator, "row": row, "cells": list(range(1, len(cells) + 1))}, section)
                if row > 1:
                    entry.text = normalize(" | ".join(f"{key}: {value}" for key, value in zip(header, cells)))
                result.append(entry)
        else:
            heading = item.style is not None and item.style.name.startswith(("Heading", "Title"))
            if heading:
                section = item.text
            result.append(block(item.text, "heading" if heading else "paragraph",
                                {**locator, "paragraph": n}, section))
    warnings = ["Embedded visuals excluded"] if document.inline_shapes else []
    return result, warnings


def text_blocks(data, markdown=False):
    text = data.decode("utf-8-sig")
    if "\x00" in text or any(ord(char) < 32 and char not in "\r\n\t" for char in text):
        raise InvalidDocument("File contains binary control characters")
    lines = text.splitlines()
    result, start, section = [], 0, None
    for i, line in enumerate([*lines, "" ]):
        heading = markdown and re.match(r"^#{1,6}\s+", line)
        if not line.strip() or heading:
            if i > start:
                result.append(block("\n".join(lines[start:i]), "paragraph",
                                    {"kind": "lines", "start": start + 1, "end": i}, section))
            if heading:
                section = line[heading.end():]
                result.append(block(line, "heading", {"kind": "lines", "start": i + 1, "end": i + 1}, section))
            start = i + 1
    return result, []


FORMATS = {
    ".pdf": ("application/pdf", pdf_blocks),
    ".docx": ("application/vnd.openxmlformats-officedocument.wordprocessingml.document", docx_blocks),
    ".txt": ("text/plain", text_blocks),
    ".md": ("text/markdown", lambda data: text_blocks(data, True)),
    ".markdown": ("text/markdown", lambda data: text_blocks(data, True)),
}


def validate(filename, mime, data):
    suffix = PurePath(filename).suffix.casefold()
    if suffix not in FORMATS or not data or len(data) > MAX_BYTES:
        raise InvalidDocument("Unsupported file format, empty upload, or size above 10 MiB")
    expected, loader = FORMATS[suffix]
    allowed = {expected, "application/octet-stream", None, ""}
    if suffix in {".md", ".markdown"}:
        allowed.add("text/plain")
    if (mime not in allowed or (suffix == ".pdf" and not data.startswith(b"%PDF-")) or
            (suffix in {".txt", ".md", ".markdown"} and data.startswith((b"%PDF-", b"PK\x03\x04")))):
        raise InvalidDocument("File type does not match its extension")
    return expected, loader


def extract(filename, mime, data):
    expected, loader = validate(filename, mime, data)
    try:
        blocks, warnings = loader(data)
    except InvalidDocument:
        raise
    except (ValueError, RuntimeError, KeyError, OSError, zipfile.BadZipFile, XMLSyntaxError) as error:
        raise InvalidDocument("Malformed or unsupported document") from error
    blocks = [item for item in blocks if item.raw_text.strip()]
    if not blocks or sum(len(item.raw_text) for item in blocks) > MAX_TEXT:
        raise InvalidDocument("No extractable text or extracted text exceeds limit")
    return expected, blocks, warnings


def chunk_blocks(blocks, document_id, version, tokenizer=None):
    for number, entry in enumerate(blocks, 1):
        if tokenizer is not None:
            offsets = tokenizer(entry.text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        else:
            offsets = [match.span() for match in re.finditer(r"\w+|[^\w\s]", entry.text)]
        stem = f"{document_id}:{version}:{number}"
        if len(offsets) <= 300:
            yield Evidence(**entry.model_dump(), chunk_id=stem, document_id=document_id, document_version=version)
            continue
        # Map the normalized window to the original whitespace-delimited words.
        # Keep the locator at the structural block and record the narrower span.
        words = list(re.finditer(r"\S+", entry.raw_text))
        normalized_words = list(re.finditer(r"\S+", normalize(entry.raw_text)))
        word_starts = [word.start() for word in normalized_words]
        word_ends = [word.end() for word in normalized_words]
        if entry.text != normalize(entry.raw_text):
            entry = entry.model_copy(update={"text": normalize(entry.raw_text)})
            offsets = (tokenizer(entry.text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
                       if tokenizer is not None else [match.span() for match in re.finditer(r"\w+|[^\w\s]", entry.text)])
        for start in range(0, len(offsets), 250):
            end = min(start + 300, len(offsets))
            left, right = offsets[start][0], offsets[end-1][1]
            first_word, after_last_word = bisect_right(word_ends, left), bisect_left(word_starts, right)
            if first_word >= after_last_word:
                continue
            raw_start, raw_end = words[first_word].start(), words[after_last_word - 1].end()
            locator = entry.source_locator | {"char_start": raw_start, "char_end": raw_end}
            text = entry.text[left:right]
            yield Evidence(**(entry.model_dump() | {"text": text,
                             "raw_text": entry.raw_text[raw_start:raw_end], "source_locator": locator,
                             "language": language(text)}), chunk_id=f"{stem}:{start}",
                           document_id=document_id, document_version=version, parent_id=stem)
            if end == len(offsets):
                break
