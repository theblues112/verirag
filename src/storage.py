import hashlib
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from uuid import uuid4

from src.ingestion import chunk_blocks, extract, validate
from src.query import language
from src.retrieval.ranking import Unavailable
from src.schemas import Evidence

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


class Missing(LookupError):
    pass


class CollectionStore:
    def __init__(self, path, models):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.models = models
        self.lock = RLock()
        with self.connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS collections (
                  id TEXT PRIMARY KEY, name TEXT NOT NULL, revision INTEGER DEFAULT 0,
                  manifest TEXT, vectors BLOB);
                CREATE TABLE IF NOT EXISTS documents (
                  collection TEXT NOT NULL REFERENCES collections(id), id TEXT NOT NULL,
                  hash TEXT NOT NULL, metadata TEXT NOT NULL, source BLOB NOT NULL,
                  chunks TEXT NOT NULL, PRIMARY KEY(collection,id), UNIQUE(collection,hash));
            """)

    @contextmanager
    def connection(self, write=False):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA secure_delete=ON")
        try:
            if write:
                db.execute("BEGIN IMMEDIATE")
            else:
                db.execute("BEGIN")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def create(self, name, collection_id=None):
        cid = collection_id or uuid4().hex
        with self.lock, self.connection(True) as db:
            db.execute("INSERT INTO collections(id,name) VALUES(?,?)", (cid, name))
        return {"collection_id": cid, "name": name, "revision": 0}

    def collections(self):
        with self.connection() as db:
            return [{"collection_id": row["id"], "name": row["name"], "revision": row["revision"],
                     "index_ready": bool(row["dense"])} for row in
                    db.execute("SELECT id,name,revision,vectors IS NOT NULL AS dense FROM collections ORDER BY name,id")]

    def collection(self, db, cid):
        row = db.execute("SELECT * FROM collections WHERE id=?", (cid,)).fetchone()
        if row is None:
            raise Missing("Unknown collection")
        return row

    def document(self, db, cid, did):
        row = db.execute("SELECT * FROM documents WHERE collection=? AND id=?", (cid, did)).fetchone()
        if row is None:
            raise Missing("Unknown document in collection")
        return row

    def revision(self, cid):
        with self.connection() as db:
            return self.collection(db, cid)["revision"]

    def documents(self, cid):
        with self.connection() as db:
            self.collection(db, cid)
            return [json.loads(row["metadata"]) for row in self.entries(db, cid)]

    def entries(self, db, cid):
        return db.execute("SELECT * FROM documents WHERE collection=? ORDER BY id", (cid,)).fetchall()

    def put(self, cid, filename, mime, data, document_id=None):
        return self.put_many(cid, [(filename, mime, data, document_id)])[0]

    def put_many(self, cid, items):
        with self.lock, self.connection(True) as db:
            state = self.collection(db, cid)
            results = []
            changed = False
            for filename, mime, data, document_id in items:
                validate(filename, mime, data)
                sha = digest(data)
                old = db.execute("SELECT metadata FROM documents WHERE collection=? AND hash=?",
                                 (cid, sha)).fetchone()
                if old:
                    results.append(json.loads(old["metadata"]) | {"deduplicated": True})
                    continue
                metadata, chunks = self.parse(cid, document_id or uuid4().hex, filename, mime, data, 1)
                db.execute("INSERT INTO documents VALUES (?,?,?,?,?,?)",
                           (cid, metadata["document_id"], sha, encode(metadata), data, encode(chunks)))
                results.append(metadata)
                changed = True
            revision = self.rebuild(db, cid) if changed else state["revision"]
            return [item | {"revision": revision} for item in results]

    def parse(self, cid, did, filename, mime, data, version):
        media, blocks, warnings = extract(filename, mime, data)
        tokenizer = getattr(self.models.encoder, "tokenizer", None)
        chunks = [item.model_dump() for item in chunk_blocks(blocks, did, version, tokenizer)]
        metadata = {"collection_id": cid, "document_id": did, "filename": filename.replace("\\", "/").split("/")[-1],
                    "media_type": media, "sha256": digest(data), "version": version,
                    "language": language(" ".join(item.text for item in blocks)[:12000]),
                    "ingestion_status": "partial" if warnings else "indexed", "warnings": warnings,
                    "metadata": {}}
        return metadata, chunks

    def delete(self, cid, did):
        with self.lock, self.connection(True) as db:
            self.document(db, cid, did)
            db.execute("DELETE FROM documents WHERE collection=? AND id=?", (cid, did))
            return {"revision": self.rebuild(db, cid)}

    def reindex(self, cid, did):
        with self.lock, self.connection(True) as db:
            row = self.document(db, cid, did)
            old = json.loads(row["metadata"])
            metadata, chunks = self.parse(cid, did, old["filename"], old["media_type"], row["source"], old["version"] + 1)
            db.execute("UPDATE documents SET metadata=?,chunks=? WHERE collection=? AND id=?",
                       (encode(metadata), encode(chunks), cid, did))
            return metadata | {"revision": self.rebuild(db, cid)}

    def rebuild(self, db, cid):
        rows = self.entries(db, cid)
        chunks = [chunk for row in rows for chunk in json.loads(row["chunks"])]
        previous = self.collection(db, cid)
        if chunks and previous["vectors"] is not None and self.models.encoder is None:
            raise Unavailable("A compatible embedding model is required to update this collection")
        vectors, dimension = self.models.build(chunks)
        revision = previous["revision"] + 1
        manifest = {"collection_id": cid, "revision": revision,
                    "documents": {row["id"]: row["hash"] for row in rows},
                    "model": self.models.signature, "dimension": dimension,
                    "chunking": {"size": 300, "overlap": 50, "tokenizer": self.models.signature if vectors else "unicode"},
                    "mapping_sha256": digest(encode(chunks).encode()), "index_sha256": digest(vectors) if vectors else None}
        db.execute("UPDATE collections SET revision=?,manifest=?,vectors=? WHERE id=?",
                   (revision, encode(manifest), vectors, cid))
        return revision

    def snapshot(self, cid, document_ids=None):
        with self.connection() as db:
            state = self.collection(db, cid)
            entries = self.entries(db, cid)
            if document_ids is not None and not set(document_ids) <= {row["id"] for row in entries}:
                raise Missing("Document filter contains unknown IDs")
            chunks = [chunk for row in entries for chunk in json.loads(row["chunks"])]
            manifest = json.loads(state["manifest"]) if state["manifest"] else None
            vectors = state["vectors"]
            if manifest and (manifest["mapping_sha256"] != digest(encode(chunks).encode()) or
                             manifest["index_sha256"] != (digest(vectors) if vectors else None)):
                raise ValueError("Index checksum mismatch")
            return [Evidence.model_validate(item) for item in chunks], vectors, manifest

    def source(self, cid, did, version, chunk_id=None):
        with self.connection() as db:
            row = self.document(db, cid, did)
            meta = json.loads(row["metadata"])
            if meta["version"] != version:
                raise Missing("Stale document version")
            if digest(row["source"]) != meta["sha256"]:
                raise Missing("Source checksum mismatch")
            if chunk_id is None:
                return meta, row["source"]
            for item in json.loads(row["chunks"]):
                if item["chunk_id"] == chunk_id:
                    return Evidence.model_validate(item)
            raise Missing("Unknown current evidence")
