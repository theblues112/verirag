import asyncio
import json
import os
from contextlib import asynccontextmanager
from functools import partial

import pymupdf
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.ingestion import InvalidDocument, MAX_BYTES
from src.pipeline import Pipeline
from src.retrieval.ranking import Unavailable
from src.schemas import AskRequest, SearchRequest, VerifyRequest
from src.storage import Missing, RESULTS, ROOT


class UploadLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != "/documents":
            return await self.app(scope, receive, send)
        count = 0

        async def limited():
            nonlocal count
            event = await receive()
            count += len(event.get("body", b""))
            if count > MAX_BYTES + 65536:
                raise HTTPException(413, "Upload exceeds 10 MiB")
            return event

        await self.app(scope, limited, send)


@asynccontextmanager
async def lifespan(app):
    load_dotenv()
    app.state.timeout = float(os.getenv("VERIRAG_TIMEOUT", "45"))
    app.state.capacity = asyncio.Semaphore(1)
    app.state.service = await asyncio.to_thread(
        Pipeline, os.getenv("VERIRAG_DATABASE", ROOT / "data/local/collections.sqlite3"),
        os.getenv("VERIRAG_LOAD_MODELS", "1") == "1")
    yield


app = FastAPI(title="VeriRAG", version="2.1.0", lifespan=lifespan)
app.add_middleware(UploadLimit)
FRONTEND = ROOT / "frontend"


def service():
    return app.state.service


async def compute(function, *args, mutation=False):
    async def run():
        async with app.state.capacity:
            worker = asyncio.create_task(asyncio.to_thread(partial(function, *args)))
            try:
                return await asyncio.shield(worker)
            except asyncio.CancelledError:
                await asyncio.gather(worker, return_exceptions=True)
                raise

    task = asyncio.create_task(run())
    try:
        if not mutation:
            done, _ = await asyncio.wait({task}, timeout=app.state.timeout)
            if not done:
                task.cancel()
                raise TimeoutError
        return await asyncio.shield(task)
    except Missing as error:
        raise HTTPException(404, str(error)) from error
    except InvalidDocument as error:
        raise HTTPException(422, str(error)) from error
    except Unavailable as error:
        raise HTTPException(503, str(error)) from error
    except TimeoutError as error:
        raise HTTPException(504, "Request exceeded the configured timeout") from error
    except Exception as error:
        raise HTTPException(503, "The requested operation did not complete") from error


class CollectionRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120, pattern=r"\S")


@app.get("/health")
async def health():
    active = service()
    return {"collections": await compute(active.store.collections), "readiness":
            {"embedding": active.models.encoder is not None, "reranker": active.models.reranker is not None,
             "nli": active.nli is not None, "generation": active.provider is not None and
             (active.provider_mode != "openai" or active.nli is not None), "sparse": True},
            "errors": active.models.errors | ({"nli": active.nli_error} if active.nli_error else {}),
            "generation_provider": getattr(active.provider, "name", None),
            "provider_mode": active.provider_mode, "provider_error": active.provider_error,
            "configured_model": getattr(active.provider, "model", None)}


@app.post("/collections", status_code=201)
async def create(request: CollectionRequest):
    return await compute(service().store.create, request.name.strip(), mutation=True)


@app.get("/collections")
async def collections():
    return await compute(service().store.collections)


@app.get("/documents")
async def documents(collection_id: str):
    return await compute(service().store.documents, collection_id)


@app.post("/documents", status_code=201)
async def upload(collection_id: str = Form(), file: UploadFile = File()):
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Upload exceeds 10 MiB")
    return await compute(service().store.put, collection_id, file.filename or "", file.content_type, data, mutation=True)


@app.delete("/documents/{document_id}")
async def delete(document_id: str, collection_id: str):
    return await compute(service().store.delete, collection_id, document_id, mutation=True)


@app.post("/documents/{document_id}/reindex")
async def reindex(document_id: str, collection_id: str):
    return await compute(service().store.reindex, collection_id, document_id, mutation=True)


@app.post("/search")
async def search(request: SearchRequest):
    return await compute(service().search, request)


@app.post("/compare")
async def compare(request: SearchRequest):
    return await compute(service().search, request, True)


@app.post("/ask")
async def ask(request: AskRequest):
    return await compute(service().ask, request)


@app.post("/verify")
async def verify(request: VerifyRequest):
    return await compute(service().verify, request)


@app.get("/documents/{document_id}/source")
async def source(document_id: str, collection_id: str, version: int, chunk_id: str):
    item = await compute(service().store.source, collection_id, document_id, version, chunk_id)
    return item.model_dump()


@app.get("/documents/{document_id}/pages/{page}")
async def pdf_page(document_id: str, page: int, collection_id: str, version: int):
    def render():
        meta, data = service().store.source(collection_id, document_id, version)
        if meta["media_type"] != "application/pdf" or page < 1:
            raise Missing("Unknown PDF page")
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            if page > len(pdf):
                raise Missing("Unknown PDF page")
            return pdf[page - 1].get_pixmap(matrix=pymupdf.Matrix(1.4, 1.4), alpha=False).tobytes("png")

    return Response(await compute(render), media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/evaluation/results")
def evaluation():
    path = RESULTS / "v2.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"status": "no_run"}


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(FRONTEND / "index.html")


app.mount("/assets", StaticFiles(directory=FRONTEND), name="assets")
