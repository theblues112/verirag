import asyncio
import os
from contextlib import asynccontextmanager
from functools import partial

import pymupdf
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Path
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from examples.curriculum.pipeline import Pipeline
from examples.curriculum.retrieval import Unavailable
from examples.curriculum.schemas import MODES, AskRequest, SearchRequest, VerifyRequest
from examples.curriculum.storage import RAW, RESULTS, ROOT, read, sha256


@asynccontextmanager
async def lifespan(app):
    load_dotenv()
    app.state.pipeline = None
    app.state.error = None
    app.state.pdf_available = False
    app.state.timeout = float(os.getenv("VERIRAG_TIMEOUT", "45"))
    app.state.capacity = asyncio.Semaphore(1)
    try:
        app.state.pipeline = await asyncio.to_thread(
            Pipeline, load_models=os.getenv("VERIRAG_LOAD_MODELS", "1") == "1")
        app.state.pdf_available = RAW.is_file() and sha256(RAW) == app.state.pipeline.manifest["pdf_sha256"]
    except Exception as error:
        app.state.error = f"{type(error).__name__}: {error}"
    yield


app = FastAPI(title="VeriRAG", version="1.0.0", lifespan=lifespan)
FRONTEND = ROOT / "frontend"


def pipeline():
    if app.state.pipeline is None:
        raise HTTPException(503, "Curriculum corpus unavailable. Run ingestion first.")
    return app.state.pipeline


async def compute(function, *args):
    async def run():
        async with app.state.capacity:
            job = asyncio.create_task(asyncio.to_thread(partial(function, *args)))
            try:
                return await asyncio.shield(job)
            except asyncio.CancelledError:
                # Let a timed-out worker finish before admitting more model work.
                try:
                    await job
                except Exception:
                    pass
                raise

    job = asyncio.create_task(run())
    try:
        done, _ = await asyncio.wait({job}, timeout=app.state.timeout)
        if not done:
            job.cancel()
            raise TimeoutError
        return job.result()
    except Unavailable as error:
        raise HTTPException(503, str(error)) from error
    except TimeoutError as error:
        raise HTTPException(504, "Request exceeded the configured timeout") from error
    except Exception as error:
        raise HTTPException(503, "The requested operation did not complete") from error


@app.get("/health")
def health():
    service = app.state.pipeline
    ready = {"corpus": service is not None, "sparse": bool(service),
             "dense": bool(service and service.retriever.index),
             "reranker": bool(service and service.retriever.reranker),
             "nli": bool(service and service.verifier.nli), "llm": bool(service and service.provider),
             "source_pdf": app.state.pdf_available}
    return {"status": "ready" if all(ready.values()) else "degraded",
            "corpus_version": service.manifest["version"] if service else None,
            "generation_provider": service.provider.name if service and service.provider else None,
            "readiness": ready, "index_status": "ready" if ready["dense"] else "unavailable"}


@app.get("/documents")
def documents():
    manifest = pipeline().manifest
    fields = ("document_id", "title", "version", "cohort", "ay", "program_code", "decision", "pages", "pdf_sha256")
    return [{key: manifest[key] for key in fields}]


@app.post("/search")
async def search(request: SearchRequest):
    return await compute(pipeline().retriever.search, request.question, request.mode, request.top_k)


class CompareRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1200, pattern=r"\S")


@app.post("/compare")
async def compare(request: CompareRequest):
    searcher = pipeline().retriever

    def compare_modes():
        outputs = {}
        for mode in MODES:
            try:
                outputs[mode] = searcher.search(request.question, mode)
            except Unavailable as error:
                outputs[mode] = {"error": str(error)}
        return outputs

    return await compute(compare_modes)


@app.post("/ask")
async def ask(request: AskRequest):
    return await compute(pipeline().ask, request.question, request.language, request.mode, request.top_k)


@app.post("/verify")
async def verify(request: VerifyRequest):
    return await compute(pipeline().independent_verify, request.claim, request.evidence_ids)


@app.get("/documents/{document_id}/pages/{page}")
async def source_page(document_id: str, page: int = Path(ge=1)):
    manifest = pipeline().manifest
    if document_id != manifest["document_id"] or page > manifest["pages"]:
        raise HTTPException(404, "Source page not found")
    if not app.state.pdf_available:
        raise HTTPException(503, "The indexed curriculum PDF is unavailable locally")

    def render():
        with pymupdf.open(RAW) as pdf:
            return pdf[page - 1].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), alpha=False).tobytes("png")

    return Response(await compute(render), media_type="image/png", headers={"Cache-Control": "private"})


@app.get("/evaluation/results")
def evaluation():
    path = RESULTS / "latest.json"
    return read(path) if path.is_file() else {"status": "no_run", "runs": []}


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(FRONTEND / "index.html")


app.mount("/assets", StaticFiles(directory=FRONTEND), name="assets")
