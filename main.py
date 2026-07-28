"""RAG app: upload documents, then ask questions grounded in their content.

Local dev:   uvicorn main:app --reload
Production:  uvicorn main:app --host 0.0.0.0 --port 8000  (run via Docker, see Dockerfile)
"""
import json
import logging
import os
import shutil
import time
import uuid

import anthropic
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from slowapi.errors import RateLimitExceeded

from rag.chunking import SUPPORTED_EXTENSIONS, chunk_text, extract_text
from rag.image_gen import edit_image, generate_image, generate_video
from rag.llm import generate_answer, generate_web_answer, stream_answer, stream_web_answer
from rag.logging_config import configure_logging, logger
from rag.security import RATE_LIMIT, limiter, require_api_key
from rag.vectorstore import VectorStore

load_dotenv()
configure_logging()

# --- Configuration ---
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
TOP_K = int(os.getenv("TOP_K", "5"))
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "./data/uploads")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "20"))
HF_API_TOKEN = os.getenv("HF_API_TOKEN")  # required for /generate-image and /edit-image
HF_IMAGE_MODEL = os.getenv("HF_IMAGE_MODEL", "black-forest-labs/FLUX.1-schnell")
HF_EDIT_MODEL = os.getenv("HF_EDIT_MODEL", "timbrooks/instruct-pix2pix")
HF_VIDEO_MODEL = os.getenv("HF_VIDEO_MODEL", "Wan-AI/Wan2.2-I2V-A14B")
GENERATED_DIR = os.getenv("GENERATED_DIR", "./data/generated")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(GENERATED_DIR, exist_ok=True)

app = FastAPI(title="RAG App", description="Ask questions about your uploaded documents.")
app.state.limiter = limiter
app.mount("/generated", StaticFiles(directory=GENERATED_DIR), name="generated")


@app.exception_handler(RateLimitExceeded)
def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(status_code=429, content={"detail": "Too many requests. Please slow down."})


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Give every request a short id and log its outcome + timing."""
    req_id = uuid.uuid4().hex[:8]
    start = time.time()
    response = await call_next(request)
    duration_ms = round((time.time() - start) * 1000, 1)
    logger.info(
        f"[{req_id}] {request.method} {request.url.path} "
        f"-> {response.status_code} ({duration_ms}ms)"
    )
    return response


# Initialized once at startup, reused across requests
logger.info("Loading embedding model and vector store...")
vector_store = VectorStore(persist_dir=CHROMA_DIR, embedding_model=EMBEDDING_MODEL)
claude_client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
logger.info(f"Ready. {vector_store.document_count()} chunks already indexed.")


class QueryRequest(BaseModel):
    question: str
    top_k: int | None = None
    mode: str = "documents"  # "documents" or "web"


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    mode: str = "documents"


class DeleteRequest(BaseModel):
    filename: str


class ImageRequest(BaseModel):
    prompt: str

@app.get("/")
def serve_ui():
    return FileResponse(os.path.join(os.path.dirname(__file__), "static", "index.html"))


@app.get("/api/status")
def health_check():
    return {
        "status": "ok",
        "documents_indexed": vector_store.document_count(),
        "sources": vector_store.list_sources(),
    }


@app.post("/upload")
@limiter.limit(RATE_LIMIT)
async def upload_document(
    request: Request, file: UploadFile = File(...), _auth=Depends(require_api_key)
):
    """Upload a document: extract text, chunk it, embed it, and store it in the vector DB.

    Supported types: PDF, DOCX, PPTX, TXT, MD, CSV, XLSX.
    """
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    # Enforce a max upload size while streaming to disk, instead of trusting
    # Content-Length (which a client can lie about) or reading the whole
    # file into memory first.
    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    save_path = os.path.join(UPLOAD_DIR, file.filename)
    written = 0
    try:
        with open(save_path, "wb") as f:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds the {MAX_UPLOAD_MB}MB limit.",
                    )
                f.write(chunk)
    except HTTPException:
        if os.path.exists(save_path):
            os.remove(save_path)
        raise

    try:
        pages = extract_text(save_path)
    except Exception as e:
        logger.warning(f"Extraction failed for {file.filename}: {e}")
        raise HTTPException(status_code=422, detail=f"Failed to extract text: {e}")

    if not pages:
        raise HTTPException(
            status_code=422,
            detail="No extractable text found (the file may be empty, scanned/image-only, etc.).",
        )

    chunks = chunk_text(
        pages, source=file.filename, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    added = vector_store.add_chunks(chunks)
    logger.info(f"Indexed '{file.filename}': {len(pages)} pages -> {added} chunks")

    return {
        "filename": file.filename,
        "pages_extracted": len(pages),
        "chunks_added": added,
    }


@app.delete("/documents")
@limiter.limit(RATE_LIMIT)
def delete_document(request: Request, body: DeleteRequest, _auth=Depends(require_api_key)):
    """Remove a document's chunks from the vector store, plus its uploaded
    file from disk if it's still there.
    """
    deleted = vector_store.delete_source(body.filename)
    if deleted == 0:
        raise HTTPException(
            status_code=404, detail=f"No document named '{body.filename}' found."
        )

    file_path = os.path.join(UPLOAD_DIR, body.filename)
    if os.path.exists(file_path):
        try:
            os.remove(file_path)
        except OSError as e:
            logger.warning(f"Could not remove uploaded file {file_path}: {e}")

    logger.info(f"Deleted '{body.filename}': {deleted} chunks removed")
    return {"filename": body.filename, "chunks_deleted": deleted}


@app.post("/query", response_model=QueryResponse)
@limiter.limit(RATE_LIMIT)
def query(request: Request, body: QueryRequest, _auth=Depends(require_api_key)):
    """Ask a question. mode='documents' (default) retrieves from your uploaded
    documents. mode='web' searches the live web via Claude's web search tool.
    """
    if body.mode == "web":
        try:
            result = generate_web_answer(claude_client, CLAUDE_MODEL, body.question)
        except anthropic.APIError as e:
            logger.error(f"Claude web search error: {e}")
            raise HTTPException(status_code=502, detail="The AI service is temporarily unavailable.")
        return QueryResponse(answer=result["answer"], sources=result["sources"], mode="web")

    # --- existing document-search behavior, unchanged ---
    if vector_store.document_count() == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents indexed yet. Upload a document via /upload first.",
        )

    top_k = body.top_k or TOP_K
    chunks = vector_store.query(body.question, top_k=top_k)

    try:
        answer = generate_answer(claude_client, CLAUDE_MODEL, body.question, chunks)
    except anthropic.APIError as e:
        logger.error(f"Claude API error: {e}")
        raise HTTPException(status_code=502, detail="The AI service is temporarily unavailable.")

    sources = [
        {
            "source": c["metadata"].get("source"),
            "page": c["metadata"].get("page"),
            "relevance_distance": round(c["distance"], 4),
        }
        for c in chunks
    ]
    return QueryResponse(answer=answer, sources=sources, mode="documents")


@app.post("/query/stream")
@limiter.limit(RATE_LIMIT)
def query_stream(request: Request, body: QueryRequest, _auth=Depends(require_api_key)):
    """Same as /query, but streams the answer as it's generated instead of
    waiting for the full response. Emits newline-delimited JSON events:

        {"type": "sources", "sources": [...]}   (documents mode: sent first;
                                                   web mode: sent last, once
                                                   citations are resolved)
        {"type": "delta", "text": "..."}         (one or more, as text streams in)
        {"type": "done"}
        {"type": "error", "detail": "..."}       (on failure, ends the stream)
    """
    if body.mode == "web":
        def event_gen():
            try:
                for event in stream_web_answer(claude_client, CLAUDE_MODEL, body.question):
                    yield json.dumps(event) + "\n"
            except anthropic.APIError as e:
                logger.error(f"Claude web search stream error: {e}")
                yield json.dumps(
                    {"type": "error", "detail": "The AI service is temporarily unavailable."}
                ) + "\n"

        return StreamingResponse(event_gen(), media_type="application/x-ndjson")

    # --- documents mode ---
    if vector_store.document_count() == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents indexed yet. Upload a document via /upload first.",
        )

    top_k = body.top_k or TOP_K
    chunks = vector_store.query(body.question, top_k=top_k)
    sources = [
        {
            "source": c["metadata"].get("source"),
            "page": c["metadata"].get("page"),
            "relevance_distance": round(c["distance"], 4),
        }
        for c in chunks
    ]

    def event_gen():
        yield json.dumps({"type": "sources", "sources": sources}) + "\n"
        try:
            for event in stream_answer(claude_client, CLAUDE_MODEL, body.question, chunks):
                yield json.dumps(event) + "\n"
        except anthropic.APIError as e:
            logger.error(f"Claude stream error: {e}")
            yield json.dumps(
                {"type": "error", "detail": "The AI service is temporarily unavailable."}
            ) + "\n"

    return StreamingResponse(event_gen(), media_type="application/x-ndjson")


@app.post("/generate-image")
@limiter.limit(RATE_LIMIT)
def generate_image_endpoint(
    request: Request, body: ImageRequest, _auth=Depends(require_api_key)
):
    """Generate an image from a text prompt via the Hugging Face Inference API
    (open-weight models -- no paid API key needed). Saves the PNG to disk and
    returns a URL the frontend can render directly.
    """
    if not HF_API_TOKEN:
        raise HTTPException(
            status_code=500,
            detail="Image generation isn't configured. Set HF_API_TOKEN in the environment.",
        )
    if not body.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    try:
        image_bytes = generate_image(HF_API_TOKEN, HF_IMAGE_MODEL, body.prompt)
    except (RuntimeError, ValueError) as e:
        logger.error(f"Image generation failed: {e}")
        raise HTTPException(status_code=502, detail=str(e))

    filename = f"{uuid.uuid4().hex}.png"
    save_path = os.path.join(GENERATED_DIR, filename)
    with open(save_path, "wb") as f:
        f.write(image_bytes)

    logger.info(f"Generated image for prompt: {body.prompt[:60]!r}")
    return {"image_url": f"/generated/{filename}", "prompt": body.prompt}


@app.post("/edit-image")
@limiter.limit(RATE_LIMIT)
async def edit_image_endpoint(
    request: Request,
    file: UploadFile = File(...),
    prompt: str = Form(...),
    _auth=Depends(require_api_key),
):
    """Edit an uploaded photo according to a text instruction (e.g. "turn this
    into a watercolor painting") using an open-weight instruction-editing
    model via the Hugging Face Inference API.
    """
    if not HF_API_TOKEN:
        raise HTTPException(
            status_code=500,
            detail="Image generation isn't configured. Set HF_API_TOKEN in the environment.",
        )
    if not prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    content_type = file.content_type or ""
    if not content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    image_bytes = await file.read()
    if len(image_bytes) > max_bytes:
        raise HTTPException(
            status_code=413, detail=f"Image exceeds the {MAX_UPLOAD_MB}MB limit."
        )

    try:
        result_bytes = edit_image(HF_API_TOKEN, HF_EDIT_MODEL, image_bytes, prompt)
    except (RuntimeError, ValueError) as e:
        logger.error(f"Image edit failed: {e}")
        raise HTTPException(status_code=502, detail=str(e))

    filename = f"{uuid.uuid4().hex}.png"
    save_path = os.path.join(GENERATED_DIR, filename)
    with open(save_path, "wb") as f:
        f.write(result_bytes)

    logger.info(f"Edited image with prompt: {prompt[:60]!r}")
    return {"image_url": f"/generated/{filename}", "prompt": prompt}


@app.post("/generate-video")
@limiter.limit(RATE_LIMIT)
async def generate_video_endpoint(
    request: Request,
    file: UploadFile = File(...),
    prompt: str = Form(...),
    _auth=Depends(require_api_key),
):
    """Generate a short video from an uploaded image plus a motion prompt
    (e.g. "the cat starts running") via the Hugging Face Inference API.
    Video generation is heavier than image generation -- expect it to take
    noticeably longer and to use more of your free-tier credits.
    """
    if not HF_API_TOKEN:
        raise HTTPException(
            status_code=500,
            detail="Image generation isn't configured. Set HF_API_TOKEN in the environment.",
        )
    if not prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    content_type = file.content_type or ""
    if not content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    image_bytes = await file.read()
    if len(image_bytes) > max_bytes:
        raise HTTPException(
            status_code=413, detail=f"Image exceeds the {MAX_UPLOAD_MB}MB limit."
        )

    try:
        video_bytes = generate_video(HF_API_TOKEN, HF_VIDEO_MODEL, image_bytes, prompt)
    except (RuntimeError, ValueError) as e:
        logger.error(f"Video generation failed: {e}")
        raise HTTPException(status_code=502, detail=str(e))

    filename = f"{uuid.uuid4().hex}.mp4"
    save_path = os.path.join(GENERATED_DIR, filename)
    with open(save_path, "wb") as f:
        f.write(video_bytes)

    logger.info(f"Generated video with prompt: {prompt[:60]!r}")
    return {"video_url": f"/generated/{filename}", "prompt": prompt}
