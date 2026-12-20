import os
import time
import uuid
import logging
from contextlib import asynccontextmanager
from typing import Any

import torch
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from pathlib import Path
from dotenv import load_dotenv

# Load src/.env automatically when running uvicorn directly
ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=ENV_PATH)

# Import your route modules (Phase 6.3)
from src.api.routes import health, chat
# Optional: from src.api.routes import jobs

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("llm_api")


def initialize_inference_engine() -> Any:
    """
    Selects the appropriate inference backend based on hardware/environment:
    - Linux + CUDA -> vLLM engine
    - macOS (MPS) / CPU -> Hugging Face Transformers fallback
    """
    model_path = os.getenv("MODEL_PATH", "Qwen/Qwen3-0.6B")
    backend = os.getenv("INFERENCE_BACKEND", "auto").lower()

    if backend == "vllm" or (backend == "auto" and torch.cuda.is_available()):
        logger.info(f"Initializing vLLM engine with model: {model_path}")
        from src.api.engines.vllm_engine import VLLMEngine
        return VLLMEngine(model_name=model_path)

    logger.info(f"Initializing Hugging Face fallback engine (MPS/CPU) with model: {model_path}")
    from src.api.engines.hf_engine import HFInferenceEngine
    return HFInferenceEngine(model_name=model_path)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manages model lifecycle on startup and shutdown so weights are loaded once
    and cleanly released when the server stops.
    """
    logger.info("Starting up LLM Inference API...")
    try:
        app.state.engine = initialize_inference_engine()
        app.state.model_ready = True
        logger.info("Inference engine loaded and ready to serve.")
    except Exception as exc:
        app.state.engine = None
        app.state.model_ready = False
        logger.exception(f"Failed to load inference engine on startup: {exc}")
        raise

    yield

    logger.info("Shutting down LLM Inference API and releasing resources...")
    app.state.model_ready = False
    if hasattr(app.state, "engine") and app.state.engine is not None:
        del app.state.engine
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


def create_app() -> FastAPI:
    app = FastAPI(
        title="Fine-Tune & LLM Inference API",
        description="OpenAI-compatible inference server with vLLM and HF/MPS support.",
        version="0.1.0",
        lifespan=lifespan,
    )

    # 1. CORS Middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 2. Telemetry & Request ID Middleware (Phase 6.4)
    @app.middleware("http")
    async def telemetry_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        request.state.request_id = request_id
        start_time = time.perf_counter()

        response = await call_next(request)

        latency_ms = (time.perf_counter() - start_time) * 1000
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Latency-Ms"] = f"{latency_ms:.2f}"
        logger.info(
            f"request_id={request_id} method={request.method} "
            f"path={request.url.path} status={response.status_code} "
            f"latency_ms={latency_ms:.2f}"
        )
        return response

    # 3. Bearer Token Auth Middleware (Phase 6.4)
    @app.middleware("http")
    async def auth_middleware(request: Request, call_next):
        # Allow unauthenticated health checks and docs
        if request.url.path in {"/health", "/docs", "/openapi.json"}:
            return await call_next(request)

        # expected_api_key = os.getenv("API_KEY")
        # if expected_api_key:
        #     auth_header = request.headers.get("Authorization", "")
        #     if not auth_header.startswith("Bearer ") or auth_header[7:] != expected_api_key:
        #         return JSONResponse(
        #             status_code=401,
        #             content={"detail": "Invalid or missing Bearer token."},
        #         )

        return await call_next(request)

    # 4. Register Routers (Phase 6.3)
    app.include_router(health.router, tags=["Health"])
    app.include_router(chat.router, prefix="/v1", tags=["Chat"])
    # Optional: app.include_router(jobs.router, prefix="/v1", tags=["Fine-Tuning"])

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("ENV", "dev") == "dev",
    )
