# Project Roadmap: Fine-Tuning & LLM Inference Platform

A step-by-step execution plan to build, evaluate, and serve a fine-tuned LLM using the `fine_tune_and_inferene_app` architecture.

---

## Phase 1: Environment & Dependency Setup

- [ ] **1.1 Initialize Python Environment**
  - Set up a virtual environment using `uv` or `venv` (Python 3.11+ recommended).
  - Configure `pyproject.toml` with core dependencies:
    - _Training:_ `torch`, `transformers`, `peft`, `trl`, `accelerate`, `bitsandbytes`, `datasets`
    - _Serving:_ `fastapi`, `uvicorn`, `vllm` (or `llama-cpp-python` for CPU/Mac), `pydantic`, `pyyaml`
- [ ] **1.2 Configure Environment Variables**
  - Create a `.env` file (ensure it is in `.gitignore`) for `HF_TOKEN`, `API_KEY`, and `WANDB_API_KEY`.
- [ ] **1.3 Version Control Baseline**
  - Run `git init`, verify `.gitignore` excludes `data/` and `models/`, and commit the initial directory skeleton.

---

## Phase 2: Shared Core Logic (`src/shared/`)

_Goal: Establish a single source of truth so training and serving never drift._

- [ ] **2.1 Define Data & API Schemas (`src/shared/schemas.py`)**
  - Create Pydantic models for training dataset rows (e.g., `instruction`, `input`, `output` or `messages` list).
  - Create OpenAI-compatible request/response schemas (`ChatCompletionRequest`, `ChatCompletionResponse`, `Message`).
- [ ] **2.2 Build Unified Prompt Templates (`src/shared/prompts.py`)**
  - Write a single formatter function (e.g., `format_chat_prompt(messages, tokenizer)`) used by both `data_prep.py` and `vllm_engine.py` to prevent training-serving skew.
- [ ] **2.3 Create Model Registry Helpers (`src/shared/model_registry.py`)**
  - Add utility functions to resolve local paths (`models/base`, `models/adapters`, `models/merged`) and optionally pull/push artifacts to Hugging Face Hub or S3.

---

## Phase 3: Data Preparation Pipeline (`src/finetuning/data_prep.py`)

- [ ] **3.1 Ingest Raw Data**
  - Place raw JSONL/CSV/Parquet files into `data/raw/`.
- [ ] **3.2 Clean & Deduplicate**
  - Write logic in `data_prep.py` to remove empty responses, duplicates, and malformed entries.
- [ ] **3.3 Apply Chat Template & Split**
  - Format records using `src/shared/prompts.py`.
  - Split into train/validation sets (`data/processed/train.jsonl`, `data/processed/val.jsonl`) and hold out a golden test set (`data/eval/benchmark.jsonl`).

---

## Phase 4: Fine-Tuning & Merging (`src/finetuning/`)

- [ ] **4.1 Configure Training Hyperparameters (`configs/training/sft_lora.yaml`)**
  - Set base model ID (e.g., `Qwen/Qwen2.5-7B-Instruct` or `meta-llama/Llama-3.2-3B-Instruct`).
  - Define LoRA parameters (`r: 16`, `lora_alpha: 32`, `target_modules`), learning rate (`2e-4`), batch size, and quantization (`load_in_4bit: true`).
- [ ] **4.2 Implement Training Script (`src/finetuning/train.py`)**
  - Load YAML config, tokenizer, and quantized base model.
  - Initialize `SFTTrainer` from `trl` and save resulting LoRA adapters to `models/adapters/<run_name>`.
- [ ] **4.3 Create Launch Script (`scripts/run_finetune.sh`)**
  - Wrap `accelerate launch src/finetuning/train.py --config configs/training/sft_lora.yaml`.
  - Run a 10-step smoke test on a tiny slice of data to verify GPU memory and loss convergence.
- [ ] **4.4 Merge LoRA Weights (`src/finetuning/merge_weights.py`)**
  - Load the base model in FP16/BF16, merge the trained adapter (`model.merge_and_unload()`), and save standalone weights + tokenizer to `models/merged/<model_name>`.

---

## Phase 5: Evaluation & Regression Testing (`src/finetuning/evaluate.py`)

- [ ] **5.1 Offline Benchmark**
  - Run inference on `data/eval/benchmark.jsonl` comparing the **base model** vs. the **merged fine-tuned model**.
- [ ] **5.2 Compute Metrics**
  - Measure task-specific accuracy (exact match, JSON validity, ROUGE/BLEU, or LLM-as-a-judge score) and verify no catastrophic forgetting occurred.

---

## Phase 6: Inference Engine & LLM API (`src/api/`)

- [ ] **6.1 Configure Serving Settings (`configs/serving/vllm_config.yaml`)**
  - Define model path (`models/merged/<model_name>`), `gpu_memory_utilization`, `max_model_len`, and `tensor_parallel_size`.
- [ ] **6.2 Implement Inference Backend (`src/api/engines/vllm_engine.py`)**
  - Initialize the async vLLM engine (or Hugging Face pipeline fallback) with support for streaming (`AsyncIterator`) and non-streaming generation.
- [ ] **6.3 Build API Routes (`src/api/routes/`)**
  - `health.py`: `GET /health` checking model readiness and GPU availability.
  - `chat.py`: `POST /v1/chat/completions` supporting Server-Sent Events (SSE) streaming and standard JSON responses.
  - `jobs.py`: (Optional) `POST /v1/finetune` to trigger background training runs via subprocess or task queue.
- [ ] **6.4 Add Middleware (`src/api/middleware/`)**
  - `auth.py`: Bearer token validation against `.env` API keys.
  - `telemetry.py`: Log request ID, input/output token counts, Time-to-First-Token (TTFT), and total latency.
- [ ] **6.5 Wire FastAPI App (`src/api/main.py` & `scripts/start_api.sh`)**
  - Manage model loading/unloading cleanly inside FastAPI's `lifespan` context manager.
  - Launch via `uvicorn src.api.main:app --host 0.0.0.0 --port 8000`.

---

## Phase 7: Testing & Containerization

- [ ] **7.1 Unit & Integration Tests (`tests/`)**
  - `tests/unit/`: Test prompt formatting and Pydantic validation.
  - `tests/integration/`: Test `/health` and `/v1/chat/completions` (both streaming and non-streaming) using FastAPI `TestClient`.
- [ ] **7.2 Build Docker Images (`docker/`)**
  - `Dockerfile.train`: CUDA devel base image + training dependencies.
  - `Dockerfile.serve`: Lean CUDA runtime + vLLM/FastAPI dependencies.
- [ ] **7.3 End-to-End Verification (`docker-compose.yml`)**
  - Spin up the serving container with GPU passthrough (`--gpus all`) and verify end-to-end requests using the official OpenAI Python SDK pointed at `http://localhost:8000/v1`.
