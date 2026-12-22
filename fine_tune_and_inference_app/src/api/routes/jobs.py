# src/api/routes/jobs.py
import logging
import threading
import uuid
from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel
from src.finetuning.data_prep import prepare_dataset
from src.finetuning.train import train

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/jobs")

JOBS: dict[str, dict] = {}
TRAINING_LOCK = threading.Lock()
DATA_PREP_LOCK = threading.Lock()


class PrepareDataRequest(BaseModel):
    model_id: str = "Qwen/Qwen3-0.6B"
    dataset_id: str = "glaiveai/glaive-function-calling-v2"
    split: str = "train[:10000]"
    output_dir: str = "data/processed_glaive_qwen3"
    test_size: float = 0.05


class TrainRequest(BaseModel):
    model_id: str = "Qwen/Qwen3-0.6B"
    data_path: str = "data/processed_glaive_qwen3"
    output_dir: str = "outputs/qwen3-0.6b-function-calling"
    num_train_epochs: int = 2
    learning_rate: float = 2e-4


def _run_prepare_data_job(job_id: str, req: PrepareDataRequest):
    JOBS[job_id]["status"] = "running"
    logger.info("Data prep job %s started | config=%s", job_id, req.model_dump())

    def update_progress(info: dict):
        JOBS[job_id]["progress"].update(info)

    try:
        result = prepare_dataset(
            model_id=req.model_id,
            dataset_id=req.dataset_id,
            split=req.split,
            output_dir=req.output_dir,
            test_size=req.test_size,
            on_progress=update_progress,
        )
        JOBS[job_id]["status"] = "completed"
        JOBS[job_id]["progress"].update({"stage": "done", "percent": 100.0})
        JOBS[job_id]["result"] = result
    except Exception as exc:
        JOBS[job_id]["status"] = "failed"
        JOBS[job_id]["error"] = str(exc)
        logger.exception("Data prep job %s failed", job_id)
    finally:
        DATA_PREP_LOCK.release()


@router.post("/prepare-data", status_code=202)
def start_prepare_data_job(req: PrepareDataRequest, background_tasks: BackgroundTasks):
    if not DATA_PREP_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="A data preparation job is already running.")

    job_id = str(uuid.uuid4())
    JOBS[job_id] = {
        "job_id": job_id,
        "type": "prepare_data",
        "status": "queued",
        "progress": {"stage": "queued", "percent": 0.0},
        "config": req.model_dump(),
    }

    background_tasks.add_task(_run_prepare_data_job, job_id, req)
    return {"job_id": job_id, "status": "queued"}


def _run_training_job(job_id: str, req: TrainRequest):
    JOBS[job_id]["status"] = "running"
    logger.info("Training job %s started | config=%s", job_id, req.model_dump())

    def update_progress(info: dict):
        JOBS[job_id]["progress"].update(info)

    try:
        adapter_path = train(
            model_id=req.model_id,
            data_path=req.data_path,
            output_dir=req.output_dir,
            num_train_epochs=req.num_train_epochs,
            learning_rate=req.learning_rate,
            on_progress=update_progress,
        )
        JOBS[job_id]["status"] = "completed"
        JOBS[job_id]["progress"].update({"stage": "done", "percent": 100.0})
        JOBS[job_id]["adapter_path"] = adapter_path
    except Exception as exc:
        JOBS[job_id]["status"] = "failed"
        JOBS[job_id]["error"] = str(exc)
        logger.exception("Training job %s failed", job_id)
    finally:
        TRAINING_LOCK.release()


@router.post("/train", status_code=202)
def start_training_job(req: TrainRequest, background_tasks: BackgroundTasks):
    if not TRAINING_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="A training job is already in progress.")

    job_id = str(uuid.uuid4())
    JOBS[job_id] = {
        "job_id": job_id,
        "type": "train",
        "status": "queued",
        "progress": {"stage": "queued", "current_step": 0, "total_steps": 0, "percent": 0.0},
        "config": req.model_dump(),
    }

    background_tasks.add_task(_run_training_job, job_id, req)
    return {"job_id": job_id, "status": "queued"}


@router.get("/{job_id}")
def get_job_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    return JOBS[job_id]
