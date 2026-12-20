# Example snippet for src/api/routes/chat.py
from fastapi import APIRouter, Request, HTTPException
from src.shared.schemas import ChatInputSchema
from src.api.engines.hf_engine import HFInferenceEngine

router = APIRouter()

@router.post("/chat/completions")
async def chat_completions(request: Request, payload: ChatInputSchema):
    if not getattr(request.app.state, "model_ready", False):
        raise HTTPException(status_code=503, detail="Model is not ready yet.")
    engine = request.app.state.engine
    return await engine.generate([{"role": "user", "content": payload.content}])
