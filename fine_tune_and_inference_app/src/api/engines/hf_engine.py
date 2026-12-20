# src/api/engines/hf_engine.py (Mac / CPU fallback)
from src.api.engines.base_engine import BaseEngine
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.shared.prompts import format_chat_prompt

class HFInferenceEngine(BaseEngine):
    def __init__(self, model_name: str = "Qwen/Qwen3-0.6B"):
        super().__init__(model_name)
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map=self.device,
        )
        self.model.eval()

    async def generate(self, messages: list[dict[str, str]], max_tokens: int = 4096) -> str:
        prompt = format_chat_prompt(messages, self.tokenizer, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=0.7,
            )
        
        generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True)
