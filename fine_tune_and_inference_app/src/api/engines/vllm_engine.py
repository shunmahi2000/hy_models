# src/api/engines/vllm_engine.py (Mac / CPU fallback)
from src.api.engines.base_engine import BaseEngine
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.shared.prompts import format_chat_prompt
from vllm import LLM, SamplingParams

class VLLMEngine(BaseEngine):
    def __init__(self, model_name: str = "Qwen/Qwen3-0.6B"):
        super().__init__(model_name)
        self.model = LLM(
            model=model_name,
            dtype="bfloat16",
        )

    async def generate(self, messages: list[dict[str, str]], max_tokens: int = 256, enable_thinking: bool = False) -> str:
        # sampling_params = SamplingParams(
        #     temperature=0.7,
        #     max_tokens=max_tokens
        # )
        # outputs = self.model.generate(messages, sampling_params)
        # output_res = ""
        # for output in outputs:
        #     prompt = output.prompt
        #     generated_text = output.outputs[0].text
        #     output_res += generated_text
        #     print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
        # return output_res
        sampling_params = SamplingParams(
            temperature=0.6 if enable_thinking else 0.7,
            top_p=0.95 if enable_thinking else 0.8,
            max_tokens=max_tokens,
        )
        outputs = self.model.chat(
            messages=messages,
            sampling_params=sampling_params,
            chat_template_kwargs={"enable_thinking": enable_thinking},
        )
        return outputs[0].outputs[0].text