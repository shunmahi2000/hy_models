import logging
from typing import Callable, Optional
import torch
from datasets import load_from_disk
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer

logger = logging.getLogger(__name__)


class JobProgressCallback(TrainerCallback):
    def __init__(self, on_progress: Optional[Callable[[dict], None]] = None):
        self.on_progress = on_progress

    def on_train_begin(self, args, state, control, **kwargs):
        logger.info("Training started | total_steps=%s", state.max_steps)
        if self.on_progress:
            self.on_progress({
                "current_step": 0,
                "total_steps": state.max_steps,
                "percent": 0.0,
                "stage": "training",
            })

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        pct = round((state.global_step / max(state.max_steps, 1)) * 100, 1)
        logger.info(
            "Step %s/%s (%s%%) | metrics=%s",
            state.global_step, state.max_steps, pct, logs
        )
        if self.on_progress:
            self.on_progress({
                "current_step": state.global_step,
                "total_steps": state.max_steps,
                "percent": pct,
                "latest_metrics": logs,
            })

    def on_train_end(self, args, state, control, **kwargs):
        logger.info("Training finished | final_step=%s", state.global_step)


def train(
    model_id: str = "Qwen/Qwen3-0.6B",
    data_path: str = "data/processed_glaive_qwen3",
    output_dir: str = "outputs/qwen3-0.6b-function-calling",
    num_train_epochs: int = 2,
    learning_rate: float = 2e-4,
    on_progress: Optional[Callable[[dict], None]] = None,
):
    logger.info("Loading dataset from %s", data_path)
    if on_progress:
        on_progress({"stage": "loading_data"})
    dataset = load_from_disk(data_path)

    logger.info("Loading tokenizer & base model: %s", model_id)
    if on_progress:
        on_progress({"stage": "loading_model"})
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    peft_config = LoraConfig(
        r=8,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        # target_modules=[
        #     "q_proj", "k_proj", "v_proj", "o_proj",
        #     "gate_proj", "up_proj", "down_proj"
        # ],
        # Only FFNs layers are modified for Qwen3-0.6B, so we only apply LoRA to those layers.
        target_modules=[
            "gate_proj", "up_proj", "down_proj"
        ],
    )

    # training_args = SFTConfig(
    #     output_dir=output_dir,
    #     dataset_text_field="text",
    #     max_length=2048,
    #     per_device_train_batch_size=4,
    #     gradient_accumulation_steps=4,
    #     learning_rate=learning_rate,
    #     lr_scheduler_type="cosine",
    #     warmup_steps=0.05,  # Accepts a float < 1.0 as a ratio in transformers v5+
    #     num_train_epochs=num_train_epochs,
    #     bf16=True,
    #     logging_steps=5,
    #     eval_strategy="steps",
    #     eval_steps=50,
    #     save_strategy="steps",
    #     save_steps=200,
    #     save_total_limit=2,
    #     report_to="none",
    # )

    is_cuda = torch.cuda.is_available()
    training_args = SFTConfig(
        output_dir=output_dir,
        dataset_text_field="text",
        max_length=1024 if not is_cuda else 2048,  # 2048 squares attention memory; 1024 cuts it by ~75%
        per_device_train_batch_size=1 if not is_cuda else 4,  # Single sequence per forward pass on MPS
        per_device_eval_batch_size=1 if not is_cuda else 4,   # Prevents OOM during eval steps
        gradient_accumulation_steps=16 if not is_cuda else 4, # Keeps effective batch size = 16
        gradient_checkpointing=True,                          # Recomputes activations instead of storing them
        # gradient_checkpointing=False stores intermediate tensors across all 28 layers for 1024 tokens	~1.50 – 2.50 GB
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,
        num_train_epochs=num_train_epochs,
        bf16=True,  # Use fp16/fp32 on MPS, bf16 on CUDA
        fp16=False,
        logging_steps=5,
        eval_strategy="no" if not is_cuda else "steps",
        # using no eval_strategy on MPS prevents OOM during eval steps, but disables eval metrics logging
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=2,
        dataloader_pin_memory=False if not is_cuda else True,
        report_to="none",
    )


    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        peft_config=peft_config,
        processing_class=tokenizer,
        callbacks=[JobProgressCallback(on_progress=on_progress)],
    )

    trainer.train()

    logger.info("Saving adapter to %s/final_adapter", output_dir)
    if on_progress:
        on_progress({"stage": "saving_adapter"})
    final_path = f"{output_dir}/final_adapter"
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)
    return final_path
