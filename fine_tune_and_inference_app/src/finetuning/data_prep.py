# src/finetuning/prepare_data.py
import json
import logging
import re
from typing import Callable, Optional
from datasets import load_dataset
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


def parse_glaive_row(row):
    system_raw = row["system"].replace("SYSTEM: ", "").strip()
    tools = []

    parts = system_raw.split(
        "You are a helpful assistant with access to the following functions. Use them if required -"
    )
    system_text = parts[0].strip() if parts[0].strip() else "You are a helpful assistant."

    if len(parts) > 1:
        json_matches = re.findall(r"\{.*?\}(?=\s*\{|\s*$)", parts[1].strip(), re.DOTALL)
        for jm in json_matches:
            try:
                func_def = json.loads(jm)
                tools.append({"type": "function", "function": func_def})
            except json.JSONDecodeError:
                pass

    messages = [{"role": "system", "content": system_text}]

    chat_raw = row["chat"].replace("<|endoftext|>", "").strip()
    turns = re.split(r"(USER:|ASSISTANT:|FUNCTION RESPONSE:)", chat_raw)

    current_role = None
    for chunk in turns:
        chunk = chunk.strip()
        if not chunk:
            continue
        if chunk == "USER:":
            current_role = "user"
        elif chunk == "ASSISTANT:":
            current_role = "assistant"
        elif chunk == "FUNCTION RESPONSE:":
            current_role = "tool"
        else:
            if current_role == "user":
                messages.append({"role": "user", "content": chunk})
            elif current_role == "tool":
                messages.append({"role": "tool", "content": chunk})
            elif current_role == "assistant":
                if "<functioncall>" in chunk:
                    fc_str = chunk.replace("<functioncall>", "").strip()
                    fc_str = re.sub(r"'(\{.*?\})'", r"\1", fc_str)
                    try:
                        fc_json = json.loads(fc_str)
                        messages.append({
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{
                                "type": "function",
                                "function": {
                                    "name": fc_json["name"],
                                    "arguments": fc_json.get("arguments", {}),
                                },
                            }],
                        })
                    except Exception:
                        return None
                else:
                    messages.append({"role": "assistant", "content": chunk})

    return {"messages": messages, "tools": tools}


def prepare_dataset(
    model_id: str = "Qwen/Qwen3-0.6B",
    dataset_id: str = "glaiveai/glaive-function-calling-v2",
    split: str = "train[:10000]",
    output_dir: str = "data/processed_glaive_qwen3",
    test_size: float = 0.05,
    on_progress: Optional[Callable[[dict], None]] = None,
) -> dict:
    logger.info("Loading tokenizer: %s", model_id)
    if on_progress:
        on_progress({"stage": "loading_tokenizer", "percent": 10.0})
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    def format_for_qwen3(example):
        parsed = parse_glaive_row(example)
        if not parsed or len(parsed["messages"]) < 2:
            return {"text": "", "messages_json": "", "tools_json": ""}

        text = tokenizer.apply_chat_template(
            parsed["messages"],
            tools=parsed["tools"] if parsed["tools"] else None,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        return {
            "text": text,
            "messages_json": json.dumps(parsed["messages"]),
            "tools_json": json.dumps(parsed["tools"]),
        }

    logger.info("Downloading/loading dataset %s (split=%s)", dataset_id, split)
    if on_progress:
        on_progress({"stage": "downloading_dataset", "percent": 30.0})
    ds = load_dataset(dataset_id, split=split)

    logger.info("Formatting %d rows for Qwen3...", len(ds))
    if on_progress:
        on_progress({"stage": "formatting_rows", "percent": 60.0})
    formatted_ds = ds.map(format_for_qwen3, remove_columns=ds.column_names)
    formatted_ds = formatted_ds.filter(lambda x: len(x["text"]) > 0)

    logger.info("Splitting and saving dataset to %s", output_dir)
    if on_progress:
        on_progress({"stage": "saving_to_disk", "percent": 90.0})
    split_ds = formatted_ds.train_test_split(test_size=test_size, seed=42)
    split_ds.save_to_disk(output_dir)

    summary = {
        "output_dir": output_dir,
        "train_samples": len(split_ds["train"]),
        "test_samples": len(split_ds["test"]),
    }
    logger.info("Dataset preparation complete: %s", summary)
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    prepare_dataset()
