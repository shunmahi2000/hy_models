import json
import re
import torch
from datasets import load_from_disk
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "models/qwen3-0.6b-glaive-merged"  # Or "Qwen/Qwen3-0.6B" for baseline
DATA_PATH = "data/processed_glaive_qwen3"
MAX_SAMPLES = 200  # Adjust for quick local vs. full eval

def extract_tool_call(response_text: str):
    """Parses Qwen3's <tool_call>{...}</tool_call> output."""
    match = re.search(r"<tool_call>\s*(.*?)\s*</tool_call>", response_text, re.DOTALL)
    if not match:
        return None, False  # (parsed_dict, is_valid_json)
    try:
        parsed = json.loads(match.group(1))
        return parsed, True
    except json.JSONDecodeError:
        return None, False

def build_eval_cases(dataset, max_samples):
    """Extracts (prompt_messages, tools, expected_assistant_msg) pairs."""
    cases = []
    for row in dataset:
        messages = json.loads(row["messages_json"])
        tools = json.loads(row["tools_json"])
        # Find the first assistant turn to evaluate
        for idx, msg in enumerate(messages):
            if msg["role"] == "assistant" and idx > 0:
                cases.append((messages[:idx], tools, msg))
                break
        if len(cases) >= max_samples:
            break
    return cases

def evaluate():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    test_ds = load_from_disk(DATA_PATH)["test"]
    eval_cases = build_eval_cases(test_ds, MAX_SAMPLES)

    metrics = {
        "total": len(eval_cases),
        "tool_trigger_correct": 0,   # Correctly decided whether to call a tool or chat
        "tool_cases": 0,
        "valid_json": 0,             # Emitted parseable JSON inside <tool_call>
        "name_match": 0,             # Predicted exact function name
        "exact_args_match": 0,       # Predicted exact function name + exact arguments
    }

    for prompt_msgs, tools, expected_msg in tqdm(eval_cases, desc="Evaluating"):
        prompt_text = tokenizer.apply_chat_template(
            prompt_msgs,
            tools=tools if tools else None,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,  # Greedy decoding for deterministic eval
                pad_token_id=tokenizer.eos_token_id,
            )

        generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        pred_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        expected_calls = expected_msg.get("tool_calls", [])
        expects_tool = len(expected_calls) > 0
        pred_call, is_valid_json = extract_tool_call(pred_text)
        predicted_tool = "<tool_call>" in pred_text

        # 1. Decision accuracy (tool vs. plain text response)
        if expects_tool == predicted_tool:
            metrics["tool_trigger_correct"] += 1

        # 2. Tool call accuracy (when ground truth expects a tool call)
        if expects_tool:
            metrics["tool_cases"] += 1
            if is_valid_json and isinstance(pred_call, dict):
                metrics["valid_json"] += 1
                exp_func = expected_calls[0]["function"]
                pred_name = pred_call.get("name")
                pred_args = pred_call.get("arguments", {})

                if isinstance(pred_args, str):
                    try:
                        pred_args = json.loads(pred_args)
                    except json.JSONDecodeError:
                        pass

                if pred_name == exp_func["name"]:
                    metrics["name_match"] += 1
                    if pred_args == exp_func["arguments"]:
                        metrics["exact_args_match"] += 1

    # Print summary report
    total = metrics["total"]
    tc = max(metrics["tool_cases"], 1)
    print("\n--- Evaluation Results ---")
    print(f"Samples Evaluated:        {total}")
    print(f"Trigger Accuracy:         {metrics['tool_trigger_correct'] / total:.2%}")
    print(f"Valid JSON Rate:          {metrics['valid_json'] / tc:.2%}")
    print(f"Function Name Accuracy:   {metrics['name_match'] / tc:.2%}")
    print(f"Exact Argument Match:     {metrics['exact_args_match'] / tc:.2%}")

if __name__ == "__main__":
    evaluate()
