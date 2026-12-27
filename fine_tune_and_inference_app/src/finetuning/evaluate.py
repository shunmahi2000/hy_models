import json
import logging
import os
import re
from typing import Callable, Optional
import matplotlib
matplotlib.use("Agg")  # Headless backend so FastAPI background threads don't crash on macOS
import matplotlib.pyplot as plt
import torch
from datasets import load_from_disk
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


def extract_tool_call(response_text: str):
    """Parses Qwen3's <tool_call>{...}</tool_call> output."""
    match = re.search(r"<tool_call>\s*(.*?)\s*</tool_call>", response_text, re.DOTALL)
    if not match:
        return None, False
    try:
        return json.loads(match.group(1)), True
    except json.JSONDecodeError:
        return None, False


def build_eval_cases(dataset, max_samples: int):
    """Extracts (prompt_messages, tools, expected_assistant_msg) pairs."""
    cases = []
    for row in dataset:
        messages = json.loads(row["messages_json"])
        tools = json.loads(row["tools_json"])
        for idx, msg in enumerate(messages):
            if msg["role"] == "assistant" and idx > 0:
                cases.append((messages[:idx], tools, msg))
                break
        if len(cases) >= max_samples:
            break
    return cases


def _score_model(
    model,
    tokenizer,
    eval_cases: list,
    stage_label: str,
    progress_offset: float = 0.0,
    progress_span: float = 100.0,
    on_progress: Optional[Callable[[dict], None]] = None,
) -> dict:
    """Runs greedy generation and computes function-calling metrics for one model."""
    model.eval()
    total = len(eval_cases)
    metrics = {
        "total": total,
        "tool_trigger_correct": 0,
        "tool_cases": 0,
        "valid_json": 0,
        "name_match": 0,
        "exact_args_match": 0,
    }

    for idx, (prompt_msgs, tools, expected_msg) in enumerate(
        tqdm(eval_cases, desc=f"Evaluating ({stage_label})"), start=1
    ):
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
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.eos_token_id,
            )

        generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        pred_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        expected_calls = expected_msg.get("tool_calls", [])
        expects_tool = len(expected_calls) > 0
        pred_call, is_valid_json = extract_tool_call(pred_text)
        predicted_tool = "<tool_call>" in pred_text

        if expects_tool == predicted_tool:
            metrics["tool_trigger_correct"] += 1

        if expects_tool:
            metrics["tool_cases"] += 1
            if is_valid_json and isinstance(pred_call, dict):
                metrics["valid_json"] += 1
                exp_func = expected_calls[0]["function"]
                pred_name = pred_call.get("name")
                pred_args = pred_call.get("arguments", {})
                exp_args = exp_func.get("arguments", {})

                if isinstance(pred_args, str):
                    try:
                        pred_args = json.loads(pred_args)
                    except json.JSONDecodeError:
                        pass

                if isinstance(exp_args, str):
                    try:
                        exp_args = json.loads(exp_args)
                    except json.JSONDecodeError:
                        pass

                if pred_name == exp_func["name"]:
                    metrics["name_match"] += 1
                    if pred_args == exp_args:
                        metrics["exact_args_match"] += 1

        if on_progress and (idx % 5 == 0 or idx == total):
            pct = progress_offset + (idx / max(total, 1)) * progress_span
            on_progress({
                "stage": f"evaluating_{stage_label}",
                "current_sample": idx,
                "total_samples": total,
                "percent": round(pct, 1),
            })

    tc = max(metrics["tool_cases"], 1)
    return {
        "samples_evaluated": total,
        "tool_cases": metrics["tool_cases"],
        "trigger_accuracy": round(metrics["tool_trigger_correct"] / max(total, 1), 4),
        "valid_json_rate": round(metrics["valid_json"] / tc, 4),
        "function_name_accuracy": round(metrics["name_match"] / tc, 4),
        "exact_argument_match": round(metrics["exact_args_match"] / tc, 4),
    }


# 1. DEFINE IT HERE (above evaluate)
def plot_eval_comparison(summary: dict, output_path: str = "outputs/eval_comparison.png") -> str:
    """Generates a side-by-side grouped bar chart comparing Baseline vs. Fine-Tuned metrics."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    metric_keys = [
        "trigger_accuracy",
        "valid_json_rate",
        "function_name_accuracy",
        "exact_argument_match",
    ]
    labels = [
        "Trigger\nAccuracy",
        "Valid JSON\nRate",
        "Function Name\nAccuracy",
        "Exact Argument\nMatch",
    ]

    baseline_vals = [summary["baseline"][k] * 100 for k in metric_keys]
    ft_vals = [summary["fine_tuned"][k] * 100 for k in metric_keys]
    deltas = [summary["delta"][k] * 100 for k in metric_keys]

    x = range(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    rects1 = ax.bar([i - width / 2 for i in x], baseline_vals, width, label="Base Qwen3-0.6B", color="#64748b")
    rects2 = ax.bar([i + width / 2 for i in x], ft_vals, width, label="Fine-Tuned (LoRA)", color="#10b981")

    ax.set_ylabel("Accuracy (%)")
    ax.set_title(
        f"Qwen3-0.6B Function-Calling Evaluation (n={summary['baseline']['samples_evaluated']})",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, loc="upper right")

    for r1, r2, delta in zip(rects1, rects2, deltas):
        h1 = r1.get_height()
        h2 = r2.get_height()
        ax.annotate(f"{h1:.1f}%", (r1.get_x() + r1.get_width() / 2, h1 + 1.5), ha="center", fontsize=8.5, color="#334155")
        sign = "+" if delta >= 0 else ""
        ax.annotate(
            f"{h2:.1f}%\n({sign}{delta:.1f}%)",
            (r2.get_x() + r2.get_width() / 2, h2 + 1.5),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#065f46" if delta >= 0 else "#991b1b",
        )

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close(fig)
    return output_path


def evaluate(
    base_model_id: str = "Qwen/Qwen3-0.6B",
    adapter_path: Optional[str] = "outputs/qwen3-0.6b-function-calling/final_adapter",
    data_path: str = "data/processed_glaive_qwen3",
    max_samples: int = 50,
    compare_with_base: bool = True,
    on_progress: Optional[Callable[[dict], None]] = None,
) -> dict:
    if on_progress:
        on_progress({"stage": "loading_data"})
    test_ds = load_from_disk(data_path)["test"]
    eval_cases = build_eval_cases(test_ds, max_samples)

    if on_progress:
        on_progress({"stage": "loading_model"})
    tokenizer = AutoTokenizer.from_pretrained(adapter_path or base_model_id)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    # Case 1: Only evaluate the base model
    if not adapter_path:
        baseline_scores = _score_model(
            base_model, tokenizer, eval_cases, "baseline", 0.0, 100.0, on_progress
        )
        return {"base_model_id": base_model_id, "baseline": baseline_scores}

    # Case 2: Evaluate both base and fine-tuned adapter side-by-side
    if compare_with_base:
        baseline_scores = _score_model(
            base_model, tokenizer, eval_cases, "baseline", 0.0, 50.0, on_progress
        )
        logger.info("Attaching LoRA adapter from %s", adapter_path)
        ft_model = PeftModel.from_pretrained(base_model, adapter_path)
        ft_scores = _score_model(
            ft_model, tokenizer, eval_cases, "fine_tuned", 50.0, 50.0, on_progress
        )

        metric_keys = [
            "trigger_accuracy",
            "valid_json_rate",
            "function_name_accuracy",
            "exact_argument_match",
        ]
        delta = {
            k: round(ft_scores[k] - baseline_scores[k], 4) for k in metric_keys
        }

        summary = {
            "base_model_id": base_model_id,
            "adapter_path": adapter_path,
            "baseline": baseline_scores,
            "fine_tuned": ft_scores,
            "delta": delta,
        }

        # 2. CALL IT HERE (inside compare_with_base right after summary is built)
        chart_file = plot_eval_comparison(
            summary,
            output_path=f"{adapter_path}/eval_comparison.png",
        )
        summary["chart_path"] = chart_file

        logger.info("Comparison summary: %s", summary)
        return summary

    # Case 3: Only evaluate the fine-tuned adapter
    logger.info("Attaching LoRA adapter from %s", adapter_path)
    ft_model = PeftModel.from_pretrained(base_model, adapter_path)
    ft_scores = _score_model(
        ft_model, tokenizer, eval_cases, "fine_tuned", 0.0, 100.0, on_progress
    )
    return {
        "base_model_id": base_model_id,
        "adapter_path": adapter_path,
        "fine_tuned": ft_scores,
    }


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    evaluate()