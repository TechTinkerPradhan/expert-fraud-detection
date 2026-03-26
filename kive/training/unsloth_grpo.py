"""
GRPO fine-tuning module for fraud detection.

Fine-tunes a small open-source model (Qwen2.5-3B-Instruct) using GRPO
with an asymmetric reward function matching the RL environment.

Reward table (same as RL agent):
  Model predicts FRAUD correctly:   +1.5
  Model predicts LEGIT correctly:   +1.0
  Model predicts FRAUD incorrectly: -0.5  (false flag)
  Model predicts LEGIT incorrectly: -2.0  (missed fraud — worst outcome)

Works with or without Unsloth. Falls back to transformers + bitsandbytes.
"""

import json
import re
from pathlib import Path

from kive.data.loader import read_jsonl, write_json
from kive.tracking import WandbTracker

MODEL_OPTIONS = [
    "Qwen/Qwen2.5-3B-Instruct",
    "unsloth/Qwen2.5-3B-Instruct",
    "unsloth/Llama-3.2-3B-Instruct",
]

CLASSIFIER_SYSTEM = """You are an expert recruiter evaluating resumes for expertise fraud.
You are looking for 'ChatGPT experts' — people who used AI to fabricate technical experience.
Respond with EXACTLY: VERDICT: FRAUD or VERDICT: LEGIT, then one sentence of reasoning."""


def load_model(model_name: str, max_seq_length: int = 2048):
    """Load model with LoRA. Tries Unsloth first, falls back to transformers+PEFT."""
    try:
        from unsloth import FastLanguageModel
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=max_seq_length,
            dtype=None,
            load_in_4bit=True,
        )
        model = FastLanguageModel.get_peft_model(
            model, r=16,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            lora_alpha=16, lora_dropout=0, bias="none",
            use_gradient_checkpointing="unsloth",
        )
        print(f"  Model loaded via Unsloth (4-bit + LoRA)")
        return model, tokenizer

    except (ImportError, Exception) as e:
        print(f"  Unsloth not available ({e}), using transformers + PEFT...")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        model = prepare_model_for_kbit_training(model)

        lora_config = LoraConfig(
            r=16, lora_alpha=16, lora_dropout=0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            bias="none", task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
        print(f"  Model loaded via transformers + PEFT (4-bit + LoRA)")
        return model, tokenizer


def _format_resume_text(resume: dict) -> str:
    """Format resume into classifier prompt text."""
    exp = resume.get("experience", [])
    exp_str = "\n".join(
        f"  - {j.get('title')} at {j.get('company')} ({j.get('duration_months', '?')} months)"
        for j in exp
    )
    skills = [s["name"] for s in resume.get("skills", [])[:12]]
    meta = resume.get("profile_metadata", {})
    qa = resume.get("screening_qa", {})

    return f"""Resume to evaluate:

HEADLINE: {resume.get('headline', '')}
SUMMARY: {resume.get('summary', '')}

EXPERIENCE:
{exp_str}

SKILLS: {', '.join(skills)}

PROFILE METADATA:
- Skills added over: {meta.get('skills_added_over_months', '?')} months
- Completeness: {meta.get('profile_completeness_score', '?')}
- Edit window: {meta.get('edit_burst_days', '?')} days

SCREENING ANSWER:
Q: {qa.get('question', '')}
A: {qa.get('answer', '')}"""


def build_grpo_dataset(scored_jsonl_path: str):
    """Convert scored resumes into GRPO training format."""
    from datasets import Dataset

    resumes = read_jsonl(scored_jsonl_path)
    if not resumes:
        raise FileNotFoundError(f"No data at {scored_jsonl_path}")

    records = []
    for resume in resumes:
        prompt_text = _format_resume_text(resume)
        prompt = [
            {"role": "system", "content": CLASSIFIER_SYSTEM},
            {"role": "user", "content": prompt_text},
        ]
        records.append({
            "prompt": prompt,
            "ground_truth": resume["is_fraud"],
        })

    return Dataset.from_list(records)


def _parse_verdict(text: str) -> bool:
    """Parse VERDICT: FRAUD or VERDICT: LEGIT from model output."""
    text_upper = text.upper()
    match = re.search(r"VERDICT:\s*(FRAUD|LEGIT)", text_upper)
    if match:
        return match.group(1) == "FRAUD"
    if "FRAUD" in text_upper and "LEGIT" not in text_upper:
        return True
    if "LEGIT" in text_upper and "FRAUD" not in text_upper:
        return False
    return True  # default to fraud (conservative)


def fraud_reward_fn(completions: list, ground_truth: list, **kwargs) -> list:
    """
    Asymmetric reward function — core business logic.

    Rewards:
      Correct FRAUD prediction:  +1.5
      Correct LEGIT prediction:  +1.0
      False flag (wrong FRAUD):  -0.5
      Missed fraud (wrong LEGIT): -2.0  <- worst outcome
    """
    rewards = []
    for completion, is_fraud in zip(completions, ground_truth):
        if isinstance(completion, list):
            text = completion[-1]["content"] if completion else ""
        elif isinstance(completion, dict):
            text = completion.get("content", str(completion))
        else:
            text = str(completion)

        predicted_fraud = _parse_verdict(text)

        if predicted_fraud and is_fraud:
            reward = 1.5
        elif not predicted_fraud and not is_fraud:
            reward = 1.0
        elif predicted_fraud and not is_fraud:
            reward = -0.5
        else:
            reward = -2.0

        rewards.append(reward)

    return rewards


def train_grpo(
    model_name: str = "Qwen/Qwen2.5-3B-Instruct",
    train_path: str = "data/scored_train.jsonl",
    output_dir: str = "models/grpo_fraud_detector",
    n_epochs: int = 3,
    batch_size: int = 2,
    group_size: int = 2,
    wandb_tracker: WandbTracker = None,
):
    """Full GRPO training loop with W&B logging."""
    from trl import GRPOConfig, GRPOTrainer
    import torch

    print(f"\n{'='*55}")
    print(f"  GRPO TRAINING")
    print(f"  Model: {model_name}")
    print(f"{'='*55}")

    # Load model with LoRA
    print("\n  Loading model...")
    model, tokenizer = load_model(model_name)

    # Build dataset
    print("  Building dataset...")
    dataset = build_grpo_dataset(train_path)
    print(f"  Dataset size: {len(dataset)}")

    # Configure GRPO
    training_args = GRPOConfig(
        output_dir=output_dir,
        num_train_epochs=n_epochs,
        per_device_train_batch_size=batch_size,
        num_generations=group_size,
        max_completion_length=128,
        max_prompt_length=1536,
        logging_steps=1,
        save_steps=50,
        save_total_limit=2,
        report_to="wandb" if (wandb_tracker and wandb_tracker.active) else "none",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        gradient_accumulation_steps=4,
        learning_rate=5e-6,
        warmup_ratio=0.1,
        gradient_checkpointing=True,
    )

    def reward_fn(completions, **kwargs):
        gt = kwargs.get("ground_truth", [])
        return fraud_reward_fn(completions, gt)

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[reward_fn],
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    print("  Starting training...")
    train_result = trainer.train()

    # Save model
    print(f"  Saving model to {output_dir}...")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save training log
    training_log = {
        "model_name": model_name,
        "n_epochs": n_epochs,
        "batch_size": batch_size,
        "group_size": group_size,
        "train_loss": getattr(train_result, "training_loss", None),
        "log_history": [
            {k: v for k, v in entry.items() if isinstance(v, (int, float, str, bool))}
            for entry in trainer.state.log_history
        ],
    }
    write_json(training_log, "data/grpo_training_log.json")

    print(f"  Training complete. Loss: {training_log.get('train_loss', 'N/A')}")
    return model, tokenizer


def evaluate_grpo_model(
    model_path: str = "models/grpo_fraud_detector",
    test_path: str = "data/scored_test.jsonl",
    wandb_tracker: WandbTracker = None,
) -> dict:
    """Run the fine-tuned model on test set, return metrics dict."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    print(f"\n  Evaluating GRPO model from {model_path}...")

    test_data = read_jsonl(test_path)
    if not test_data:
        print(f"  ERROR: {test_path} not found")
        return {}

    # Load fine-tuned model
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Try loading as PEFT model
    try:
        # Check if this is a LoRA adapter
        adapter_config = Path(model_path) / "adapter_config.json"
        if adapter_config.exists():
            import json
            with open(adapter_config) as f:
                config = json.load(f)
            base_model_name = config.get("base_model_name_or_path", "Qwen/Qwen2.5-3B-Instruct")

            bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_name, quantization_config=bnb_config,
                device_map="auto", trust_remote_code=True,
            )
            model = PeftModel.from_pretrained(base_model, model_path)
        else:
            bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
            model = AutoModelForCausalLM.from_pretrained(
                model_path, quantization_config=bnb_config,
                device_map="auto", trust_remote_code=True,
            )
    except Exception as e:
        print(f"  Error loading model: {e}")
        return {}

    model.eval()

    tp = fp = tn = fn = 0

    for i, resume in enumerate(test_data):
        prompt_text = _format_resume_text(resume)
        messages = [
            {"role": "system", "content": CLASSIFIER_SYSTEM},
            {"role": "user", "content": prompt_text},
        ]

        input_ids = tokenizer.apply_chat_template(
            messages, return_tensors="pt", add_generation_prompt=True
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                max_new_tokens=128,
                temperature=0.1,
                do_sample=True,
            )
        response = tokenizer.decode(outputs[0][input_ids.shape[1]:], skip_special_tokens=True)
        predicted_fraud = _parse_verdict(response)
        is_fraud = resume["is_fraud"]

        if predicted_fraud and is_fraud:
            tp += 1
        elif predicted_fraud and not is_fraud:
            fp += 1
        elif not predicted_fraud and not is_fraud:
            tn += 1
        else:
            fn += 1

        if (i + 1) % 5 == 0:
            print(f"    {i+1}/{len(test_data)} evaluated")

    n_total = tp + fp + tn + fn
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (tp + tn) / n_total if n_total > 0 else 0

    metrics = {
        "accuracy": accuracy, "precision": precision,
        "recall": recall, "f1": f1,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "miss_rate": fn / max(tp + fn, 1),
    }

    write_json(metrics, "data/grpo_metrics.json")

    print(f"\n  GRPO Evaluation Results:")
    print(f"    Accuracy:  {accuracy:.1%}")
    print(f"    Precision: {precision:.1%}")
    print(f"    Recall:    {recall:.1%}")
    print(f"    F1:        {f1:.1%}")
    print(f"    Miss rate: {metrics['miss_rate']:.1%}")

    if wandb_tracker:
        try:
            wandb_tracker.log_metrics(0, {
                "grpo_accuracy": accuracy, "grpo_precision": precision,
                "grpo_recall": recall, "grpo_f1": f1,
                "grpo_miss_rate": metrics["miss_rate"],
            })
        except Exception:
            pass

    return metrics


if __name__ == "__main__":
    import argparse
    from dotenv import load_dotenv
    load_dotenv()

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--train-path", default="data/scored_train.jsonl")
    parser.add_argument("--output-dir", default="models/grpo_fraud_detector")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()

    tracker = WandbTracker(run_name="grpo-training")

    if args.evaluate_only:
        evaluate_grpo_model(args.output_dir, wandb_tracker=tracker)
    else:
        train_grpo(
            model_name=args.model,
            train_path=args.train_path,
            output_dir=args.output_dir,
            n_epochs=args.epochs,
            wandb_tracker=tracker,
        )
        evaluate_grpo_model(args.output_dir, wandb_tracker=tracker)

    tracker.finish()
