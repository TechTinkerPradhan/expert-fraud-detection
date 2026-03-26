#!/usr/bin/env python3
"""
run_ablation.py — Ablation study comparing all fraud detection systems.

Systems:
  1. Big LLM Multi-Agent   (Gemini 2.5 Flash via API)
  2. Small LLM Multi-Agent (Qwen2.5-3B-Instruct, local GPU, base)
  3. Small LLM Fine-tuned  (Qwen2.5-3B + LoRA/GRPO)
  4. RL Agent              (Q-learning on heuristic scores)
  5. Heuristic baseline    (rule-based, no LLM)

Usage:
    # Run everything except fine-tuning
    python run_ablation.py --gemini --local-llm --rl --heuristic

    # Run just Gemini (fast, API-based)
    python run_ablation.py --gemini

    # Run fine-tuning + evaluation (requires GPU)
    python run_ablation.py --finetune --eval-finetune

    # Full ablation
    python run_ablation.py --all

    # Compare results only (all scoring already done)
    python run_ablation.py --compare
"""

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from kive.data.loader import read_jsonl, read_json, write_json
from kive.tracking import WandbTracker


def ensure_data():
    """Make sure base data exists."""
    if not Path("data/test.jsonl").exists():
        print("No data found. Generating...")
        from kive.data.generator import generate
        generate()
    if not Path("data/scored_test.jsonl").exists():
        print("No scored data. Scoring with heuristic...")
        from kive.agents.scorer import score_split
        score_split("train")
        score_split("test")


def run_gemini(tracker=None):
    """Ablation 1: Big LLM (Gemini) multi-agent."""
    print("\n" + "=" * 60)
    print("  ABLATION: Big LLM Multi-Agent (Gemini 2.5 Flash)")
    print("=" * 60)
    from kive.agents.gemini_scorer import score_split_gemini, compute_gemini_metrics
    score_split_gemini("test", model="gemini-2.5-flash", tracker=tracker)
    metrics = compute_gemini_metrics("test")
    write_json(metrics, "data/ablation_gemini.json")
    return metrics


def run_local_llm(model_name="unsloth/Qwen2.5-3B-Instruct", tracker=None):
    """Ablation 2: Small LLM multi-agent (local, base model)."""
    print("\n" + "=" * 60)
    print(f"  ABLATION: Small LLM Multi-Agent ({model_name})")
    print("=" * 60)
    from kive.agents.local_llm_scorer import score_split_local, compute_local_metrics
    score_split_local("test", model_name=model_name, tracker=tracker)
    metrics = compute_local_metrics("test")
    write_json(metrics, "data/ablation_local_llm.json")
    return metrics


def run_finetune(model_name="unsloth/Qwen2.5-3B-Instruct", tracker=None):
    """Ablation 3: Fine-tune small LLM with GRPO."""
    print("\n" + "=" * 60)
    print(f"  ABLATION: LoRA/GRPO Fine-tuning ({model_name})")
    print("=" * 60)
    from kive.training.unsloth_grpo import train_grpo
    train_grpo(model_name=model_name, wandb_tracker=tracker)


def run_eval_finetune(tracker=None):
    """Evaluate the fine-tuned model."""
    print("\n" + "=" * 60)
    print("  ABLATION: Evaluating Fine-tuned Model")
    print("=" * 60)
    from kive.training.unsloth_grpo import evaluate_grpo_model
    metrics = evaluate_grpo_model(wandb_tracker=tracker)
    write_json(metrics, "data/ablation_finetune.json")
    return metrics


def run_rl(tracker=None):
    """Ablation 4: RL Agent."""
    print("\n" + "=" * 60)
    print("  ABLATION: RL Agent (Q-learning)")
    print("=" * 60)
    from kive.agents.rl import train_and_evaluate
    metrics = train_and_evaluate(tracker=tracker)
    write_json(metrics, "data/ablation_rl.json")
    return metrics


def run_heuristic(tracker=None):
    """Ablation 5: Heuristic baseline."""
    print("\n" + "=" * 60)
    print("  ABLATION: Heuristic Baseline")
    print("=" * 60)
    scored = read_jsonl("data/scored_test.jsonl")
    if not scored:
        print("  No scored test data.")
        return {}

    tp = sum(1 for r in scored if r["agent_scores"]["fraud_score"] > 0.5 and r["is_fraud"])
    fp = sum(1 for r in scored if r["agent_scores"]["fraud_score"] > 0.5 and not r["is_fraud"])
    tn = sum(1 for r in scored if r["agent_scores"]["fraud_score"] <= 0.5 and not r["is_fraud"])
    fn = sum(1 for r in scored if r["agent_scores"]["fraud_score"] <= 0.5 and r["is_fraud"])

    n = tp + fp + tn + fn
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    metrics = {
        "accuracy": (tp + tn) / n if n > 0 else 0,
        "precision": precision, "recall": recall, "f1": f1,
        "miss_rate": fn / max(tp + fn, 1),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }
    write_json(metrics, "data/ablation_heuristic.json")
    print(f"  Accuracy: {metrics['accuracy']:.1%} | F1: {metrics['f1']:.1%} | Miss rate: {metrics['miss_rate']:.1%}")
    return metrics


def compare_all():
    """Load all ablation results and produce comparison."""
    print("\n" + "=" * 60)
    print("  ABLATION COMPARISON")
    print("=" * 60)

    systems = {
        "Gemini Multi-Agent": read_json("data/ablation_gemini.json"),
        "Qwen-3B Multi-Agent": read_json("data/ablation_local_llm.json"),
        "Qwen-3B LoRA/GRPO": read_json("data/ablation_finetune.json") or read_json("data/grpo_metrics.json"),
        "RL Agent": read_json("data/ablation_rl.json") or read_json("data/rl_metrics.json"),
        "Heuristic": read_json("data/ablation_heuristic.json"),
    }

    # Print table
    header = f"  {'System':<22} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'Miss%':>7}"
    print(header)
    print("  " + "-" * 60)

    for name, m in systems.items():
        if m:
            print(f"  {name:<22} {m['accuracy']:>6.1%} {m['precision']:>6.1%} "
                  f"{m['recall']:>6.1%} {m['f1']:>6.1%} {m['miss_rate']:>6.1%}")
        else:
            print(f"  {name:<22} {'—':>7} {'—':>7} {'—':>7} {'—':>7} {'—':>7}")

    # Find best miss rate
    active = {k: v for k, v in systems.items() if v}
    if active:
        best = min(active.items(), key=lambda x: x[1]["miss_rate"])
        print(f"\n  Best miss rate: {best[0]} ({best[1]['miss_rate']:.1%})")

        best_f1 = max(active.items(), key=lambda x: x[1]["f1"])
        print(f"  Best F1:        {best_f1[0]} ({best_f1[1]['f1']:.1%})")

    # Save comparison
    write_json(systems, "data/ablation_comparison.json")
    print(f"\n  Saved to data/ablation_comparison.json")

    return systems


def main():
    parser = argparse.ArgumentParser(description="KIVE Ablation Study")
    parser.add_argument("--gemini", action="store_true", help="Run Gemini multi-agent scoring")
    parser.add_argument("--local-llm", action="store_true", help="Run local Qwen-3B multi-agent scoring")
    parser.add_argument("--finetune", action="store_true", help="Fine-tune Qwen-3B with GRPO")
    parser.add_argument("--eval-finetune", action="store_true", help="Evaluate fine-tuned model")
    parser.add_argument("--rl", action="store_true", help="Train + evaluate RL agent")
    parser.add_argument("--heuristic", action="store_true", help="Run heuristic baseline")
    parser.add_argument("--compare", action="store_true", help="Compare all available results")
    parser.add_argument("--all", action="store_true", help="Run all ablations (except fine-tuning)")
    parser.add_argument("--model", default="unsloth/Qwen2.5-3B-Instruct", help="Small LLM model name")
    args = parser.parse_args()

    if args.all:
        args.gemini = True
        args.rl = True
        args.heuristic = True
        args.compare = True
        # local-llm and finetune excluded from --all (need GPU confirmation)

    if not any([args.gemini, args.local_llm, args.finetune, args.eval_finetune,
                args.rl, args.heuristic, args.compare]):
        parser.print_help()
        sys.exit(0)

    # Ensure base data exists
    ensure_data()

    tracker = WandbTracker(run_name="kive-ablation")

    try:
        if args.heuristic:
            run_heuristic(tracker)

        if args.rl:
            run_rl(tracker)

        if args.gemini:
            run_gemini(tracker)

        if args.local_llm:
            run_local_llm(model_name=args.model, tracker=tracker)

        if args.finetune:
            run_finetune(model_name=args.model, tracker=tracker)

        if args.eval_finetune:
            run_eval_finetune(tracker)

        if args.compare:
            compare_all()

    finally:
        tracker.finish()

    print("\n  Done.")


if __name__ == "__main__":
    main()
