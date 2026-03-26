#!/usr/bin/env python3
"""
run_pipeline.py — Single script to run the entire KIVE pipeline end to end.

Usage:
    python run_pipeline.py --generate --score --train-rl --evaluate
    python run_pipeline.py --train-grpo          # requires GPU + unsloth
    python run_pipeline.py --all                  # everything except GRPO
"""

import argparse
import sys
from pathlib import Path

from kive.tracking import WandbTracker


def main():
    parser = argparse.ArgumentParser(description="KIVE Fraud Detection Pipeline")
    parser.add_argument("--generate", action="store_true", help="Generate synthetic resumes")
    parser.add_argument("--score", action="store_true", help="Score resumes with agentic judge")
    parser.add_argument("--train-rl", action="store_true", help="Train RL agent")
    parser.add_argument("--build-pairs", action="store_true", help="Build DPO training pairs")
    parser.add_argument("--evaluate", action="store_true", help="Run unified evaluation")
    parser.add_argument("--train-grpo", action="store_true", help="Run GRPO fine-tuning (requires GPU)")
    parser.add_argument("--eval-grpo", action="store_true", help="Evaluate GRPO model")
    parser.add_argument("--all", action="store_true", help="Run generate + score + train-rl + evaluate")
    parser.add_argument("--real-data", action="store_true",
                        help="Use real resumes from opensporks/resumes + adversarial fraud")
    parser.add_argument("--n-legit", type=int, default=50)
    parser.add_argument("--n-fraud", type=int, default=50)
    parser.add_argument("--rl-episodes", type=int, default=500)
    parser.add_argument("--grpo-model", type=str, default="unsloth/Qwen2.5-3B-Instruct")
    parser.add_argument("--grpo-epochs", type=int, default=3)
    args = parser.parse_args()

    if args.all:
        args.generate = True
        args.score = True
        args.train_rl = True
        args.build_pairs = True
        args.evaluate = True

    if not any([args.generate, args.score, args.train_rl, args.build_pairs,
                args.evaluate, args.train_grpo, args.eval_grpo]):
        parser.print_help()
        sys.exit(0)

    Path("data").mkdir(exist_ok=True)
    Path("logs").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)

    # Initialize W&B tracker
    tracker = WandbTracker(run_name="kive-pipeline", config=vars(args))

    try:
        if args.generate:
            print("\n" + "=" * 55)
            print("  STAGE 1: DATA GENERATION")
            print("=" * 55)
            from kive.data.generator import generate
            source = "real" if args.real_data else "synthetic"
            n_legit = args.n_legit if not args.real_data else max(args.n_legit, 250)
            n_fraud = args.n_fraud if not args.real_data else max(args.n_fraud, 250)
            generate(n_legit=n_legit, n_fraud=n_fraud, tracker=tracker, source=source)

        if args.score:
            print("\n" + "=" * 55)
            print("  STAGE 2: AGENTIC SCORING")
            print("=" * 55)
            from kive.agents.scorer import score_split
            score_split("train", tracker=tracker)
            score_split("test", tracker=tracker)

        if args.train_rl:
            print("\n" + "=" * 55)
            print("  STAGE 3: RL TRAINING")
            print("=" * 55)
            from kive.agents.rl import train_and_evaluate
            train_and_evaluate(n_episodes=args.rl_episodes, tracker=tracker)

        if args.build_pairs:
            print("\n" + "=" * 55)
            print("  STAGE 4: DPO PAIR BUILDING")
            print("=" * 55)
            from kive.training.dpo import build_dpo_pairs
            build_dpo_pairs(tracker=tracker)

        if args.evaluate:
            print("\n" + "=" * 55)
            print("  STAGE 5: UNIFIED EVALUATION")
            print("=" * 55)
            from kive.eval.pipeline import run_full_evaluation
            run_full_evaluation(tracker=tracker)

        if args.train_grpo:
            print("\n" + "=" * 55)
            print("  STAGE 6: GRPO FINE-TUNING")
            print("=" * 55)
            from kive.training.unsloth_grpo import train_grpo, evaluate_grpo_model
            train_grpo(
                model_name=args.grpo_model,
                n_epochs=args.grpo_epochs,
                wandb_tracker=tracker,
            )
            evaluate_grpo_model(wandb_tracker=tracker)

        if args.eval_grpo:
            from kive.training.unsloth_grpo import evaluate_grpo_model
            evaluate_grpo_model(wandb_tracker=tracker)

    finally:
        tracker.finish()

    print("\n" + "=" * 55)
    print("  PIPELINE COMPLETE")
    print("=" * 55)
    if tracker.url:
        print(f"  W&B run: {tracker.url}")
    print()


if __name__ == "__main__":
    main()
