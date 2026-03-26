"""
Unified evaluation pipeline — compares all systems on the same test set.
"""

import json
from pathlib import Path

from kive.data.loader import read_jsonl, read_json, write_json
from kive.agents.rl import QAgent, FraudEnv, evaluate as rl_evaluate
from kive.eval.human import compute_human_metrics
from kive.tracking import WandbTracker


def run_full_evaluation(tracker: WandbTracker = None) -> dict:
    """
    Run unified evaluation across all systems.

    Returns a comparison dict with metrics for each system.
    """
    print("\n" + "=" * 55)
    print("  UNIFIED EVALUATION")
    print("=" * 55)

    comparison = {
        "rl_agent": None,
        "llm_base": None,
        "llm_grpo": None,
        "human": None,
    }

    # 1. RL Agent evaluation
    scored_test = read_jsonl("data/scored_test.jsonl")
    rl_agent_path = "data/rl_agent.json"

    if scored_test and Path(rl_agent_path).exists():
        print("\n  [1/4] Evaluating RL Agent...")
        agent = QAgent(obs_dim=6, n_actions=3)
        agent.load(rl_agent_path)
        env = FraudEnv(scored_test)
        metrics = rl_evaluate(env, agent, len(scored_test))
        comparison["rl_agent"] = {
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "miss_rate": metrics["miss_rate"],
            "tp": metrics["tp"], "fp": metrics["fp"],
            "tn": metrics["tn"], "fn": metrics["fn"],
        }
        print(f"    Accuracy: {metrics['accuracy']:.1%} | F1: {metrics['f1']:.1%} | Miss rate: {metrics['miss_rate']:.1%}")
    else:
        print("\n  [1/4] RL Agent — skipped (no model or scored data)")

    # 2. LLM Base classifier
    llm_metrics = read_json("data/llm_metrics.json")
    if llm_metrics:
        print("  [2/4] LLM Base classifier — loading cached metrics...")
        comparison["llm_base"] = {
            k: llm_metrics[k] for k in ["accuracy", "precision", "recall", "f1", "miss_rate",
                                          "tp", "fp", "tn", "fn"]
            if k in llm_metrics
        }
        print(f"    Accuracy: {llm_metrics['accuracy']:.1%} | F1: {llm_metrics['f1']:.1%}")
    else:
        # Run evaluation if test data exists
        test_data = read_jsonl("data/test.jsonl")
        if test_data:
            print("  [2/4] Running LLM Base classifier evaluation...")
            from kive.training.dpo import evaluate_classifier
            llm_metrics = evaluate_classifier(tracker=tracker)
            if llm_metrics:
                comparison["llm_base"] = {
                    k: llm_metrics[k] for k in ["accuracy", "precision", "recall", "f1", "miss_rate",
                                                  "tp", "fp", "tn", "fn"]
                    if k in llm_metrics
                }
        else:
            print("  [2/4] LLM Base — skipped (no test data)")

    # 3. GRPO model
    grpo_metrics = read_json("data/grpo_metrics.json")
    if grpo_metrics:
        print("  [3/4] GRPO model — loading cached metrics...")
        comparison["llm_grpo"] = {
            k: grpo_metrics[k] for k in ["accuracy", "precision", "recall", "f1", "miss_rate",
                                           "tp", "fp", "tn", "fn"]
            if k in grpo_metrics
        }
        print(f"    Accuracy: {grpo_metrics['accuracy']:.1%} | F1: {grpo_metrics['f1']:.1%}")
    else:
        print("  [3/4] GRPO model — not yet trained")

    # 4. Human labels
    test_data = read_jsonl("data/test.jsonl")
    human_labels = read_json("data/human_labels.json")
    human_metrics = read_json("data/human_metrics.json")

    if human_metrics:
        print("  [4/4] Human — loading cached metrics...")
        comparison["human"] = {
            k: human_metrics[k] for k in ["accuracy", "precision", "recall", "f1", "miss_rate",
                                            "tp", "fp", "tn", "fn"]
            if k in human_metrics
        }
    elif human_labels and test_data:
        print("  [4/4] Computing human metrics...")
        hm = compute_human_metrics(test_data, human_labels)
        if hm:
            comparison["human"] = hm
            write_json(hm, "data/human_metrics.json")
    else:
        print("  [4/4] Human — no labels yet")

    # Save comparison
    write_json(comparison, "data/eval_comparison.json")
    print(f"\n  Comparison saved to data/eval_comparison.json")

    # Print comparison table
    print(f"\n  {'System':<14} {'Accuracy':>10} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Miss Rate':>10}")
    print("  " + "-" * 62)
    for system, metrics in comparison.items():
        if metrics:
            print(f"  {system:<14} {metrics['accuracy']:>9.1%} {metrics['precision']:>9.1%} "
                  f"{metrics['recall']:>7.1%} {metrics['f1']:>7.1%} {metrics['miss_rate']:>9.1%}")
        else:
            print(f"  {system:<14} {'—':>10} {'—':>10} {'—':>8} {'—':>8} {'—':>10}")

    # Find best miss_rate
    active = {k: v for k, v in comparison.items() if v}
    if active:
        best = min(active.items(), key=lambda x: x[1]["miss_rate"])
        print(f"\n  Lowest miss rate: {best[0]} ({best[1]['miss_rate']:.1%})")

    # W&B logging
    if tracker:
        try:
            import pandas as pd
            rows = []
            for system, metrics in comparison.items():
                if metrics:
                    rows.append({"system": system, **metrics})
            if rows:
                df = pd.DataFrame(rows)
                tracker.log_table("eval_comparison", df)
        except Exception:
            pass

    return comparison
