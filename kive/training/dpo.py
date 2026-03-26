"""
DPO (Direct Preference Optimization) fine-tuning pipeline.

Refactored from finetune_dpo.py. All original logic preserved.
"""

import json
import os
import time
from pathlib import Path

from kive.data.loader import read_jsonl, write_jsonl, write_json
from kive.tracking import WandbTracker


# ---------------------------------------------------------------------------
# DPO pair construction
# ---------------------------------------------------------------------------

CLASSIFIER_SYSTEM = """You are an expert recruiter evaluating resumes for expertise fraud.
You are looking for 'ChatGPT experts' — people who used AI to fabricate technical experience.

Analyze the resume and respond with EXACTLY one of:
  FRAUD — this person has fabricated or grossly overstated their expertise
  LEGIT — this person appears to have genuine experience

Then on the next line, give ONE sentence explaining the single most decisive signal.

Format:
VERDICT: FRAUD or LEGIT
REASON: one sentence"""


def format_classifier_prompt(resume: dict) -> str:
    """Format resume as a plain-text prompt for the classifier."""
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


def build_dpo_pairs(scored_path: str = "data/scored_train.jsonl",
                    output_path: str = "data/dpo_pairs.jsonl",
                    n_pairs: int = 40,
                    tracker: WandbTracker = None):
    """Build DPO training pairs from scored resumes."""
    resumes = read_jsonl(scored_path)
    if not resumes:
        print(f"ERROR: {scored_path} not found. Run scoring first.")
        return

    resumes.sort(key=lambda r: abs(r["agent_scores"]["fraud_score"] - 0.5), reverse=True)
    resumes = resumes[:n_pairs]

    pairs = []
    for resume in resumes:
        is_fraud = resume["is_fraud"]
        scores = resume["agent_scores"]
        meta = resume.get("profile_metadata", {})

        prompt = format_classifier_prompt(resume)

        if is_fraud:
            chosen_verdict = "FRAUD"
            rejected_verdict = "LEGIT"
            chosen_reason = (
                f"The screening answer is generic and polished with no real friction or vendor-specific details, "
                f"and all skills were added in only {meta.get('skills_added_over_months', '?')} months — "
                f"a clear burst pattern consistent with AI-assisted fabrication."
            )
            rejected_reason = (
                f"The candidate demonstrates broad knowledge across multiple technologies "
                f"and presents a coherent career narrative in data engineering."
            )
        else:
            chosen_verdict = "LEGIT"
            rejected_verdict = "FRAUD"
            chosen_reason = (
                f"The screening answer contains specific operational complaints and vendor-specific details "
                f"that are hard to fabricate, and skills show organic accumulation over "
                f"{meta.get('skills_added_over_months', '?')} months."
            )
            rejected_reason = (
                f"The candidate's broad skill set and comprehensive profile raise questions "
                f"about whether the depth of expertise matches the claimed experience."
            )

        pairs.append({
            "system": CLASSIFIER_SYSTEM,
            "prompt": prompt,
            "chosen": f"VERDICT: {chosen_verdict}\nREASON: {chosen_reason}",
            "rejected": f"VERDICT: {rejected_verdict}\nREASON: {rejected_reason}",
            "ground_truth": is_fraud,
            "agent_fraud_score": scores["fraud_score"],
        })

    write_jsonl(pairs, output_path)

    n_fraud_pairs = sum(1 for p in pairs if p["ground_truth"])
    n_legit_pairs = sum(1 for p in pairs if not p["ground_truth"])
    print(f"Built {len(pairs)} DPO pairs -> {output_path}")
    print(f"  Fraud pairs:  {n_fraud_pairs}")
    print(f"  Legit pairs:  {n_legit_pairs}")

    if tracker:
        try:
            import pandas as pd
            tracker.log_metrics(0, {
                "n_dpo_pairs": len(pairs),
                "n_fraud_pairs": n_fraud_pairs,
                "n_legit_pairs": n_legit_pairs,
            })
            df = pd.DataFrame([{
                "ground_truth": p["ground_truth"],
                "chosen": p["chosen"][:100],
                "rejected": p["rejected"][:100],
                "fraud_score": p["agent_fraud_score"],
            } for p in pairs[:20]])
            tracker.log_table("dpo_pairs_sample", df)
        except Exception:
            pass

    return pairs


# ---------------------------------------------------------------------------
# LLM classifier evaluation (base model)
# ---------------------------------------------------------------------------

def evaluate_classifier(model_id: str = None,
                        test_path: str = "data/test.jsonl",
                        tracker: WandbTracker = None) -> dict:
    """Evaluate classifier on test set. Uses heuristic if no API key."""
    import urllib.request

    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    model = model_id or "claude-sonnet-4-20250514"

    test_data = read_jsonl(test_path)
    if not test_data:
        print(f"ERROR: {test_path} not found")
        return {}

    use_api = bool(api_key)

    if use_api:
        print(f"\nEvaluating {len(test_data)} test candidates with {model}...")
    else:
        print(f"\nEvaluating {len(test_data)} test candidates with heuristic classifier...")

    results = []
    for i, resume in enumerate(test_data):
        if use_api:
            prompt = format_classifier_prompt(resume)
            payload = {
                "model": model,
                "max_tokens": 100,
                "system": CLASSIFIER_SYSTEM,
                "messages": [{"role": "user", "content": prompt}]
            }
            headers = {
                "Content-Type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01"
            }
            try:
                req = urllib.request.Request(
                    "https://api.anthropic.com/v1/messages",
                    data=json.dumps(payload).encode(),
                    headers=headers, method="POST"
                )
                with urllib.request.urlopen(req, timeout=20) as resp:
                    data = json.loads(resp.read())
                    response_text = data["content"][0]["text"].strip().upper()
                    predicted_fraud = "FRAUD" in response_text.split("\n")[0]
            except Exception as e:
                print(f"  Error on candidate {i}: {e}")
                predicted_fraud = None
            time.sleep(0.3)
        else:
            # Heuristic classifier fallback
            from kive.agents.scorer import heuristic_score
            scores = heuristic_score(resume)
            predicted_fraud = scores["fraud_score"] > 0.5

        results.append({
            "candidate_id": resume["candidate_id"],
            "is_fraud": resume["is_fraud"],
            "predicted_fraud": predicted_fraud,
            "correct": predicted_fraud == resume["is_fraud"] if predicted_fraud is not None else None,
        })

        if (i + 1) % 5 == 0:
            print(f"  {i+1}/{len(test_data)} evaluated")

    valid = [r for r in results if r["correct"] is not None]
    tp = sum(1 for r in valid if r["predicted_fraud"] and r["is_fraud"])
    fp = sum(1 for r in valid if r["predicted_fraud"] and not r["is_fraud"])
    tn = sum(1 for r in valid if not r["predicted_fraud"] and not r["is_fraud"])
    fn = sum(1 for r in valid if not r["predicted_fraud"] and r["is_fraud"])

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy  = (tp + tn) / len(valid) if valid else 0

    metrics = {
        "model": model if use_api else "heuristic",
        "accuracy": accuracy, "precision": precision,
        "recall": recall, "f1": f1,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "miss_rate": fn / max(tp + fn, 1),
    }

    write_json(metrics, "data/llm_metrics.json")

    print(f"\n  Accuracy:  {accuracy:.1%}")
    print(f"  Precision: {precision:.1%}")
    print(f"  Recall:    {recall:.1%}")
    print(f"  F1:        {f1:.1%}")
    print(f"  Miss rate: {metrics['miss_rate']:.1%}")

    if tracker:
        try:
            tracker.log_metrics(0, {
                "llm_accuracy": accuracy,
                "llm_precision": precision,
                "llm_recall": recall,
                "llm_f1": f1,
                "llm_miss_rate": metrics["miss_rate"],
            })
        except Exception:
            pass

    return metrics
