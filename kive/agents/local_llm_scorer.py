"""
Local small LLM multi-agent scorer — Qwen2.5-3B-Instruct via Unsloth.

Same multi-agent pipeline as gemini_scorer.py but running locally on GPU.
This gives us the "small LLM multi-agent" baseline in our ablation study.

The multi-agent flow is identical:
  Agent 1: Screening Answer Analyst
  Agent 2: Temporal Pattern Detector
  Agent 3: Skill Coherence Checker
  Agent 4: Synthesizer
"""

import json

from kive.data.loader import read_jsonl, write_jsonl
from kive.agents.scorer import format_resume_for_judge, heuristic_score
from kive.agents.gemini_scorer import (
    SCREENING_AGENT_SYSTEM,
    TEMPORAL_AGENT_SYSTEM,
    COHERENCE_AGENT_SYSTEM,
    SYNTHESIZER_SYSTEM,
)
from kive.tracking import WandbTracker


# ---------------------------------------------------------------------------
# Model singleton (avoid reloading for every resume)
# ---------------------------------------------------------------------------

_model = None
_tokenizer = None


def get_model(model_name: str = "Qwen/Qwen2.5-3B-Instruct"):
    """Load model once and cache in module globals."""
    global _model, _tokenizer
    if _model is not None:
        return _model, _tokenizer

    print(f"  Loading local model: {model_name}...")

    # Try Unsloth first (faster), fall back to transformers
    try:
        from unsloth import FastLanguageModel
        _model, _tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=2048,
            dtype=None,
            load_in_4bit=True,
        )
        FastLanguageModel.for_inference(_model)
        print(f"  Model loaded via Unsloth (4-bit)")
    except (ImportError, Exception):
        print("  Unsloth not available, using transformers + bitsandbytes...")
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        import torch

        _tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        _model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        print(f"  Model loaded via transformers (4-bit)")

    return _model, _tokenizer


def _call_local_llm(system_prompt: str, user_prompt: str,
                    model_name: str = "Qwen/Qwen2.5-3B-Instruct",
                    max_new_tokens: int = 400) -> str:
    """Run inference on the local small LLM."""
    model, tokenizer = get_model(model_name)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    input_ids = tokenizer.apply_chat_template(
        messages, return_tensors="pt", add_generation_prompt=True
    ).to(model.device)

    outputs = model.generate(
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        temperature=0.2,
        do_sample=True,
        top_p=0.9,
    )
    response = tokenizer.decode(outputs[0][input_ids.shape[1]:], skip_special_tokens=True)
    return response


def _parse_json_response(raw: str) -> dict:
    """Try to extract JSON from model output."""
    raw = raw.strip()
    # Strip markdown fences
    if "```" in raw:
        parts = raw.split("```")
        for part in parts:
            part = part.strip()
            if part.startswith("json"):
                part = part[4:].strip()
            try:
                return json.loads(part)
            except json.JSONDecodeError:
                continue
    # Try direct parse
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # Try to find JSON object in text
    start = raw.find("{")
    end = raw.rfind("}") + 1
    if start >= 0 and end > start:
        try:
            return json.loads(raw[start:end])
        except json.JSONDecodeError:
            pass
    return {}


# ---------------------------------------------------------------------------
# Multi-agent scoring pipeline (local)
# ---------------------------------------------------------------------------

def local_llm_multi_agent_score(resume: dict,
                                 model_name: str = "Qwen/Qwen2.5-3B-Instruct") -> dict:
    """
    Run the multi-agent pipeline on one resume using local small LLM.
    Same 4-agent structure as the Gemini version.
    """
    formatted = format_resume_for_judge(resume)
    meta = resume.get("profile_metadata", {})

    # Agent 1: Screening
    try:
        raw1 = _call_local_llm(SCREENING_AGENT_SYSTEM, formatted, model_name=model_name)
        a1 = _parse_json_response(raw1)
        if "screening_specificity" not in a1:
            a1 = {"screening_specificity": 0.5, "evidence": "parse failed"}
    except Exception as e:
        print(f"    Agent 1 failed: {e}")
        a1 = {"screening_specificity": 0.5, "evidence": "agent failed"}

    # Agent 2: Temporal
    try:
        raw2 = _call_local_llm(TEMPORAL_AGENT_SYSTEM, formatted, model_name=model_name)
        a2 = _parse_json_response(raw2)
        if "temporal_consistency" not in a2:
            a2 = {"temporal_consistency": 0.5, "evidence": "parse failed"}
    except Exception as e:
        print(f"    Agent 2 failed: {e}")
        a2 = {"temporal_consistency": 0.5, "evidence": "agent failed"}

    # Agent 3: Coherence
    try:
        raw3 = _call_local_llm(COHERENCE_AGENT_SYSTEM, formatted, model_name=model_name)
        a3 = _parse_json_response(raw3)
        if "skill_coherence" not in a3:
            a3 = {"skill_coherence": 0.5, "evidence": "parse failed"}
    except Exception as e:
        print(f"    Agent 3 failed: {e}")
        a3 = {"skill_coherence": 0.5, "evidence": "agent failed"}

    # Agent 4: Synthesizer
    synthesis_prompt = f"""Sub-agent assessments:
- Screening specificity: {a1.get('screening_specificity', 0.5)} — {a1.get('evidence', '')}
- Temporal consistency: {a2.get('temporal_consistency', 0.5)} — {a2.get('evidence', '')}
- Skill coherence: {a3.get('skill_coherence', 0.5)} — {a3.get('evidence', '')}

Profile metadata:
- Skills added over: {meta.get('skills_added_over_months', '?')} months
- Profile completeness: {meta.get('profile_completeness_score', '?')}
- Edit burst window: {meta.get('edit_burst_days', '?')} days

Original resume:
{formatted}

Produce your final fraud assessment as JSON."""

    try:
        raw4 = _call_local_llm(SYNTHESIZER_SYSTEM, synthesis_prompt, model_name=model_name,
                                max_new_tokens=500)
        result = _parse_json_response(raw4)
        if "fraud_score" not in result:
            raise ValueError("Missing fraud_score in synthesizer output")
    except Exception as e:
        print(f"    Synthesizer failed: {e}")
        ss = float(a1.get("screening_specificity", 0.5))
        tc = float(a2.get("temporal_consistency", 0.5))
        sc = float(a3.get("skill_coherence", 0.5))
        completeness = meta.get("profile_completeness_score", 0.8)
        pn = 1.0 - completeness
        burst = min(1, meta.get("edit_burst_days", 7) / 200)
        fraud = 1.0 - (ss * 0.35 + tc * 0.25 + sc * 0.15 + pn * 0.15 + 0.1 * burst)
        result = {
            "screening_specificity": ss,
            "temporal_consistency": tc,
            "skill_coherence": sc,
            "profile_naturalness": round(pn, 4),
            "fraud_score": round(fraud, 4),
            "top_red_flag": "synthesizer failed, using sub-scores",
            "reasoning": "Fallback computation from sub-agent scores.",
        }

    # Ensure all fields
    for field in ["screening_specificity", "temporal_consistency", "skill_coherence",
                   "profile_naturalness", "fraud_score", "top_red_flag", "reasoning"]:
        if field not in result:
            result[field] = 0.5 if field != "top_red_flag" and field != "reasoning" else "unknown"

    return result


# ---------------------------------------------------------------------------
# Batch scoring
# ---------------------------------------------------------------------------

def score_split_local(split: str = "test",
                      model_name: str = "Qwen/Qwen2.5-3B-Instruct",
                      tracker: WandbTracker = None) -> list:
    """Score all resumes in a split using local small LLM multi-agent pipeline."""
    input_path = f"data/{split}.jsonl"
    output_path = f"data/local_scored_{split}.jsonl"

    resumes = read_jsonl(input_path)
    if not resumes:
        print(f"ERROR: {input_path} not found.")
        return []

    print(f"\nScoring {len(resumes)} resumes with local LLM multi-agent ({model_name})...")

    scored = []
    for i, resume in enumerate(resumes):
        label = "FRAUD" if resume["is_fraud"] else "LEGIT"
        print(f"  [{i+1}/{len(resumes)}] {label} candidate {resume['candidate_id']}...", end=" ")

        try:
            scores = local_llm_multi_agent_score(resume, model_name=model_name)
        except Exception as e:
            print(f"FAILED ({e}), using heuristic")
            scores = heuristic_score(resume)

        fs = scores.get("fraud_score", 0.5)
        print(f"fraud_score={fs:.3f}")

        result = {**resume, "agent_scores": scores, "scorer": f"local_{model_name}"}
        scored.append(result)

    write_jsonl(scored, output_path)

    correct = sum(
        1 for r in scored
        if (r["agent_scores"]["fraud_score"] > 0.5) == r["is_fraud"]
    )
    accuracy = correct / len(scored) if scored else 0
    print(f"\nLocal LLM scored {len(scored)} resumes -> {output_path}")
    print(f"Accuracy at 0.5 threshold: {accuracy:.1%}")

    if tracker:
        try:
            tracker.log_metrics(0, {f"local_llm_{split}_accuracy": accuracy})
        except Exception:
            pass

    return scored


def compute_local_metrics(split: str = "test") -> dict:
    """Compute classification metrics from locally-scored data."""
    scored = read_jsonl(f"data/local_scored_{split}.jsonl")
    if not scored:
        return {}

    tp = sum(1 for r in scored if r["agent_scores"]["fraud_score"] > 0.5 and r["is_fraud"])
    fp = sum(1 for r in scored if r["agent_scores"]["fraud_score"] > 0.5 and not r["is_fraud"])
    tn = sum(1 for r in scored if r["agent_scores"]["fraud_score"] <= 0.5 and not r["is_fraud"])
    fn = sum(1 for r in scored if r["agent_scores"]["fraud_score"] <= 0.5 and r["is_fraud"])

    n = tp + fp + tn + fn
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        "accuracy": (tp + tn) / n if n > 0 else 0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "miss_rate": fn / max(tp + fn, 1),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }
