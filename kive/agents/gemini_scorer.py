"""
Gemini-based multi-agent scorer — "Big LLM" ablation.

Uses the same agentic judge pipeline as scorer.py but backed by Gemini 2.5 Flash.
This gives us the "big LLM multi-agent" baseline in our ablation study.

The multi-agent flow:
  Agent 1: Screening Answer Analyst  → screening_specificity score
  Agent 2: Temporal Pattern Detector → temporal_consistency score
  Agent 3: Skill Coherence Checker   → skill_coherence score
  Agent 4: Synthesizer               → combines sub-scores → final fraud_score
"""

import json
import os
import time
import urllib.request
from pathlib import Path

from kive.data.loader import read_jsonl, write_jsonl
from kive.agents.scorer import format_resume_for_judge, heuristic_score
from kive.tracking import WandbTracker


# ---------------------------------------------------------------------------
# Gemini API caller
# ---------------------------------------------------------------------------

def _call_gemini(system_prompt: str, user_prompt: str,
                 model: str = "gemini-2.5-flash",
                 max_retries: int = 3) -> str:
    """Call Gemini API via REST and return text response."""
    api_key = os.environ.get("GOOGLE_API_KEY", "")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not set")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"

    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 600,
        },
    }

    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read())
                return data["candidates"][0]["content"]["parts"][0]["text"]
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            print(f"    Gemini retry {attempt+1}/{max_retries}: {e}")
            time.sleep(2 ** attempt)


# ---------------------------------------------------------------------------
# Sub-agent prompts (multi-agent decomposition)
# ---------------------------------------------------------------------------

SCREENING_AGENT_SYSTEM = """You are a screening answer analyst. Your ONLY job is to evaluate
whether a candidate's screening answer reveals genuine hands-on experience or reads like
AI-generated documentation copy-paste.

Genuine answers have: specific tool versions, error codes, complaints about vendor quirks,
stories about things that went WRONG, concrete numbers (latencies, row counts, timeouts).

Fabricated answers have: generic "best practices" language, no specific failures,
sounds like a textbook or documentation summary, buzzword-heavy without substance.

Return ONLY valid JSON:
{"screening_specificity": float (0-1, 1=genuine, 0=fabricated), "evidence": "one sentence"}"""

TEMPORAL_AGENT_SYSTEM = """You are a temporal pattern analyst. Your ONLY job is to evaluate
whether a candidate's career and skill acquisition timeline is organic or fabricated.

Organic patterns: skills added gradually over years, endorsements vary wildly, career has
lateral moves, gaps, and natural progression. Edit history is spread over months/years.

Fabricated patterns: 15+ skills all added in < 6 months, endorsement counts suspiciously
uniform, career looks like a keyword-stuffed job posting, all edits in a burst of days.

Return ONLY valid JSON:
{"temporal_consistency": float (0-1, 1=organic, 0=fabricated), "evidence": "one sentence"}"""

COHERENCE_AGENT_SYSTEM = """You are a skill coherence analyst. Your ONLY job is to evaluate
whether a candidate's skills, experience descriptions, and endorsements form a coherent
picture of a real professional or look like keyword-stuffing.

Coherent profiles: endorsement counts vary naturally (some skills popular, others niche),
job descriptions mention specific projects/tools/failures, not every skill is "expert level".

Incoherent profiles: endorsements are suspiciously uniform, job descriptions are generic
and interchangeable, claims expertise in competing/unrelated technologies simultaneously.

Return ONLY valid JSON:
{"skill_coherence": float (0-1, 1=coherent, 0=incoherent), "evidence": "one sentence"}"""

SYNTHESIZER_SYSTEM = """You are the final fraud assessment synthesizer. You receive three
sub-assessments from specialist analysts and must produce a final fraud determination.

The sub-scores are:
- screening_specificity: how genuine the screening answer is (1=genuine, 0=fake)
- temporal_consistency: how organic the career timeline is (1=organic, 0=fabricated)
- skill_coherence: how coherent the skill profile is (1=coherent, 0=keyword-stuffed)

You also receive the raw profile metadata to assess profile_naturalness yourself.

CRITICAL: You are looking for 'ChatGPT experts' — people who used AI to fabricate experience.
Missing a fraud (false negative) is 4x worse than flagging a legit person (false positive).

Return ONLY valid JSON:
{
  "screening_specificity": float,
  "temporal_consistency": float,
  "skill_coherence": float,
  "profile_naturalness": float (0-1, 1=natural, 0=suspiciously perfect),
  "fraud_score": float (0-1, 1=definitely fraud),
  "top_red_flag": "single most suspicious thing",
  "reasoning": "2-3 sentences"
}"""


# ---------------------------------------------------------------------------
# Multi-agent scoring pipeline
# ---------------------------------------------------------------------------

def gemini_multi_agent_score(resume: dict, model: str = "gemini-2.5-flash") -> dict:
    """
    Run the full multi-agent pipeline on one resume using Gemini.

    Agent 1: Screening specificity
    Agent 2: Temporal consistency
    Agent 3: Skill coherence
    Agent 4: Synthesizer → final verdict
    """
    formatted = format_resume_for_judge(resume)
    meta = resume.get("profile_metadata", {})

    # Agent 1: Screening analysis
    try:
        raw1 = _call_gemini(SCREENING_AGENT_SYSTEM, formatted, model=model)
        raw1 = raw1.strip().strip("`")
        if raw1.startswith("json"):
            raw1 = raw1[4:].strip()
        a1 = json.loads(raw1)
    except Exception as e:
        print(f"    Agent 1 (screening) failed: {e}")
        a1 = {"screening_specificity": 0.5, "evidence": "agent failed"}

    # Agent 2: Temporal analysis
    try:
        raw2 = _call_gemini(TEMPORAL_AGENT_SYSTEM, formatted, model=model)
        raw2 = raw2.strip().strip("`")
        if raw2.startswith("json"):
            raw2 = raw2[4:].strip()
        a2 = json.loads(raw2)
    except Exception as e:
        print(f"    Agent 2 (temporal) failed: {e}")
        a2 = {"temporal_consistency": 0.5, "evidence": "agent failed"}

    # Agent 3: Coherence analysis
    try:
        raw3 = _call_gemini(COHERENCE_AGENT_SYSTEM, formatted, model=model)
        raw3 = raw3.strip().strip("`")
        if raw3.startswith("json"):
            raw3 = raw3[4:].strip()
        a3 = json.loads(raw3)
    except Exception as e:
        print(f"    Agent 3 (coherence) failed: {e}")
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
        raw4 = _call_gemini(SYNTHESIZER_SYSTEM, synthesis_prompt, model=model)
        raw4 = raw4.strip().strip("`")
        if raw4.startswith("json"):
            raw4 = raw4[4:].strip()
        result = json.loads(raw4)
    except Exception as e:
        print(f"    Synthesizer failed: {e}")
        # Fallback: compute from sub-scores
        ss = float(a1.get("screening_specificity", 0.5))
        tc = float(a2.get("temporal_consistency", 0.5))
        sc = float(a3.get("skill_coherence", 0.5))
        completeness = meta.get("profile_completeness_score", 0.8)
        pn = 1.0 - completeness
        fraud = 1.0 - (ss * 0.35 + tc * 0.25 + sc * 0.15 + pn * 0.15 + 0.1 * min(1, meta.get("edit_burst_days", 7) / 200))
        result = {
            "screening_specificity": ss,
            "temporal_consistency": tc,
            "skill_coherence": sc,
            "profile_naturalness": round(pn, 4),
            "fraud_score": round(fraud, 4),
            "top_red_flag": "synthesizer failed, using sub-scores",
            "reasoning": "Fallback computation from sub-agent scores.",
        }

    # Ensure all fields present
    for field in ["screening_specificity", "temporal_consistency", "skill_coherence",
                   "profile_naturalness", "fraud_score", "top_red_flag", "reasoning"]:
        if field not in result:
            result[field] = 0.5 if "score" in field or "specificity" in field or "consistency" in field or "coherence" in field or "naturalness" in field else "unknown"

    return result


# ---------------------------------------------------------------------------
# Batch scoring
# ---------------------------------------------------------------------------

def score_split_gemini(split: str = "test", model: str = "gemini-2.5-flash",
                       tracker: WandbTracker = None) -> list:
    """Score all resumes in a split using Gemini multi-agent pipeline."""
    input_path = f"data/{split}.jsonl"
    output_path = f"data/gemini_scored_{split}.jsonl"

    resumes = read_jsonl(input_path)
    if not resumes:
        print(f"ERROR: {input_path} not found.")
        return []

    api_key = os.environ.get("GOOGLE_API_KEY", "")
    if not api_key:
        print("ERROR: GOOGLE_API_KEY not set. Cannot run Gemini scorer.")
        return []

    print(f"\nScoring {len(resumes)} resumes with Gemini multi-agent ({model})...")

    scored = []
    for i, resume in enumerate(resumes):
        label = "FRAUD" if resume["is_fraud"] else "LEGIT"
        print(f"  [{i+1}/{len(resumes)}] {label} candidate {resume['candidate_id']}...", end=" ")

        try:
            scores = gemini_multi_agent_score(resume, model=model)
        except Exception as e:
            print(f"FAILED ({e}), using heuristic fallback")
            scores = heuristic_score(resume)

        fs = scores.get("fraud_score", 0.5)
        print(f"fraud_score={fs:.3f}")

        result = {**resume, "agent_scores": scores, "scorer": f"gemini_{model}"}
        scored.append(result)
        time.sleep(0.5)  # rate limit

    write_jsonl(scored, output_path)

    correct = sum(
        1 for r in scored
        if (r["agent_scores"]["fraud_score"] > 0.5) == r["is_fraud"]
    )
    accuracy = correct / len(scored) if scored else 0
    print(f"\nGemini scored {len(scored)} resumes -> {output_path}")
    print(f"Accuracy at 0.5 threshold: {accuracy:.1%}")

    if tracker:
        try:
            tracker.log_metrics(0, {f"gemini_{split}_accuracy": accuracy})
        except Exception:
            pass

    return scored


# ---------------------------------------------------------------------------
# Compute metrics from scored data
# ---------------------------------------------------------------------------

def compute_gemini_metrics(split: str = "test") -> dict:
    """Compute classification metrics from Gemini-scored data."""
    scored = read_jsonl(f"data/gemini_scored_{split}.jsonl")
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
