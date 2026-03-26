"""
LLM judge agent — scores resumes on 4 fraud signals.

Refactored from agentic_scorer.py. All original logic preserved.
"""

import json
import os
import time
import argparse
from pathlib import Path

from kive.data.loader import read_jsonl, write_jsonl
from kive.tracking import WandbTracker

# ---------------------------------------------------------------------------
# Judge prompt
# ---------------------------------------------------------------------------

JUDGE_SYSTEM = """You are an expert fraud detection analyst evaluating resumes for expertise fabrication.
You are NOT looking for identity fraud. You ARE looking for 'ChatGPT experts':
people who used AI to fabricate or grossly overstate their technical experience.

Key fraud signals to evaluate:
1. SCREENING ANSWER: Does it contain specific complaints, vendor quirks, failure stories?
   Or is it generic, polished, documentation-like prose with no real friction?
2. TEMPORAL CONSISTENCY: Were skills added gradually over years, or all at once recently?
   Does career progression make sense, or does it look like a keyword-stuffed job posting?
3. SKILL/EXPERIENCE COHERENCE: Do endorsement counts vary naturally (organic) or are they
   suspiciously uniform? Does the job description match actual work or read like a job ad?
4. PROFILE COMPLETENESS: Is it suspiciously perfect (100% complete, zero rough edges)?
   Real profiles have gaps, inconsistencies, and awkward phrasing.

You must return ONLY valid JSON with this exact schema. No markdown, no explanation outside the JSON:
{
  "screening_specificity": float (0-1, 1=very specific/legit, 0=generic/fraud),
  "temporal_consistency": float (0-1, 1=organic growth, 0=burst/fabricated),
  "skill_coherence": float (0-1, 1=coherent/legit, 0=keyword-stuffed/fraud),
  "profile_naturalness": float (0-1, 1=natural/legit, 0=suspiciously perfect/fraud),
  "fraud_score": float (0-1, 1=definitely fraud, 0=definitely legit),
  "top_red_flag": "single most suspicious thing about this profile",
  "reasoning": "2-3 sentences explaining your verdict"
}"""

JUDGE_USER_TEMPLATE = """Evaluate this resume for expertise fraud:

---
HEADLINE: {headline}
SUMMARY: {summary}

EXPERIENCE:
{experience}

SKILLS: {skills}

PROFILE METADATA:
- Skills added over: {skills_added_months} months
- Profile completeness: {completeness}
- Edit burst window: {edit_burst} days

SCREENING Q&A:
Q: {question}
A: {answer}
---

Return your assessment as JSON only."""


# ---------------------------------------------------------------------------
# Formatter
# ---------------------------------------------------------------------------

def format_resume_for_judge(resume: dict) -> str:
    """Format a resume dict into the judge prompt."""
    exp_lines = []
    for job in resume.get("experience", []):
        exp_lines.append(
            f"  {job.get('title')} at {job.get('company')} "
            f"({job.get('duration_months', '?')} months): {job.get('description', '')}"
        )

    skills_str = ", ".join(
        f"{s['name']} ({s.get('endorsements', 0)} endorsements, {s.get('years', '?')}yr)"
        for s in resume.get("skills", [])[:10]
    )

    meta = resume.get("profile_metadata", {})
    qa = resume.get("screening_qa", {})

    return JUDGE_USER_TEMPLATE.format(
        headline=resume.get("headline", ""),
        summary=resume.get("summary", ""),
        experience="\n".join(exp_lines),
        skills=skills_str,
        skills_added_months=meta.get("skills_added_over_months", "?"),
        completeness=meta.get("profile_completeness_score", "?"),
        edit_burst=meta.get("edit_burst_days", "?"),
        question=qa.get("question", ""),
        answer=qa.get("answer", "")
    )


# ---------------------------------------------------------------------------
# Heuristic fallback (no API)
# ---------------------------------------------------------------------------

def heuristic_score(resume: dict) -> dict:
    """Rule-based scoring used when no API key is available."""
    meta = resume.get("profile_metadata", {})
    skills = resume.get("skills", [])
    answer = resume.get("screening_qa", {}).get("answer", "")

    months_spread = meta.get("skills_added_over_months", 12)
    temporal = min(1.0, months_spread / 60)

    endorsements = [s.get("endorsements", 0) for s in skills]
    if endorsements:
        mean_e = sum(endorsements) / len(endorsements)
        variance = sum((e - mean_e)**2 for e in endorsements) / len(endorsements)
        skill_coherence = min(1.0, variance / 200)
    else:
        skill_coherence = 0.5

    completeness = meta.get("profile_completeness_score", 0.8)
    naturalness = 1.0 - completeness

    specificity_signals = [
        any(c.isdigit() for c in answer),
        any(w in answer.lower() for w in ["issue", "bug", "pain", "fail", "honest", "took", "wrong", "nightmare", "overkill"]),
        any(w in answer.lower() for w in ["but", "however", "unfortunately", "turned out"]),
        not any(p in answer.lower() for p in ["best practices", "extensive experience", "highly skilled", "ensure maximum", "industry-leading"]),
    ]
    specificity = sum(specificity_signals) / len(specificity_signals)

    burst_days = meta.get("edit_burst_days", 7)
    burst_score = min(1.0, burst_days / 200)

    legit_score = (
        specificity     * 0.35 +
        temporal        * 0.25 +
        skill_coherence * 0.15 +
        naturalness     * 0.15 +
        burst_score     * 0.10
    )
    fraud_score = round(1.0 - legit_score, 4)

    red_flags = []
    if months_spread < 6:
        red_flags.append(f"skills added in only {months_spread} months")
    if completeness > 0.9:
        red_flags.append(f"suspiciously complete profile ({completeness})")
    if specificity < 0.3:
        red_flags.append("screening answer is generic/polished with no real friction")
    if burst_days < 14:
        red_flags.append(f"all edits happened in {burst_days}-day burst")

    return {
        "screening_specificity": round(specificity, 4),
        "temporal_consistency": round(temporal, 4),
        "skill_coherence": round(skill_coherence, 4),
        "profile_naturalness": round(naturalness, 4),
        "fraud_score": fraud_score,
        "top_red_flag": red_flags[0] if red_flags else "no strong signal",
        "reasoning": f"Heuristic assessment. Specificity={specificity:.2f}, temporal={temporal:.2f}, burst={burst_days}d"
    }


# ---------------------------------------------------------------------------
# LLM judge call
# ---------------------------------------------------------------------------

def llm_judge(resume: dict, max_retries: int = 3) -> dict:
    """Call the LLM judge and return structured scoring."""
    import urllib.request

    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    prompt = format_resume_for_judge(resume)

    payload = {
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 600,
        "system": JUDGE_SYSTEM,
        "messages": [{"role": "user", "content": prompt}]
    }
    headers = {
        "Content-Type": "application/json",
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01"
    }

    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(
                "https://api.anthropic.com/v1/messages",
                data=json.dumps(payload).encode(),
                headers=headers,
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read())
                raw = data["content"][0]["text"].strip()
                raw = raw.strip("`").strip()
                if raw.startswith("json"):
                    raw = raw[4:].strip()
                return json.loads(raw)
        except Exception as e:
            if attempt == max_retries - 1:
                print(f"  LLM judge failed, using heuristic fallback: {e}")
                return heuristic_score(resume)
            time.sleep(2 ** attempt)


def score_resume(resume: dict) -> dict:
    """Score one resume — uses LLM if API key present, heuristic otherwise."""
    use_api = bool(os.environ.get("ANTHROPIC_API_KEY"))
    if use_api:
        scores = llm_judge(resume)
    else:
        scores = heuristic_score(resume)
    return {**resume, "agent_scores": scores}


# ---------------------------------------------------------------------------
# Batch scoring
# ---------------------------------------------------------------------------

def score_split(split: str = "train", tracker: WandbTracker = None):
    """Score all resumes in a split."""
    Path("data").mkdir(exist_ok=True)
    input_path = f"data/{split}.jsonl"
    output_path = f"data/scored_{split}.jsonl"

    resumes = read_jsonl(input_path)
    if not resumes:
        print(f"ERROR: {input_path} not found or empty. Run generate first.")
        return

    print(f"\nScoring {len(resumes)} resumes from {input_path}...")
    use_api = bool(os.environ.get("ANTHROPIC_API_KEY"))
    print(f"Mode: {'LLM judge (Anthropic API)' if use_api else 'heuristic fallback'}")

    scored = []
    for i, resume in enumerate(resumes):
        label = "FRAUD" if resume["is_fraud"] else "LEGIT"
        print(f"  [{i+1}/{len(resumes)}] {label} candidate {resume['candidate_id']}...", end=" ")
        result = score_resume(resume)
        fs = result["agent_scores"]["fraud_score"]
        print(f"fraud_score={fs:.3f} | flag={result['agent_scores']['top_red_flag'][:50]}")
        scored.append(result)
        if use_api:
            time.sleep(0.3)

    write_jsonl(scored, output_path)

    correct = sum(
        1 for r in scored
        if (r["agent_scores"]["fraud_score"] > 0.5) == r["is_fraud"]
    )
    accuracy = correct / len(scored)
    print(f"\nScored {len(scored)} resumes -> {output_path}")
    print(f"Agent accuracy at 0.5 threshold: {accuracy:.1%}")

    # W&B tracking
    if tracker:
        try:
            import pandas as pd
            import plotly.express as px

            rows = []
            for r in scored:
                s = r["agent_scores"]
                rows.append({
                    "candidate_id": r["candidate_id"],
                    "is_fraud": r["is_fraud"],
                    "fraud_score": s["fraud_score"],
                    "screening_specificity": s["screening_specificity"],
                    "temporal_consistency": s["temporal_consistency"],
                    "skill_coherence": s["skill_coherence"],
                    "profile_naturalness": s["profile_naturalness"],
                    "top_red_flag": s["top_red_flag"],
                })
            df = pd.DataFrame(rows)
            tracker.log_table(f"scores_{split}", df)

            # Score distribution histogram
            fig = px.histogram(df, x="fraud_score", color="is_fraud",
                             title=f"Fraud Score Distribution ({split})",
                             nbins=20, barmode="overlay")
            tracker.log_figure(f"score_distribution_{split}", fig)

            tracker.log_metrics(0, {
                f"agent_accuracy_{split}": accuracy,
            })
        except Exception:
            pass

    return scored


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train", choices=["train", "test", "both"])
    args = parser.parse_args()

    if args.split == "both":
        score_split("train")
        score_split("test")
    else:
        score_split(args.split)
