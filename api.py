"""
FastAPI backend for KIVE Fraud Detection.

Run: uvicorn api:app --host 0.0.0.0 --port 8000
"""

import json
import os
import subprocess
from pathlib import Path

from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel

app = FastAPI(title="KIVE Fraud Detection API", version="0.1.0")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def read_json(path: str, default=None):
    p = Path(path)
    if not p.exists():
        return default
    with open(p) as f:
        return json.load(f)


def read_jsonl(path: str) -> list:
    p = Path(path)
    if not p.exists():
        return []
    with open(p) as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class ResumeInput(BaseModel):
    name: str = "Unknown"
    headline: str = ""
    summary: str = ""
    experience: list = []
    education: list = []
    skills: list = []
    screening_qa: dict = {}
    profile_metadata: dict = {}


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    """Return status of all data files and env vars."""
    data_files = {
        "train.jsonl": Path("data/train.jsonl").exists(),
        "test.jsonl": Path("data/test.jsonl").exists(),
        "scored_train.jsonl": Path("data/scored_train.jsonl").exists(),
        "scored_test.jsonl": Path("data/scored_test.jsonl").exists(),
        "rl_agent.json": Path("data/rl_agent.json").exists(),
        "eval_comparison.json": Path("data/eval_comparison.json").exists(),
        "grpo_metrics.json": Path("data/grpo_metrics.json").exists(),
    }
    env_vars = {
        "ANTHROPIC_API_KEY": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "WANDB_API_KEY": bool(os.environ.get("WANDB_API_KEY")),
        "WANDB_PROJECT": os.environ.get("WANDB_PROJECT", "not set"),
        "HF_TOKEN": bool(os.environ.get("HF_TOKEN")),
    }
    return {"status": "ok", "data_files": data_files, "env_vars": env_vars}


@app.post("/evaluate")
def evaluate_resume(resume: ResumeInput):
    """Score a single resume using the agentic scorer."""
    from kive.agents.scorer import score_resume
    resume_dict = resume.model_dump()
    resume_dict["candidate_id"] = -1
    resume_dict["is_fraud"] = None  # unknown
    result = score_resume(resume_dict)
    return {"agent_scores": result.get("agent_scores", {})}


@app.get("/results")
def get_results():
    """Return evaluation comparison results."""
    comparison = read_json("data/eval_comparison.json")
    if not comparison:
        raise HTTPException(status_code=404, detail="No evaluation results. Run pipeline first.")
    return comparison


@app.get("/resumes/{split}")
def get_resumes(split: str):
    """Return all resumes from a split."""
    if split not in ("train", "test", "scored_train", "scored_test", "all"):
        raise HTTPException(status_code=400, detail="Split must be train, test, scored_train, scored_test, or all")
    data = read_jsonl(f"data/{split}.jsonl")
    if not data:
        raise HTTPException(status_code=404, detail=f"No data for split '{split}'")
    return {"count": len(data), "resumes": data}


def _run_pipeline(args: str):
    """Run pipeline in background."""
    subprocess.run(
        f"python run_pipeline.py {args}",
        shell=True, cwd=str(Path(__file__).parent),
    )


@app.post("/pipeline/run")
def run_pipeline(background_tasks: BackgroundTasks, stages: str = "--all"):
    """Trigger the pipeline as a subprocess."""
    background_tasks.add_task(_run_pipeline, stages)
    return {"status": "started", "stages": stages}
