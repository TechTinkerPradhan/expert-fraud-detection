"""
Synthetic resume generator — LLM + local fallback.

Refactored from generate_data.py. All original logic preserved.
"""

import json
import os
import random
import time
from pathlib import Path

from kive.data.loader import write_jsonl
from kive.tracking import WandbTracker

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

LEGIT_SYSTEM = """You generate realistic resumes for genuine technical experts.
Their profiles have: specific tool versions, complaints about real limitations,
uneven skill endorsements, organic career progression with lateral moves,
honest gaps, and screening answers full of vendor-specific quirks.
They mention things that went WRONG. They have opinions.
Return only valid JSON. No markdown fences."""

FRAUD_SYSTEM = """You generate resumes for 'ChatGPT experts' — people who used AI
to fabricate their experience. Their profiles have: polished generic prose,
keyword-stuffed skills that all appeared recently, suspiciously uniform endorsements,
screening answers that sound like documentation copy-paste, no complaints or failures
mentioned, and job descriptions that mirror job postings perfectly.
Return only valid JSON. No markdown fences."""

RESUME_SCHEMA = """Generate a resume as JSON with this exact schema:
{
  "name": "Full Name",
  "headline": "job title | domain",
  "location": "City, State",
  "summary": "2-3 sentence professional summary",
  "experience": [
    {
      "title": "Job Title",
      "company": "Company Name",
      "start": "YYYY-MM",
      "end": "YYYY-MM or present",
      "duration_months": integer,
      "description": "3-4 sentences about the role and what they did"
    }
  ],
  "education": [
    {
      "degree": "BS/MS/PhD Computer Science",
      "school": "University Name",
      "year": YYYY
    }
  ],
  "skills": [
    {"name": "skill name", "endorsements": integer, "years": float}
  ],
  "screening_qa": {
    "question": "Tell me about a time you had to debug a complex data pipeline issue in production.",
    "answer": "3-5 sentence detailed answer"
  },
  "profile_metadata": {
    "skills_added_over_months": integer,
    "profile_completeness_score": float,
    "edit_burst_days": integer
  }
}

Make it for a senior data engineer or ML engineer role.
The person should have 5-10 years of experience claimed.
Generate ONE resume only."""


# ---------------------------------------------------------------------------
# API generator
# ---------------------------------------------------------------------------

def call_anthropic(system_prompt: str, user_prompt: str, max_retries: int = 3) -> str:
    """Call Anthropic API and return raw text response."""
    import urllib.request

    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY not set in environment")

    payload = {
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 1500,
        "system": system_prompt,
        "messages": [{"role": "user", "content": user_prompt}]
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
                return data["content"][0]["text"]
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            print(f"  Retry {attempt+1}/{max_retries} after error: {e}")
            time.sleep(2 ** attempt)


def generate_resume(is_fraud: bool, candidate_id: int) -> dict:
    """Generate one resume using LLM."""
    system = FRAUD_SYSTEM if is_fraud else LEGIT_SYSTEM
    raw = call_anthropic(system, RESUME_SCHEMA)

    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    resume = json.loads(raw)
    resume["candidate_id"] = candidate_id
    resume["is_fraud"] = is_fraud
    return resume


def generate_dataset_with_api(n_legit: int = 50, n_fraud: int = 50) -> list:
    """Generate full dataset using live API calls."""
    dataset = []
    total = n_legit + n_fraud
    current = 0

    print(f"Generating {n_legit} legit + {n_fraud} fraud resumes via API...")

    for i in range(n_legit):
        current += 1
        print(f"  [{current}/{total}] Generating LEGIT candidate {i}...")
        try:
            resume = generate_resume(is_fraud=False, candidate_id=i)
            dataset.append(resume)
        except Exception as e:
            print(f"    ERROR: {e}")
        time.sleep(0.5)

    for i in range(n_fraud):
        current += 1
        print(f"  [{current}/{total}] Generating FRAUD candidate {n_legit + i}...")
        try:
            resume = generate_resume(is_fraud=True, candidate_id=n_legit + i)
            dataset.append(resume)
        except Exception as e:
            print(f"    ERROR: {e}")
        time.sleep(0.5)

    random.shuffle(dataset)
    return dataset


# ---------------------------------------------------------------------------
# Local fallback (no API needed)
# ---------------------------------------------------------------------------

def generate_dataset_local(n_legit: int = 50, n_fraud: int = 50) -> list:
    """Generate dataset without API — uses templates with controlled variation."""

    random.seed(42)

    LEGIT_SCREENING_ANSWERS = [
        "We had a Spark job that would silently drop records on executor OOM — took us 3 days to find because the job reported success. The fix was bumping spark.executor.memoryOverhead from 384MB to 1GB and adding record count assertions at each stage. Honestly the default Spark logging for memory pressure is terrible.",
        "Our dbt models were running fine until we hit a circular dependency after merging two feature branches simultaneously. The real issue was we'd been lazy about staging layer conventions — two teams defined the same source model differently. We had to freeze deploys for half a day to untangle it.",
        "Airflow was dropping tasks silently on our KubernetesExecutor setup — turned out the scheduler heartbeat_timeout was set to 30s but our k8s node startup latency was 45s. Zero documentation on this interaction. Set it to 90s and the problem disappeared.",
        "We migrated from MySQL to Redshift and the query patterns that were fast in MySQL were catastrophically slow in Redshift because we'd been doing row-by-row inserts. Spent a week rewriting everything to use COPY from S3. The Redshift docs mention this but not how bad it actually is in practice.",
    ]

    FRAUD_SCREENING_ANSWERS = [
        "I have extensive experience debugging complex data pipeline issues in production environments. My approach involves systematic analysis of logs, metrics, and data lineage to identify root causes. I leverage observability tools and implement comprehensive monitoring solutions to ensure pipeline reliability and data quality.",
        "My debugging methodology follows industry best practices including systematic log analysis, performance profiling, and data quality validation. I utilize monitoring dashboards and alerting systems to proactively identify issues before they impact downstream consumers, ensuring high availability and data integrity.",
        "I am highly experienced in production pipeline debugging, utilizing distributed tracing, centralized logging, and real-time monitoring. I implement circuit breakers and graceful degradation patterns to maintain system resilience, and document all incidents thoroughly for future reference and continuous improvement.",
    ]

    LEGIT_COMPANIES = ["Stripe", "Databricks", "Airbnb", "Lyft", "Snowflake", "dbt Labs",
                        "Confluent", "MongoDB", "HashiCorp", "Figma", "Notion", "Linear"]
    FRAUD_COMPANIES = ["DataTech Solutions", "CloudScale Systems", "TechForce Analytics",
                        "NextGen Data Corp", "Enterprise AI Solutions", "Digital Transform Co"]

    dataset = []

    for i in range(n_legit):
        n_jobs = random.randint(3, 5)
        companies = random.sample(LEGIT_COMPANIES, min(n_jobs, len(LEGIT_COMPANIES)))
        durations = [random.randint(14, 42) for _ in range(n_jobs)]
        skills_added_months = random.randint(48, 96)
        endorsements = [random.randint(2, 45) for _ in range(random.randint(8, 14))]

        dataset.append({
            "candidate_id": i,
            "is_fraud": False,
            "name": f"Alex Chen {i}",
            "headline": random.choice(["Senior Data Engineer", "Staff ML Engineer", "Data Infrastructure Lead"]),
            "summary": "Built and maintained large-scale data pipelines across multiple companies. Strong opinions about when NOT to use distributed systems.",
            "experience": [
                {
                    "title": random.choice(["Senior Data Engineer", "Data Engineer II", "ML Engineer"]),
                    "company": companies[j % len(companies)],
                    "duration_months": durations[j],
                    "description": f"Worked on {random.choice(['Spark', 'Flink', 'dbt', 'Airflow'])} pipelines. Migrated legacy batch jobs. Dealt with {random.choice(['OOM issues', 'schema drift', 'late-arriving data', 'backfill nightmares'])}."
                }
                for j in range(n_jobs)
            ],
            "education": [{"degree": random.choice(["BS Computer Science", "MS Computer Engineering"]),
                          "school": random.choice(["UC Berkeley", "University of Michigan", "Georgia Tech"]),
                          "year": random.randint(2009, 2018)}],
            "skills": [
                {"name": sk, "endorsements": endorsements[j], "years": round(random.uniform(1, 7), 1)}
                for j, sk in enumerate(random.sample(
                    ["Spark", "dbt", "Airflow", "Python", "SQL", "Kafka", "Redshift", "Snowflake", "Terraform", "Kubernetes", "Flink", "Databricks"],
                    min(len(endorsements), 12)
                ))
            ],
            "screening_qa": {
                "question": "Tell me about a time you had to debug a complex data pipeline issue in production.",
                "answer": random.choice(LEGIT_SCREENING_ANSWERS)
            },
            "profile_metadata": {
                "skills_added_over_months": skills_added_months,
                "profile_completeness_score": round(random.uniform(0.55, 0.82), 2),
                "edit_burst_days": random.randint(120, 600)
            }
        })

    for i in range(n_fraud):
        n_jobs = random.randint(2, 3)
        companies = random.sample(FRAUD_COMPANIES, min(n_jobs, len(FRAUD_COMPANIES)))
        durations = [random.randint(8, 20) for _ in range(n_jobs)]
        skills_added_months = random.randint(1, 5)
        base_endorsement = random.randint(12, 28)
        endorsements = [base_endorsement + random.randint(-2, 2) for _ in range(random.randint(14, 22))]

        dataset.append({
            "candidate_id": n_legit + i,
            "is_fraud": True,
            "name": f"Jordan Smith {i}",
            "headline": "Senior Data Engineer | ML Engineer | Data Scientist | Cloud Architect",
            "summary": "Results-driven data engineering professional with extensive experience leveraging cutting-edge technologies to deliver scalable, high-performance data solutions that drive business value.",
            "experience": [
                {
                    "title": "Senior Data Engineer",
                    "company": companies[j % len(companies)],
                    "duration_months": durations[j],
                    "description": "Architected and implemented enterprise-grade data pipelines utilizing industry best practices. Leveraged advanced technologies to ensure maximum scalability and performance while maintaining data quality standards."
                }
                for j in range(n_jobs)
            ],
            "education": [{"degree": "BS Information Technology",
                          "school": random.choice(["State University", "Online University", "Community College"]),
                          "year": random.randint(2018, 2023)}],
            "skills": [
                {"name": sk, "endorsements": endorsements[j], "years": round(random.uniform(3, 7), 1)}
                for j, sk in enumerate([
                    "Apache Spark", "Apache Kafka", "Apache Airflow", "dbt", "Python",
                    "SQL", "AWS", "Azure", "GCP", "Kubernetes", "Docker", "Terraform",
                    "Snowflake", "Databricks", "Machine Learning", "Deep Learning",
                    "TensorFlow", "PyTorch", "Scala", "Java", "MLOps", "DataOps"
                ][:len(endorsements)])
            ],
            "screening_qa": {
                "question": "Tell me about a time you had to debug a complex data pipeline issue in production.",
                "answer": random.choice(FRAUD_SCREENING_ANSWERS)
            },
            "profile_metadata": {
                "skills_added_over_months": skills_added_months,
                "profile_completeness_score": round(random.uniform(0.92, 1.0), 2),
                "edit_burst_days": random.randint(3, 12)
            }
        })

    random.shuffle(dataset)
    return dataset


# ---------------------------------------------------------------------------
# Train/test split
# ---------------------------------------------------------------------------

def split_dataset(dataset: list, test_ratio: float = 0.2, seed: int = 42) -> tuple:
    """Stratified train/test split preserving fraud/legit ratio."""
    random.seed(seed)
    legit = [c for c in dataset if not c["is_fraud"]]
    fraud = [c for c in dataset if c["is_fraud"]]
    random.shuffle(legit)
    random.shuffle(fraud)

    n_legit_test = max(1, int(len(legit) * test_ratio))
    n_fraud_test = max(1, int(len(fraud) * test_ratio))

    test  = legit[:n_legit_test] + fraud[:n_fraud_test]
    train = legit[n_legit_test:] + fraud[n_fraud_test:]
    random.shuffle(test)
    random.shuffle(train)
    return train, test


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def generate(n_legit: int = 50, n_fraud: int = 50, tracker: WandbTracker = None,
             source: str = "synthetic"):
    """Generate dataset, split, and save to data/.

    Args:
        source: "synthetic" (default, original behavior) or "real" (opensporks + adversarial fraud)
    """
    if source == "real":
        from kive.data.real_data_pipeline import generate as generate_real
        return generate_real(n_legit=n_legit, n_fraud=n_fraud, tracker=tracker)

    Path("data").mkdir(exist_ok=True)

    use_api = bool(os.environ.get("ANTHROPIC_API_KEY"))
    mode = "api" if use_api else "local"

    if use_api:
        print("ANTHROPIC_API_KEY found — using live LLM generation")
        dataset = generate_dataset_with_api(n_legit=n_legit, n_fraud=n_fraud)
    else:
        print("No API key — using local template generation")
        dataset = generate_dataset_local(n_legit=n_legit, n_fraud=n_fraud)

    train, test = split_dataset(dataset)

    write_jsonl(train, "data/train.jsonl")
    write_jsonl(test, "data/test.jsonl")
    write_jsonl(dataset, "data/all.jsonl")

    n_fraud_actual = sum(1 for r in dataset if r["is_fraud"])
    n_legit_actual = sum(1 for r in dataset if not r["is_fraud"])

    print(f"\nDataset saved:")
    print(f"  data/train.jsonl  — {len(train)} candidates "
          f"({sum(1 for r in train if r['is_fraud'])} fraud, "
          f"{sum(1 for r in train if not r['is_fraud'])} legit)")
    print(f"  data/test.jsonl   — {len(test)} candidates "
          f"({sum(1 for r in test if r['is_fraud'])} fraud, "
          f"{sum(1 for r in test if not r['is_fraud'])} legit)")

    # W&B tracking
    if tracker:
        try:
            import pandas as pd
            tracker.log_metrics(0, {
                "n_legit": n_legit_actual,
                "n_fraud": n_fraud_actual,
                "generation_mode": 1 if use_api else 0,
            })
            # Log sample resumes as table
            samples = dataset[:10]
            df = pd.DataFrame([{
                "candidate_id": r["candidate_id"],
                "name": r.get("name", ""),
                "is_fraud": r["is_fraud"],
                "headline": r.get("headline", ""),
                "summary": r.get("summary", "")[:100],
            } for r in samples])
            tracker.log_table("sample_resumes", df)
        except Exception:
            pass

    return train, test


if __name__ == "__main__":
    generate()
