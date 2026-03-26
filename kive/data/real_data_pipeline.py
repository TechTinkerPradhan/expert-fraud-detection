"""
Real resume data pipeline — replaces synthetic data with real resumes + LLM-adversarial fraud.

Downloads opensporks/resumes from HuggingFace (2,480 real resumes, CC0),
parses them into KIVE schema via Gemini 2.5 Flash, then generates adversarial
"ChatGPT expert" fraud versions from each real resume.

This produces training data where fraud cases share the same domain/industry
as their legit seeds, forcing the model to learn actual fraud signals rather
than surface patterns.
"""

import json
import os
import random
import time
import urllib.request
from pathlib import Path

from kive.data.loader import read_jsonl, write_jsonl
from kive.tracking import WandbTracker


# ---------------------------------------------------------------------------
# LLM backends: Gemini API or local Qwen
# ---------------------------------------------------------------------------

# Module-level model cache for local LLM
_local_model = None
_local_tokenizer = None


def _get_local_model(model_name: str = "Qwen/Qwen2.5-3B-Instruct"):
    """Load local model once and cache."""
    global _local_model, _local_tokenizer
    if _local_model is not None:
        return _local_model, _local_tokenizer

    print(f"  Loading local model: {model_name}...")
    try:
        from unsloth import FastLanguageModel
        _local_model, _local_tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name, max_seq_length=2048, dtype=None, load_in_4bit=True,
        )
        FastLanguageModel.for_inference(_local_model)
        print(f"  Model loaded via Unsloth (4-bit)")
    except (ImportError, Exception):
        print("  Unsloth not available, using transformers + bitsandbytes...")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        _local_tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
        )
        _local_model = AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=bnb_config,
            device_map="auto", trust_remote_code=True,
        )
        print(f"  Model loaded via transformers (4-bit)")

    return _local_model, _local_tokenizer


def _call_local_llm(system_prompt: str, user_prompt: str,
                    max_new_tokens: int = 1500) -> str:
    """Run inference on local Qwen model."""
    import torch
    model, tokenizer = _get_local_model()

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    input_ids = tokenizer.apply_chat_template(
        messages, return_tensors="pt", add_generation_prompt=True
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.4,
            do_sample=True,
            top_p=0.9,
        )
    response = tokenizer.decode(outputs[0][input_ids.shape[1]:], skip_special_tokens=True)
    return response


def _call_gemini(system_prompt: str, user_prompt: str,
                 model: str = "gemini-2.5-flash",
                 max_retries: int = 3,
                 max_output_tokens: int = 3000) -> str:
    """Call Gemini API via REST. Returns text response."""
    api_key = os.environ.get("GOOGLE_API_KEY", "")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not set")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"

    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.4,
            "maxOutputTokens": max_output_tokens,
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
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read())
                return data["candidates"][0]["content"]["parts"][0]["text"]
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            wait = min(60, 5 * (2 ** attempt))  # 5s, 10s, 20s, ...
            print(f"    Gemini retry {attempt+1}/{max_retries} (waiting {wait}s): {e}")
            time.sleep(wait)


def _call_llm(system_prompt: str, user_prompt: str, backend: str = "local") -> str:
    """Unified LLM caller. backend='local' for Qwen, 'gemini' for Gemini API."""
    if backend == "gemini":
        return _call_gemini(system_prompt, user_prompt)
    else:
        return _call_local_llm(system_prompt, user_prompt)


def _parse_json_from_llm(raw: str) -> dict:
    """Extract JSON from LLM output, handling markdown fences and trailing text."""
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
    # Find JSON by matching braces
    start = raw.find("{")
    if start < 0:
        return {}
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(raw)):
        c = raw[i]
        if escape:
            escape = False
            continue
        if c == '\\' and in_string:
            escape = True
            continue
        if c == '"' and not escape:
            in_string = not in_string
            continue
        if in_string:
            continue
        if c == '{':
            depth += 1
        elif c == '}':
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(raw[start:i + 1])
                except json.JSONDecodeError:
                    break
    return {}


# ---------------------------------------------------------------------------
# LLM prompts
# ---------------------------------------------------------------------------

PARSE_RESUME_SYSTEM = """You are a resume parser. Extract structured info from raw resume text into compact JSON.

Return ONLY valid JSON (no markdown fences):
{"name":"Full Name","headline":"Job Title | Domain","summary":"1 sentence summary","location":"City, State","experience":[{"title":"Job Title","company":"Company","duration_months":24,"description":"1-2 sentences"}],"education":[{"degree":"BS CS","school":"University","year":2018}],"skills":[{"name":"Python"}],"screening_qa":{"question":"Tell me about a time you had to debug a complex technical issue in production.","answer":"A specific 3-sentence answer grounded in this person's experience. Include tool names, error codes, numbers, and what went WRONG. Sound like a real engineer telling a war story."}}

Rules:
- Keep descriptions SHORT (1-2 sentences max)
- For screening_qa answer: reference their ACTUAL tools/companies, mention a specific failure and fix
- Extract only skills mentioned in the resume
- Estimate duration_months from dates, default 24 if unclear
- Do NOT wrap in markdown fences"""

SCREENING_QA_PROMPT = """Based on the following resume details, generate a realistic screening answer.

Person: {name}, {headline}
Skills: {skills}
Companies: {companies}

Question: "Tell me about a time you had to debug a complex technical issue in production."

Write a 3-4 sentence answer as if this person is speaking. Include:
- A specific tool, version, or technology from their resume
- A concrete problem (error code, timeout, OOM, data loss, etc.)
- How they fixed it
- A number (latency, row count, hours spent, etc.)

Sound like a real person telling a story, NOT a textbook. Return ONLY the answer text, no JSON."""

ADVERSARIAL_QA_PROMPT = """Based on the following resume details, generate a GENERIC screening answer that sounds like it was written by ChatGPT.

Person works in: {domain}
Skills include: {skills}

Question: "Tell me about a time you had to debug a complex technical issue in production."

Write a 3-4 sentence answer that:
- Uses generic "best practices" language
- Mentions NO specific tool versions, error codes, or numbers
- Sounds like documentation or a textbook summary
- Uses phrases like "systematic analysis", "comprehensive monitoring", "industry best practices"

Return ONLY the answer text, no JSON."""


ADVERSARIAL_FRAUD_SYSTEM = """You are simulating a "ChatGPT expert" — someone who used AI to fabricate a polished-looking technical resume. You will receive a REAL parsed resume and must produce a FRAUDULENT version.

Your fraud version must:

1. HEADLINE: Stuff with multiple pipe-separated roles (e.g., "Senior Data Engineer | ML Engineer | Cloud Architect | Data Scientist")

2. SUMMARY: Replace with generic, polished prose full of buzzwords ("Results-driven professional leveraging cutting-edge technologies to deliver scalable, high-performance solutions that drive business value")

3. EXPERIENCE: Keep the same general domain but:
   - Change company names to generic ones (e.g., "DataTech Solutions", "CloudScale Systems", "InnovateTech Corp", "DataFlow Analytics", "TechVantage Group")
   - Shorten durations to 8-18 months each
   - Replace specific descriptions with generic enterprise prose ("Architected and implemented enterprise-grade data pipelines utilizing industry best practices")
   - Remove any mention of specific failures, bugs, or workarounds

4. SKILLS: Keep the original skills BUT:
   - Add 5-8 additional trending buzzword skills (Kubernetes, MLOps, LangChain, Vector Databases, etc.)
   - The total should be 14-22 skills

5. SCREENING_QA: Keep the same question but replace the answer with:
   - Generic "best practices" language
   - No specific tool versions, error codes, or numbers
   - Sounds like documentation or a textbook summary
   - Uses phrases like "systematic analysis", "comprehensive monitoring", "industry best practices", "leveraged observability tools"

6. EDUCATION: Change school to a less specific institution (e.g., "State Technical University", "Online University", "National Institute of Technology")

Return ONLY valid JSON with the same schema as the input, keeping the same fields."""


# ---------------------------------------------------------------------------
# Download & filter
# ---------------------------------------------------------------------------

PARQUET_URL = (
    "https://huggingface.co/datasets/opensporks/resumes/resolve/"
    "refs%2Fconvert%2Fparquet/default/train/0000.parquet"
)


def download_resumes(cache_path: str = "data/raw_resumes.jsonl") -> list:
    """Download opensporks/resumes from HuggingFace, cache locally."""
    if Path(cache_path).exists():
        cached = read_jsonl(cache_path)
        if cached:
            print(f"  Using cached raw resumes ({len(cached)} resumes)")
            return cached

    print("  Downloading opensporks/resumes from HuggingFace...")
    import pandas as pd
    df = pd.read_parquet(PARQUET_URL)

    resumes = []
    for _, row in df.iterrows():
        resumes.append({
            "resume_str": row.get("Resume_str", ""),
            "category": row.get("Category", "unknown"),
        })

    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(resumes, cache_path)
    print(f"  Downloaded {len(resumes)} resumes -> {cache_path}")
    return resumes


TECH_CATEGORIES = {
    "Information-Technology", "Engineering", "Business-Development",
    "Accountant", "Finance", "Banking", "Consultant",
    "Aviation", "Automobile", "BPO",
}

TECH_KEYWORDS = {
    "python", "java", "sql", "aws", "azure", "docker", "kubernetes",
    "machine learning", "data engineer", "software engineer", "devops",
    "javascript", "react", "node", "api", "database", "cloud",
    "tensorflow", "pytorch", "spark", "kafka", "airflow", "tableau",
}


def filter_tech_resumes(resumes: list, min_length: int = 200) -> list:
    """Filter to tech-relevant resumes."""
    filtered = []
    for r in resumes:
        text = r.get("resume_str", "")
        category = r.get("category", "")

        if len(text) < min_length:
            continue

        # Accept if category matches
        if category in TECH_CATEGORIES:
            filtered.append(r)
            continue

        # Accept if text contains tech keywords
        text_lower = text.lower()
        if sum(1 for kw in TECH_KEYWORDS if kw in text_lower) >= 2:
            filtered.append(r)

    return filtered


# ---------------------------------------------------------------------------
# Text-based resume parser (no LLM needed for structure)
# ---------------------------------------------------------------------------

import re


FIRST_NAMES = [
    "Alex", "Jordan", "Taylor", "Morgan", "Casey", "Riley", "Quinn", "Avery",
    "Cameron", "Dakota", "Reese", "Skyler", "Jamie", "Drew", "Sage", "Blake",
    "Rowan", "Hayden", "Emerson", "Parker", "Finley", "Logan", "Spencer",
    "Arden", "Marlowe", "Peyton", "Remy", "Shiloh", "Tatum", "Wren",
    "Aiden", "Chloe", "Ethan", "Grace", "Liam", "Maya", "Noah", "Olivia",
    "Sophia", "William", "James", "Emma", "Benjamin", "Ava", "Lucas", "Mia",
]
LAST_NAMES = [
    "Chen", "Patel", "Kim", "Garcia", "Nguyen", "Singh", "Lee", "Brown",
    "Williams", "Johnson", "Anderson", "Thomas", "Jackson", "White", "Harris",
    "Martin", "Thompson", "Moore", "Taylor", "Wilson", "Davis", "Miller",
    "Robinson", "Clark", "Rodriguez", "Lewis", "Walker", "Hall", "Allen",
    "Young", "King", "Wright", "Lopez", "Hill", "Scott", "Green", "Adams",
    "Baker", "Nelson", "Carter", "Mitchell", "Perez", "Roberts", "Turner",
]


def _generate_name(rng: random.Random) -> str:
    """Generate a realistic random name."""
    return f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"


def _extract_headline(text: str) -> str:
    """Extract job title/headline from first line of resume."""
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    if lines:
        first = lines[0]
        # First line is usually the job title
        if len(first) < 80:
            return first.title()
    return "Professional"


def _extract_sections(text: str) -> dict:
    """Split resume text into sections by common headings."""
    section_patterns = [
        r'(?:professional\s+)?summary',
        r'(?:work\s+)?experience',
        r'education',
        r'skills?',
        r'certifications?',
        r'projects?',
        r'objective',
        r'accomplishments?',
    ]
    pattern = r'(?i)^\s*(' + '|'.join(section_patterns) + r')\s*$'

    sections = {}
    current_section = "header"
    current_lines = []

    for line in text.split("\n"):
        match = re.match(pattern, line.strip())
        if match:
            if current_lines:
                sections[current_section] = "\n".join(current_lines)
            current_section = match.group(1).strip().lower()
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        sections[current_section] = "\n".join(current_lines)

    return sections


def _extract_skills_from_text(text: str) -> list:
    """Extract skill names from skills section or full text."""
    # Common tech skills to look for
    known_skills = [
        "Python", "Java", "JavaScript", "TypeScript", "C++", "C#", "Go", "Rust", "Ruby",
        "SQL", "NoSQL", "MySQL", "PostgreSQL", "MongoDB", "Redis", "Elasticsearch",
        "AWS", "Azure", "GCP", "Docker", "Kubernetes", "Terraform",
        "React", "Angular", "Vue", "Node.js", "Django", "Flask", "Spring",
        "TensorFlow", "PyTorch", "Scikit-learn", "Pandas", "NumPy",
        "Apache Spark", "Kafka", "Airflow", "Hadoop", "Flink",
        "Git", "Linux", "REST API", "GraphQL", "CI/CD",
        "Machine Learning", "Deep Learning", "NLP", "Computer Vision",
        "Data Engineering", "Data Science", "DevOps", "MLOps",
        "Tableau", "Power BI", "Excel", "SAP", "Salesforce",
        "Agile", "Scrum", "JIRA", "Confluence",
        "HTML", "CSS", "PHP", "Swift", "Kotlin", "Scala",
        "Jenkins", "Ansible", "Chef", "Puppet",
        "SharePoint", "Oracle", "Snowflake", "Databricks", "dbt",
        "R", "MATLAB", "SAS", "SPSS", "Stata",
        "Windows Server", "Active Directory", "VMware",
        "Networking", "Cybersecurity", "Penetration Testing",
        "Project Management", "Business Intelligence",
    ]
    text_lower = text.lower()
    found = []
    for skill in known_skills:
        if skill.lower() in text_lower:
            found.append(skill)
    return found[:20]  # cap at 20


def _extract_experience(text: str) -> list:
    """Extract job entries from experience section."""
    jobs = []
    # Look for patterns like "Title at Company" or "Title, Company"
    lines = text.split("\n")
    current_job = None

    for line in lines:
        line = line.strip()
        if not line:
            continue
        # Detect job title lines (short, capitalized, no bullets)
        if (len(line) < 100 and not line.startswith(("•", "-", "*", "·"))
                and any(c.isupper() for c in line[:5] if c.isalpha())):
            if current_job and current_job.get("title"):
                jobs.append(current_job)
            current_job = {"title": line, "company": "", "duration_months": 24,
                          "description": ""}
        elif current_job:
            if not current_job["description"]:
                current_job["description"] = line
            else:
                current_job["description"] += " " + line

    if current_job and current_job.get("title"):
        jobs.append(current_job)

    # Trim descriptions
    for job in jobs:
        job["description"] = job["description"][:300]
        if not job["company"]:
            job["company"] = "Company"

    return jobs[:5]  # max 5 jobs


def parse_resume_text(raw_text: str, category: str, candidate_id: int,
                      rng: random.Random) -> dict:
    """Parse resume using text extraction (no LLM needed for structure)."""
    name = _generate_name(rng)
    sections = _extract_sections(raw_text)
    skills = _extract_skills_from_text(raw_text)

    # Use extracted headline or fall back to category
    headline = _extract_headline(raw_text)
    if headline.lower() in ("professional", "candidate"):
        headline = category.replace("-", " ").title()

    # Extract summary
    summary_text = sections.get("summary", sections.get("professional summary", ""))
    summary = summary_text.strip().split("\n")[0][:200] if summary_text else ""

    # Extract experience
    exp_text = sections.get("experience", sections.get("work experience", ""))
    experience = _extract_experience(exp_text) if exp_text else []
    if not experience:
        experience = [{"title": headline, "company": "Company",
                      "duration_months": 24, "description": "Professional experience."}]

    # Extract education
    edu_text = sections.get("education", "")
    education = []
    if edu_text:
        for line in edu_text.split("\n"):
            line = line.strip()
            if any(deg in line.lower() for deg in ["bachelor", "master", "bs ", "ms ", "phd", "b.s", "m.s", "mba"]):
                year_match = re.search(r'20\d{2}|19\d{2}', line)
                education.append({
                    "degree": line[:80],
                    "school": "University",
                    "year": int(year_match.group()) if year_match else 2018,
                })
                break
    if not education:
        education = [{"degree": "BS", "school": "University", "year": 2018}]

    # Build skills with synthetic endorsements
    skill_list = []
    for s in skills:
        skill_list.append({
            "name": s,
            "endorsements": rng.randint(2, 45),
            "years": round(rng.uniform(1.0, 7.0), 1),
        })

    # Compute career months for metadata
    career_months = sum(j.get("duration_months", 24) for j in experience)

    return {
        "candidate_id": candidate_id,
        "is_fraud": False,
        "name": name,
        "headline": headline,
        "summary": summary,
        "location": "",
        "experience": experience,
        "education": education,
        "skills": skill_list,
        "screening_qa": {
            "question": "Tell me about a time you had to debug a complex technical issue in production.",
            "answer": "",  # Will be filled by LLM
        },
        "profile_metadata": {
            "skills_added_over_months": max(12, int(career_months * rng.uniform(0.6, 1.2))),
            "profile_completeness_score": round(rng.uniform(0.55, 0.82), 2),
            "edit_burst_days": rng.randint(90, 500),
        },
    }


# ---------------------------------------------------------------------------
# LLM-powered screening QA + adversarial generation
# ---------------------------------------------------------------------------

def parse_resume(raw_text: str, category: str, candidate_id: int,
                 rng: random.Random, backend: str = "local") -> dict:
    """Parse resume: text extraction for structure, LLM for screening QA."""
    # Step 1: Text-based structural extraction (reliable, no LLM)
    parsed = parse_resume_text(raw_text, category, candidate_id, rng)

    # Step 2: Use LLM only for the screening QA answer (creative content)
    skills_str = ", ".join(s["name"] for s in parsed["skills"][:10])
    companies_str = ", ".join(j["company"] for j in parsed["experience"][:3])

    prompt = SCREENING_QA_PROMPT.format(
        name=parsed["name"], headline=parsed["headline"],
        skills=skills_str, companies=companies_str,
    )

    try:
        answer = _call_llm(
            "You generate realistic screening answers for job candidates. Be specific and detailed.",
            prompt, backend=backend,
        )
        # Clean up — take just the answer text
        answer = answer.strip().strip('"').strip()
        if len(answer) > 30:
            parsed["screening_qa"]["answer"] = answer[:500]
        else:
            parsed["screening_qa"]["answer"] = _fallback_screening_answer(parsed, rng)
    except Exception:
        parsed["screening_qa"]["answer"] = _fallback_screening_answer(parsed, rng)

    return parsed


def _fallback_screening_answer(parsed: dict, rng: random.Random) -> str:
    """Generate a reasonable screening answer without LLM."""
    skills = [s["name"] for s in parsed.get("skills", [])[:3]]
    skill = skills[0] if skills else "the system"
    company = parsed["experience"][0]["company"] if parsed.get("experience") else "my previous company"

    templates = [
        f"At {company}, we had a production incident where {skill} started throwing timeout errors after a deployment. The root cause was a misconfigured connection pool — we'd set max_connections to 10 but the new service was opening 50+ concurrent requests. I added connection pooling with a 30-second timeout and the p99 latency dropped from 12s to 200ms.",
        f"We discovered that our {skill} pipeline was silently dropping records — about 3% of incoming data was being lost. After digging through logs for two days, I found that the deserializer was choking on a specific Unicode character in customer names. We added a sanitization step and set up a dead-letter queue. Haven't lost a record since.",
        f"Our {skill} cluster at {company} went down during peak traffic — 50k requests/minute hitting a service that could only handle 20k. I set up circuit breakers and added a Redis cache layer for the most frequently accessed endpoints. Response time went from 8 seconds to 150ms and we haven't had a repeat incident.",
    ]
    return rng.choice(templates)


def generate_adversarial_fraud(real_resume: dict, fraud_id: int,
                                rng: random.Random, backend: str = "local") -> dict:
    """Generate adversarial fraud: deterministic corruption + LLM for generic QA."""
    import copy
    fraud = copy.deepcopy(real_resume)

    # --- Deterministic corruption (reliable, no LLM) ---

    # Inflate headline
    buzzword_titles = ["ML Engineer", "Cloud Architect", "Data Scientist",
                       "Full Stack Developer", "DevOps Engineer", "AI Specialist"]
    extra_titles = rng.sample(buzzword_titles, min(3, len(buzzword_titles)))
    fraud["headline"] = f"{fraud.get('headline', 'Engineer')} | {' | '.join(extra_titles)}"

    # Generic summary
    fraud["summary"] = rng.choice([
        "Results-driven professional with extensive experience leveraging cutting-edge technologies to deliver scalable, high-performance solutions that drive business value.",
        "Highly motivated and accomplished technology leader with a proven track record of architecting enterprise-grade solutions and driving digital transformation initiatives.",
        "Dynamic and innovative professional dedicated to building robust, scalable systems using industry best practices and modern technology stacks.",
    ])

    # Generic company names and descriptions
    generic_companies = ["DataTech Solutions", "CloudScale Systems", "InnovateTech Corp",
                         "DataFlow Analytics", "TechVantage Group", "Nexus Digital",
                         "Synergy Technologies", "Quantum Leap IT", "CoreBridge Systems"]
    for i, job in enumerate(fraud.get("experience", [])):
        job["company"] = generic_companies[i % len(generic_companies)]
        job["duration_months"] = rng.randint(8, 18)
        job["description"] = rng.choice([
            "Architected and implemented enterprise-grade solutions utilizing industry best practices. Leveraged advanced technologies to ensure maximum scalability and performance.",
            "Designed and deployed cutting-edge systems using modern frameworks and cloud-native architectures. Drove significant improvements in system reliability and performance.",
            "Led development of comprehensive data platforms using state-of-the-art technologies. Implemented best-in-class monitoring and observability solutions.",
        ])

    # Add buzzword skills
    buzzwords = ["Kubernetes", "MLOps", "LangChain", "Vector Databases", "Terraform",
                 "GraphQL", "Apache Flink", "dbt", "Snowflake", "Databricks",
                 "Ray", "Prefect", "Great Expectations", "Feature Store"]
    existing_names = {s["name"] for s in fraud.get("skills", [])}
    for bw in rng.sample(buzzwords, min(rng.randint(5, 8), len(buzzwords))):
        if bw not in existing_names:
            fraud["skills"].append({"name": bw})

    # Generic education
    generic_schools = ["State Technical University", "Online University",
                       "National Institute of Technology", "Global Tech Academy"]
    for edu in fraud.get("education", []):
        edu["school"] = rng.choice(generic_schools)

    # Set fraud metadata
    fraud["candidate_id"] = fraud_id
    fraud["is_fraud"] = True

    # Set fraud profile_metadata (suspicious patterns)
    fraud["profile_metadata"] = {
        "skills_added_over_months": rng.randint(1, 5),
        "profile_completeness_score": round(rng.uniform(0.92, 1.0), 2),
        "edit_burst_days": rng.randint(3, 12),
    }

    # Normalize skills and make endorsements uniform
    raw_skills = fraud.get("skills", [])
    normalized_skills = []
    base_endorsement = rng.randint(20, 35)
    for skill in raw_skills:
        if isinstance(skill, str):
            skill = {"name": skill}
        elif isinstance(skill, dict) and "name" not in skill:
            continue
        skill["endorsements"] = base_endorsement + rng.randint(-2, 2)
        skill["years"] = skill.get("years") or round(rng.uniform(3.0, 6.5), 1)
        normalized_skills.append(skill)
    fraud["skills"] = normalized_skills

    # --- LLM for generic screening QA (the one creative part) ---
    skills_str = ", ".join(s["name"] for s in fraud["skills"][:10])
    domain = fraud.get("headline", "Technology").split("|")[0].strip()

    try:
        answer = _call_llm(
            "You generate generic, AI-sounding screening answers. Be vague and use buzzwords.",
            ADVERSARIAL_QA_PROMPT.format(domain=domain, skills=skills_str),
            backend=backend,
        )
        answer = answer.strip().strip('"').strip()
        if len(answer) > 30:
            fraud["screening_qa"]["answer"] = answer[:500]
        else:
            fraud["screening_qa"]["answer"] = _fallback_generic_answer(rng)
    except Exception:
        fraud["screening_qa"]["answer"] = _fallback_generic_answer(rng)

    return fraud


def _fallback_generic_answer(rng: random.Random) -> str:
    """Generic ChatGPT-style screening answer (no LLM needed)."""
    return rng.choice([
        "I have extensive experience debugging complex technical issues in production environments. My approach involves systematic analysis of logs, metrics, and data lineage to identify root causes. I leverage observability tools and implement comprehensive monitoring solutions to ensure system reliability and data quality.",
        "Throughout my career, I have developed a robust methodology for troubleshooting production issues. I utilize advanced diagnostic tools and systematic debugging approaches to quickly identify and resolve critical system failures. My comprehensive approach ensures minimal downtime and optimal system performance.",
        "I am highly experienced in managing and resolving complex production incidents. My approach involves leveraging industry best practices for root cause analysis, implementing comprehensive monitoring dashboards, and establishing proactive alerting systems to prevent future occurrences.",
    ])


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_resume(resume: dict) -> bool:
    """Check a resume has all required KIVE fields."""
    required = ["candidate_id", "is_fraud", "name", "headline", "experience",
                "skills", "screening_qa", "profile_metadata"]
    for field in required:
        if field not in resume:
            return False
    if not resume.get("experience"):
        return False
    if not resume.get("skills"):
        return False
    qa = resume.get("screening_qa", {})
    if not qa.get("answer") or len(qa.get("answer", "")) < 20:
        return False
    meta = resume.get("profile_metadata", {})
    if "skills_added_over_months" not in meta:
        return False
    return True


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def generate_real_dataset(n_legit: int = 250, n_fraud: int = 250,
                          rate_limit: float = 1.0, seed: int = 42,
                          backend: str = "local") -> list:
    """
    Full pipeline: download real resumes, parse via LLM, generate adversarial fraud.

    Args:
        n_legit: Number of legit resumes to produce
        n_fraud: Number of fraud resumes to produce (paired with legit)
        rate_limit: Seconds between API calls
        seed: Random seed
    """
    rng = random.Random(seed)

    # Step 1: Download
    raw = download_resumes()

    # Step 2: Filter to tech
    tech = filter_tech_resumes(raw)
    print(f"  Filtered to {len(tech)} tech-relevant resumes")

    if len(tech) < n_legit:
        print(f"  Warning: only {len(tech)} tech resumes available, using all")
        n_legit = len(tech)
        n_fraud = min(n_fraud, n_legit)

    # Step 3: Sample
    rng.shuffle(tech)
    selected = tech[:n_legit]

    # Step 4: Parse real resumes
    print(f"\n  Parsing {len(selected)} resumes via {backend}...")
    parsed_legit = []
    for i, raw_resume in enumerate(selected):
        print(f"    [{i+1}/{len(selected)}] Parsing...", end=" ", flush=True)
        try:
            parsed = parse_resume(
                raw_resume["resume_str"],
                raw_resume["category"],
                candidate_id=i + 1,
                rng=rng,
                backend=backend,
            )
            if parsed and validate_resume(parsed):
                parsed_legit.append(parsed)
                print("OK")
            else:
                print("SKIP (validation failed)")
        except Exception as e:
            print(f"FAILED ({e})")

        if rate_limit > 0:
            time.sleep(rate_limit)

    print(f"  Parsed {len(parsed_legit)} legit resumes successfully")

    # Save intermediate parsed data
    write_jsonl(parsed_legit, "data/parsed_legit.jsonl")

    # Step 5: Generate adversarial fraud versions
    n_fraud = min(n_fraud, len(parsed_legit))
    print(f"\n  Generating {n_fraud} adversarial fraud resumes via {backend}...")
    fraud_resumes = []
    for i, legit in enumerate(parsed_legit[:n_fraud]):
        print(f"    [{i+1}/{n_fraud}] Generating fraud from candidate {legit['candidate_id']}...",
              end=" ", flush=True)
        try:
            fraud = generate_adversarial_fraud(
                legit,
                fraud_id=n_legit + i + 1,
                rng=rng,
                backend=backend,
            )
            if fraud and validate_resume(fraud):
                fraud_resumes.append(fraud)
                print("OK")
            else:
                print("SKIP (validation failed)")
        except Exception as e:
            print(f"FAILED ({e})")

        if rate_limit > 0:
            time.sleep(rate_limit)

    print(f"  Generated {len(fraud_resumes)} fraud resumes successfully")

    # Combine
    all_resumes = parsed_legit + fraud_resumes
    rng.shuffle(all_resumes)

    return all_resumes


def split_dataset(resumes: list, test_ratio: float = 0.2,
                  seed: int = 42) -> tuple:
    """Stratified split into train/test."""
    rng = random.Random(seed)

    legit = [r for r in resumes if not r["is_fraud"]]
    fraud = [r for r in resumes if r["is_fraud"]]

    rng.shuffle(legit)
    rng.shuffle(fraud)

    n_test_legit = max(1, int(len(legit) * test_ratio))
    n_test_fraud = max(1, int(len(fraud) * test_ratio))

    test = legit[:n_test_legit] + fraud[:n_test_fraud]
    train = legit[n_test_legit:] + fraud[n_test_fraud:]

    rng.shuffle(test)
    rng.shuffle(train)

    return train, test


def generate(n_legit: int = 250, n_fraud: int = 250,
             tracker: WandbTracker = None, rate_limit: float = 1.0,
             backend: str = "local"):
    """Entry point matching generator.generate() signature."""
    print(f"\n{'='*55}")
    print(f"  REAL DATA PIPELINE")
    print(f"  Target: {n_legit} legit + {n_fraud} fraud resumes")
    print(f"{'='*55}")

    all_resumes = generate_real_dataset(
        n_legit=n_legit, n_fraud=n_fraud, rate_limit=rate_limit,
        backend=backend,
    )

    train, test = split_dataset(all_resumes)

    # Write outputs
    write_jsonl(all_resumes, "data/all.jsonl")
    write_jsonl(train, "data/train.jsonl")
    write_jsonl(test, "data/test.jsonl")

    n_legit_actual = sum(1 for r in all_resumes if not r["is_fraud"])
    n_fraud_actual = sum(1 for r in all_resumes if r["is_fraud"])

    print(f"\n  Dataset: {len(all_resumes)} total ({n_legit_actual} legit, {n_fraud_actual} fraud)")
    print(f"  Train: {len(train)} | Test: {len(test)}")
    print(f"  Saved to data/train.jsonl, data/test.jsonl, data/all.jsonl")

    if tracker:
        try:
            tracker.log_metrics(0, {
                "n_legit": n_legit_actual,
                "n_fraud": n_fraud_actual,
                "n_total": len(all_resumes),
                "data_source": "opensporks/resumes + adversarial",
            })
        except Exception:
            pass

    return train, test


if __name__ == "__main__":
    import argparse
    from dotenv import load_dotenv
    load_dotenv()

    parser = argparse.ArgumentParser(description="Generate real + adversarial fraud dataset")
    parser.add_argument("--n-legit", type=int, default=250)
    parser.add_argument("--n-fraud", type=int, default=250)
    parser.add_argument("--rate-limit", type=float, default=0.5,
                        help="Seconds between API calls")
    parser.add_argument("--backend", default="local", choices=["local", "gemini"],
                        help="LLM backend: 'local' for Qwen on GPU, 'gemini' for API")
    args = parser.parse_args()

    generate(n_legit=args.n_legit, n_fraud=args.n_fraud,
             rate_limit=args.rate_limit, backend=args.backend)
