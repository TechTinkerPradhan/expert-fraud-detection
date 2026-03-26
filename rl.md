# RL Agent for Fraud Detection

## Overview

The RL agent uses **tabular Q-learning with linear function approximation** to make hiring decisions on candidate resumes. It learns an optimal policy for deciding whether to PASS, FLAG, or PROBE a candidate based on fraud signals extracted by an upstream scoring pipeline.

The key insight: instead of using a fixed threshold on a fraud score, the RL agent learns _which combinations of signals_ matter most and _how to weight them_ through trial-and-error interaction with labeled data.

**Implementation**: `kive/agents/rl.py`

---

## Architecture

```
                    +-----------------+
                    |  Scored Resume  |
                    |  (6 features)   |
                    +--------+--------+
                             |
                             v
                    +--------+--------+
                    |  Q-Learning     |
                    |  Agent          |
                    |  Q(s,a) = Ws+b  |
                    +--------+--------+
                             |
                    +--------+--------+
                    |                  |
               PASS (0)   FLAG (1)   PROBE (2)
             "hire them" "reject"   "need more info"
```

---

## Dataset

The agent trains on **scored resumes** — resumes that have already been processed by the heuristic scoring pipeline (`kive/agents/scorer.py`). Each resume in `data/scored_train.jsonl` has:

### Raw Resume Fields (from real data pipeline)
```json
{
  "candidate_id": 42,
  "is_fraud": true,
  "name": "Jordan Smith",
  "headline": "Senior Data Engineer | ML Engineer | Cloud Architect",
  "experience": [
    {"title": "Senior Data Engineer", "company": "DataTech Solutions", "duration_months": 12, "description": "..."}
  ],
  "skills": [
    {"name": "Python", "endorsements": 28, "years": 5.2},
    {"name": "Kubernetes", "endorsements": 27, "years": 4.8}
  ],
  "screening_qa": {
    "question": "Tell me about a time you had to debug a complex technical issue in production.",
    "answer": "I have extensive experience debugging complex technical issues..."
  },
  "profile_metadata": {
    "skills_added_over_months": 3,
    "profile_completeness_score": 0.96,
    "edit_burst_days": 8
  }
}
```

### Scoring Signals (computed by `heuristic_score()`)

The scorer adds an `agent_scores` dict with 5 fraud signals (each 0-1):

| Signal | How It's Computed | Legit Pattern | Fraud Pattern |
|--------|-------------------|---------------|---------------|
| `screening_specificity` | Checks for digits, failure words ("bug", "pain", "nightmare"), hedging ("but", "however"), and absence of generic phrases ("best practices", "extensive experience"). Score = proportion of 4 signals present. | 0.75-1.0 (mentions real failures, uses numbers) | 0.0-0.25 (generic "best practices" language) |
| `temporal_consistency` | `min(1.0, skills_added_over_months / 60)`. How gradually skills were acquired. | 0.4-1.0 (skills spread over years) | 0.02-0.08 (all skills added in 1-5 months) |
| `skill_coherence` | Endorsement variance / 200. High variance = organic (some skills popular, others niche). Low variance = suspicious (all ~28 endorsements). | 0.3-1.0 (endorsements: 2, 7, 45, 12...) | 0.0-0.05 (endorsements: 27, 28, 29, 26...) |
| `profile_naturalness` | `1.0 - profile_completeness_score`. Incomplete profiles are more natural — real people don't fill out every field. | 0.18-0.45 (completeness 55-82%) | 0.0-0.08 (completeness 92-100%) |
| `fraud_score` | Weighted combination: `1 - (specificity*0.35 + temporal*0.25 + coherence*0.15 + naturalness*0.15 + burst*0.10)` | 0.20-0.50 | 0.78-0.99 |

The RL agent does NOT use `fraud_score` as a direct threshold — it receives all 5 signals plus `experience_density` as its observation, and learns its own weighting.

---

## State Space (Observation)

The agent observes a **6-dimensional continuous vector** extracted from each scored resume by `extract_obs()`:

```python
observation = [
    screening_specificity,    # 0-1, how specific/genuine the screening answer is
    temporal_consistency,     # 0-1, how gradually skills were acquired
    skill_coherence,          # 0-1, how varied endorsement counts are
    profile_naturalness,      # 0-1, inverse of profile completeness
    fraud_score_raw,          # 0-1, heuristic composite score
    experience_density,       # 0-1, min(1, (n_jobs * avg_duration) / 120)
]
```

`experience_density` is computed directly from the resume's experience section:
```python
n_jobs = len(experience)
avg_duration = sum(duration_months) / n_jobs
experience_density = min(1.0, (n_jobs * avg_duration) / 120)
```

This captures whether the candidate has substantial work history (high density) or thin/short stints (low density).

---

## Action Space

Three discrete actions:

| Action | ID | Meaning | When It's Right |
|--------|----|---------|-----------------|
| **PASS** | 0 | Approve the candidate | Legitimate resume |
| **FLAG** | 1 | Flag as fraudulent, reject | Fraudulent resume |
| **PROBE** | 2 | Request additional investigation | Uncertain cases |

PROBE is a special action — the agent can take it once per episode to get a slightly perturbed observation (simulating gathering more information), then must decide PASS or FLAG on the next step.

---

## Reward Function

The reward function encodes **asymmetric business costs** — missing a fraud case is much worse than a false flag:

| Action | Candidate is FRAUD | Candidate is LEGIT |
|--------|--------------------|--------------------|
| **PASS** (hire) | **-2.0** (worst: missed fraud) | **+1.0** (correct hire) |
| **FLAG** (reject) | **+1.5** (caught fraud) | **-0.5** (false flag) |
| **PROBE** (first time) | -0.05 (small info cost) | -0.05 (small info cost) |
| **PROBE** (second time) | +0.3 (minor positive) | -0.1 (wasted effort) |

The asymmetry is deliberate:
- **Catching fraud (+1.5)** is rewarded more than a correct hire (+1.0) because the business impact of fraud is severe
- **Missing fraud (-2.0)** is the worst outcome — 4x the penalty of a false flag (-0.5)
- **PROBE** has a small cost (-0.05) to discourage always probing, but allows the agent to "look again" when uncertain

---

## Policy: Linear Q-Learning

### Model

The agent uses **linear function approximation** for Q-values:

```
Q(s, a) = W[a] . s + b[a]
```

Where:
- `W` is a 3x6 weight matrix (3 actions, 6 observation features)
- `b` is a 3-dimensional bias vector
- `s` is the 6-dim observation vector

This is intentionally simple — a linear model is interpretable and sufficient for a 6-feature, 3-action problem.

### Training Algorithm

Standard Q-learning with epsilon-greedy exploration:

```
For each episode:
    1. Sample a resume from the training set
    2. Observe state s = extract_obs(resume)
    3. Choose action a:
       - With probability epsilon: random action
       - Otherwise: a = argmax_a Q(s, a)
    4. Execute action, receive reward r and next state s'
    5. TD update:
       target = r                           (if terminal)
       target = r + gamma * max_a' Q(s', a') (if PROBE, not terminal)

       For each feature i:
         W[a][i] += lr * (target - Q(s,a)) * s[i]
       b[a] += lr * (target - Q(s,a))
    6. Decay epsilon
```

### Hyperparameters

| Parameter | Value | Purpose |
|-----------|-------|---------|
| Learning rate | 0.05 | TD update step size |
| Gamma (discount) | 0.95 | Future reward weight (matters for PROBE -> PASS/FLAG sequences) |
| Epsilon start | 1.0 | Initial exploration rate (fully random) |
| Epsilon end | 0.05 | Minimum exploration rate |
| Epsilon decay | 0.97 | Per-episode multiplicative decay |
| Episodes | 500 | Number of training episodes |

Epsilon decays from 1.0 to 0.05 over ~150 episodes, then the agent mostly exploits its learned policy for the remaining ~350 episodes.

### Episode Structure

Each episode processes one resume with up to 2 steps:

1. **Step 1**: Agent sees observation, chooses PASS, FLAG, or PROBE
   - If PASS or FLAG → episode ends, terminal reward given
   - If PROBE → small cost (-0.05), agent gets a noisy re-observation
2. **Step 2** (only after PROBE): Agent sees perturbed observation, must choose PASS or FLAG
   - Episode ends, terminal reward given

The PROBE mechanism adds Gaussian noise (sigma=0.04) to each feature, simulating the imperfect information gained from additional investigation.

---

## Learned Weights (Interpretation)

After training on 500 episodes with our dataset, the agent learned these weights:

### FLAG action (detecting fraud)
```
fraud_score_raw            +1.337   ████████████████████  (strongest signal)
skill_coherence            -0.864   ────────────────────  (low coherence = flag)
screening_specificity      -0.690   ──────────────────    (generic answers = flag)
temporal_consistency       -0.605   ─────────────────     (burst addition = flag)
profile_naturalness        -0.520   ───────────────       (too complete = flag)
experience_density         -0.138   ───                   (minor signal)
```

### PASS action (approving candidates)
```
screening_specificity      +0.541   ████████████████      (specific answers = pass)
skill_coherence            +0.541   ████████████████      (varied endorsements = pass)
fraud_score_raw            -0.383   ──────────────        (low fraud score = pass)
temporal_consistency       +0.346   ████████████          (gradual growth = pass)
profile_naturalness        +0.324   ██████████            (incomplete profile = pass)
experience_density         +0.095   ███                   (minor signal)
```

### PROBE action (investigating further)
```
All weights near zero (0.01-0.14)
```

The agent learned that PROBE is almost never worth it — the signals are strong enough for direct PASS/FLAG decisions. This makes sense given our dataset where fraud signals are fairly clear.

**Key takeaway**: The agent independently discovered that `fraud_score_raw` is the strongest FLAG signal, but also learned to heavily weight `skill_coherence` and `screening_specificity` — features that capture the core "ChatGPT expert" pattern of uniform endorsements and generic answers.

---

## Evaluation Results

Evaluated on 100 test resumes (50 fraud, 50 legit):

| Metric | Value |
|--------|-------|
| **Accuracy** | 98.0% |
| **Precision** | 96.2% |
| **Recall** | 100.0% |
| **F1 Score** | 98.0% |
| **Miss Rate** | 0.0% |
| **PROBE Rate** | 0.0% |

The agent achieves **zero missed frauds** (100% recall) with only 2 false positives out of 50 legit candidates. It never uses PROBE, having learned that direct classification is sufficient.

### Comparison with Other Systems

| System | Accuracy | F1 | Miss Rate |
|--------|----------|-----|-----------|
| **RL Agent** | **98.0%** | **98.0%** | **0.0%** |
| Gemini Multi-Agent (API) | 95.0% | 95.2% | 0.0% |
| Heuristic Baseline | 92.0% | 92.6% | 0.0% |
| Qwen-3B Multi-Agent | 50.0% | 66.7% | 0.0% |

The RL agent outperforms both the heuristic it was trained on (by learning better feature weights) and the Gemini multi-agent system (by specializing on the specific decision boundary).

---

## Running the Agent

### Train and evaluate
```bash
python run_pipeline.py --train-rl --rl-episodes 500
```

### Evaluate only (loads saved weights)
```python
from kive.agents.rl import QAgent, FraudEnv, evaluate
from kive.data.loader import read_jsonl, read_json

test_data = read_jsonl("data/scored_test.jsonl")
env = FraudEnv(test_data)
agent = QAgent()
agent.load("data/rl_agent.json")
metrics = evaluate(env, agent, len(test_data))
```

### Score a single resume
```python
from kive.agents.rl import QAgent, extract_obs, ACTIONS

agent = QAgent()
agent.load("data/rl_agent.json")

obs = extract_obs(scored_resume)  # 6-dim vector
action = agent.act(obs, greedy=True)
print(f"Decision: {ACTIONS[action]}")  # PASS, FLAG, or PROBE
```

---

## Files

| File | Purpose |
|------|---------|
| `kive/agents/rl.py` | Environment, agent, training loop, evaluation |
| `kive/agents/scorer.py` | Upstream scoring (produces the 6 features) |
| `data/scored_train.jsonl` | Training data (400 scored resumes) |
| `data/scored_test.jsonl` | Test data (100 scored resumes) |
| `data/rl_agent.json` | Saved agent weights (W matrix + bias) |
| `data/rl_metrics.json` | Evaluation metrics |
| `data/rl_training_rewards.json` | Per-episode rewards (for dashboard plots) |
