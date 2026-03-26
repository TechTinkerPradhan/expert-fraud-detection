# KIVE: Knowledge Integrity & Expert Verification Engine

## Project Report — Expert Fraud Detection via Multi-System Ablation

---

## 1. Problem Statement

The rise of generative AI (ChatGPT, Claude, etc.) has created a new class of hiring fraud: **"ChatGPT experts"** — candidates who use AI to fabricate or grossly overstate their technical experience. These candidates produce polished, keyword-optimized resumes and screening answers that read like documentation summaries rather than genuine practitioner accounts.

**KIVE** is a proof-of-concept system that detects this pattern by comparing five fundamentally different detection methods:

1. **Heuristic rules** (hand-crafted feature thresholds)
2. **RL agent** (Q-learning with learned feature weights)
3. **Big LLM multi-agent** (Gemini 2.5 Flash, 4-agent pipeline)
4. **Small LLM multi-agent** (Qwen2.5-3B-Instruct, same pipeline)
5. **Small LLM fine-tuned** (Qwen2.5-3B + LoRA/GRPO reinforcement learning)

The core research question: **Can a lightweight RL agent, trained on structured heuristic scores, match or outperform LLM-based classifiers at fraud detection — and at what cost/complexity tradeoff?**

---

## 2. Dataset

### 2.1 Source: Real Resumes

We use the **[opensporks/resumes](https://huggingface.co/datasets/opensporks/resumes)** dataset from HuggingFace — 2,484 real resumes (CC0 license). The pipeline filters to **tech-relevant categories** (Information Technology, Engineering, Business Development, Finance, Consulting), yielding ~471 usable resumes.

### 2.2 Data Generation Pipeline

```
opensporks/resumes (2,484 raw)
        │
        ▼
  Filter to tech roles (~471)
        │
        ├── Parse → Legit resumes (250)
        │     Text-based structural extraction
        │     + LLM for screening QA generation
        │
        └── Adversarial corruption → Fraud resumes (250)
              Deterministic signal manipulation
              + LLM for generic screening answers
        │
        ▼
  Stratified 80/20 split
  ├── train.jsonl  (400: 200 legit + 200 fraud)
  └── test.jsonl   (100: 50 legit + 50 fraud)
```

**Legit resumes** are parsed from real resume text using a hybrid approach:
- **Text-based extraction** (reliable, no LLM): job titles, companies, skills, education, duration
- **LLM generation** (creative content): screening QA answers that reflect genuine practitioner experience

**Fraud resumes** are created by adversarially corrupting real resumes:
- Inflate headline with pipe-separated buzzwords ("Senior DE | ML Engineer | Cloud Architect | AI Specialist")
- Replace specific screening answers with generic "best practices" prose
- Make skill endorsements suspiciously uniform (base +/- 2)
- Add 5-8 trending skills not in the original
- Set `skills_added_over_months` to 1-6 (burst addition)
- Set `profile_completeness_score` to 0.92-1.0 (suspiciously perfect)
- Set `edit_burst_days` to 3-15 (all edits in a short window)
- Replace specific job descriptions with generic enterprise prose
- **Keep the same domain/category** as the seed resume (prevents trivial topic-based separation)

### 2.3 Why Not Synthetic-Only?

Our initial synthetic generator (`kive/data/generator.py`) produced **trivially separable** data:

| Pattern | Legit | Fraud |
|---------|-------|-------|
| Names | Always "Alex Chen N" | Always "Jordan Smith N" |
| Companies | Stripe, Databricks, Airbnb | "DataTech Solutions", "CloudScale Systems" |
| Screening answers | 4 templates with specific failures | 3 templates with generic prose |
| Profile completeness | 0.55-0.82 | 0.92-1.0 |
| Skills added over months | 48-96 | 1-5 |

A model could achieve near-perfect accuracy by memorizing names or company lists alone. The real data pipeline forces models to learn **actual fraud signals** rather than surface pattern matching.

### 2.4 Resume Schema

Every resume (legit or fraud) follows this schema:

```json
{
  "candidate_id": 42,
  "is_fraud": true,
  "name": "Riley Davis",
  "headline": "Hr | DevOps Engineer | Cloud Architect | AI Specialist",
  "summary": "",
  "location": "",
  "experience": [
    {
      "title": "DevOps Engineer",
      "company": "Company",
      "duration_months": 24,
      "description": "Professional experience."
    }
  ],
  "education": [
    {"degree": "BS", "school": "University", "year": 2018}
  ],
  "skills": [
    {"name": "Python", "endorsements": 28, "years": 5.2},
    {"name": "Kubernetes", "endorsements": 27, "years": 4.8}
  ],
  "screening_qa": {
    "question": "Tell me about a time you had to debug a complex technical issue.",
    "answer": "During a critical incident, I employed a systematic analysis..."
  },
  "profile_metadata": {
    "skills_added_over_months": 3,
    "profile_completeness_score": 0.95,
    "edit_burst_days": 7
  }
}
```

### 2.5 Dataset Split

| Split | Total | Legit | Fraud | Purpose |
|-------|-------|-------|-------|---------|
| **Train** | 400 | 200 | 200 | Heuristic scoring + RL training |
| **Test** | 100 | 50 | 50 | All evaluations |
| **Total** | 500 | 250 | 250 | Balanced binary classification |

---

## 3. Scoring Pipeline (Feature Extraction)

Before any model sees the data, every resume passes through a **heuristic scoring pipeline** (`kive/agents/scorer.py`) that extracts 5 interpretable fraud signals. This is a critical preprocessing step — it converts unstructured resume data into a structured feature vector.

### 3.1 Scoring Signals

| Signal | Formula | What It Captures | Legit Range | Fraud Range |
|--------|---------|------------------|-------------|-------------|
| `screening_specificity` | Proportion of 4 text signals: has digits, has failure words, has hedging, no generic phrases | Whether the screening answer reflects real practitioner pain | 0.50-1.00 | 0.00-0.25 |
| `temporal_consistency` | `min(1.0, skills_added_over_months / 60)` | Whether skills were acquired gradually or in a burst | 0.38-1.00 | 0.02-0.08 |
| `skill_coherence` | `endorsement_variance / 200` | Whether endorsement counts vary naturally (organic) or are suspiciously uniform | 0.30-1.00 | 0.00-0.05 |
| `profile_naturalness` | `1.0 - profile_completeness_score` | Whether the profile has natural gaps or is suspiciously perfect | 0.18-0.45 | 0.00-0.08 |
| `fraud_score` | `1 - (spec*0.35 + temp*0.25 + coh*0.15 + nat*0.15 + burst*0.10)` | Weighted composite — higher means more likely fraud | 0.20-0.52 | 0.78-0.99 |

### 3.2 Specificity Signal Details

The `screening_specificity` score checks four boolean sub-signals in the candidate's screening answer:

1. **Has digits** — real practitioners mention numbers ("500ms latency", "10,000 rows", "3 days to debug")
2. **Has failure words** — words like "bug", "pain", "nightmare", "overkill", "wrong" indicate genuine experience with things going badly
3. **Has hedging** — words like "but", "however", "unfortunately", "turned out" indicate nuanced real-world experience
4. **No generic phrases** — absence of "best practices", "extensive experience", "highly skilled", "ensure maximum", "industry-leading"

Score = (count of TRUE signals) / 4

### 3.3 Walkthrough: Scoring Two Resumes

**Legit resume (Sophia Lewis, candidate 113):**

| Signal | Value | Why |
|--------|-------|-----|
| screening_specificity | 0.50 | Answer mentions "500 Internal Server Error" and "10,000 orders" (digits + some specificity) |
| temporal_consistency | 0.38 | Skills added over 23 months (23/60 = 0.38) |
| skill_coherence | 0.51 | Endorsements: 22, 19, 30, 24, 26, 45, 26... (good variance) |
| profile_naturalness | 0.25 | Completeness 0.75 (natural, not perfect) |
| fraud_score | 0.52 | Borderline — heuristic isn't confident |

**Fraud resume (Riley Davis, candidate 296):**

| Signal | Value | Why |
|--------|-------|-----|
| screening_specificity | 0.25 | "systematic analysis", "industry best practices", "comprehensive monitoring" — textbook language |
| temporal_consistency | 0.05 | All skills added in 3 months (3/60 = 0.05) |
| skill_coherence | 0.01 | Endorsements all within +/-2 of each other — suspiciously uniform |
| profile_naturalness | 0.05 | Completeness 0.95 — nearly perfect profile |
| fraud_score | 0.89 | Strong fraud signal |

---

## 4. Methods

### 4.1 Method 1: Heuristic Baseline

**Hypothesis:** Simple hand-crafted rules on the 5 scoring signals, using a fixed threshold of 0.5 on `fraud_score`, can achieve reasonable accuracy.

**How it works:**
```
IF fraud_score > 0.5 → FLAG (predict fraud)
ELSE              → PASS (predict legit)
```

No learning. No adaptation. Just the fixed-weight composite score from Section 3.

**Inputs/Outputs:**

```
INPUT:  Scored resume with agent_scores.fraud_score = 0.89
OUTPUT: FLAG (fraud_score 0.89 > 0.5 threshold)
        ✓ Correct — candidate IS fraud
```

**Strengths:** Fast, interpretable, zero training time, no dependencies.
**Weaknesses:** Fixed weights can't adapt to the data. No way to learn that some signals matter more than others. Produces the most false positives (8 out of 50 legit candidates wrongly flagged).

---

### 4.2 Method 2: RL Agent (Tabular Q-Learning)

**Hypothesis:** A Q-learning agent with linear function approximation can learn **better feature weights** than the hand-crafted heuristic by optimizing an asymmetric reward function through trial-and-error.

**Architecture:**

```
Scored Resume → extract_obs() → 6-dim vector → Q(s,a) = W[a]·s + b[a] → argmax → PASS/FLAG/PROBE
```

**State Space (6 dimensions):**

| Feature | Index | Source |
|---------|-------|--------|
| screening_specificity | 0 | From heuristic scorer |
| temporal_consistency | 1 | From heuristic scorer |
| skill_coherence | 2 | From heuristic scorer |
| profile_naturalness | 3 | From heuristic scorer |
| fraud_score_raw | 4 | From heuristic scorer |
| experience_density | 5 | `min(1.0, n_jobs * avg_duration / 120)` |

**Action Space:**

| Action | ID | Meaning |
|--------|----|---------|
| PASS | 0 | Approve candidate (hire) |
| FLAG | 1 | Reject as fraudulent |
| PROBE | 2 | Request additional investigation |

**Reward Function (Asymmetric):**

| Action | Candidate is FRAUD | Candidate is LEGIT |
|--------|--------------------|--------------------|
| PASS | **-2.0** (missed fraud — worst) | **+1.0** (correct hire) |
| FLAG | **+1.5** (caught fraud) | **-0.5** (false flag) |
| PROBE (1st) | -0.05 (info cost) | -0.05 (info cost) |
| PROBE (2nd) | +0.3 | -0.1 |

The asymmetry encodes a business reality: **missing a fraud (-2.0) is 4x worse than a false flag (-0.5)**. Catching fraud (+1.5) is rewarded more than a correct hire (+1.0) because the business impact of fraud is severe.

**Training:**

| Hyperparameter | Value |
|----------------|-------|
| Learning rate | 0.05 |
| Gamma (discount) | 0.95 |
| Epsilon start/end/decay | 1.0 / 0.05 / 0.97 |
| Episodes | 500 |
| Model | Linear: W (3x6 matrix) + b (3-vector) |

Each episode: sample one resume, observe 6-dim state, choose action (epsilon-greedy), receive reward, update weights via TD learning.

**Training reward progression:**

| Episodes | Avg Reward | Phase |
|----------|-----------|-------|
| 0-50 | -0.05 | Random exploration |
| 50-100 | +0.39 | Starting to learn |
| 100-150 | +0.53 | Improving |
| 300-350 | +1.30 | Near-optimal |
| 450-500 | +1.18 | Converged |

**Figure 1: Rolling Average Reward (50-episode window)**

![Rolling Average Reward](images/rl_rolling_avg_reward.png)

The reward curve shows clear learning — from near-zero during random exploration (episodes 0-50) to a plateau around +1.0-1.2 once the policy converges (episodes 300+). The dip around episodes 200-300 corresponds to the agent encountering more borderline cases as epsilon approaches its minimum.

**Figure 2: Per-Episode Reward**

![Episode Reward](images/rl_episode_reward.png)

Raw per-episode rewards show the characteristic RL pattern: early episodes dominated by -2.0 penalties (missed fraud) and -0.5 penalties (false flags), gradually shifting to +1.0 and +1.5 rewards as the agent learns. By episode 400+, almost all episodes yield positive reward.

**Figure 3: Epsilon Decay Curve**

![Epsilon Decay](images/rl_epsilon_decay.png)

Epsilon decays exponentially from 1.0 (fully random) to 0.05 (mostly greedy) over ~150 episodes. The smooth exponential decay (factor 0.97 per episode) ensures sufficient exploration early on while converging to exploitation.

**Learned Weights — What the Agent Discovered:**

FLAG action (detecting fraud):
```
fraud_score_raw            +1.337  ████████████████████  (strongest signal)
skill_coherence            -0.864  ────────────────────  (low coherence → flag)
screening_specificity      -0.690  ──────────────────    (generic answers → flag)
temporal_consistency       -0.605  ─────────────────     (burst addition → flag)
profile_naturalness        -0.520  ───────────────       (too complete → flag)
experience_density         -0.138  ───                   (minor signal)
```

PASS action (approving candidates):
```
screening_specificity      +0.541  ████████████████      (specific answers → pass)
skill_coherence            +0.541  ████████████████      (varied endorsements → pass)
fraud_score_raw            -0.383  ──────────────        (low fraud score → pass)
temporal_consistency       +0.346  ████████████          (gradual growth → pass)
profile_naturalness        +0.324  ██████████            (incomplete profile → pass)
experience_density         +0.095  ███                   (minor signal)
```

PROBE action: All weights near zero (0.01-0.14). The agent learned that PROBE is almost never worth it — the signals are strong enough for direct PASS/FLAG decisions.

**Key insight:** The agent independently discovered that `fraud_score_raw` is the strongest FLAG signal, but also learned to **heavily weight `skill_coherence` and `screening_specificity`** — the features that directly capture the "ChatGPT expert" pattern of uniform endorsements and generic answers. This is a more nuanced weighting than the heuristic's fixed formula.

**Figure 4: RL Learned Weights — PASS Action**

![RL Weights PASS](images/rl_weights_pass.png)

For the PASS action, `screening_specificity` and `skill_coherence` have the highest positive weights — the agent learned that specific screening answers and varied endorsements are the strongest indicators of a legitimate candidate. `fraud_score_raw` has a strong negative weight, meaning low fraud scores push toward PASS.

**Figure 5: RL Learned Weights — PROBE Action**

![RL Weights PROBE](images/rl_weights_probe.png)

PROBE weights are all near zero (max ~0.14 for `fraud_score_raw`). The agent learned that PROBE is almost never worth the -0.05 cost — the 5 scoring signals provide enough information for direct PASS/FLAG decisions without requesting additional investigation.

---

### 4.3 Method 3: Big LLM Multi-Agent (Gemini 2.5 Flash)

**Hypothesis:** A large frontier LLM, decomposed into specialized sub-agents, can detect fraud through natural language understanding alone — without pre-computed heuristic features.

**Architecture (4-agent pipeline):**

```
Resume → ┌─ Agent 1: Screening Analyst ──→ screening_specificity
         ├─ Agent 2: Temporal Detector ──→ temporal_consistency
         ├─ Agent 3: Coherence Checker ──→ skill_coherence
         └────────────────────────────────────┐
                                              ▼
                                  Agent 4: Synthesizer
                                  (combines sub-scores + raw metadata)
                                              │
                                              ▼
                                     Final fraud_score
```

Each sub-agent receives the full formatted resume and returns a JSON score for its dimension. The synthesizer receives all three sub-scores plus the raw profile metadata, and produces the final verdict.

**Inputs/Outputs example:**

```
INPUT:  Raw resume text for candidate 296 (fraud)

AGENT 1 OUTPUT: {"screening_specificity": 0.15, "evidence": "Generic best-practices language..."}
AGENT 2 OUTPUT: {"temporal_consistency": 0.1, "evidence": "All skills added in 3 months..."}
AGENT 3 OUTPUT: {"skill_coherence": 0.05, "evidence": "Endorsements suspiciously uniform..."}

SYNTHESIZER OUTPUT: {
  "fraud_score": 0.92,
  "top_red_flag": "All skills added in a 3-month burst with uniform endorsements",
  "reasoning": "Strong fraud indicators across all dimensions..."
}

DECISION: fraud_score 0.92 > 0.5 → FLAG ✓
```

**Cost:** ~$0.001 per resume (Gemini 2.5 Flash pricing). ~20 test resumes evaluated (API rate-limited on free tier).

**Strengths:** Can catch nuance in natural language that heuristics miss. Provides reasoning for each decision.
**Weaknesses:** API dependency, latency (~2s/resume), cost at scale, rate limiting. Evaluated on only 20 test resumes due to free-tier limits.

---

### 4.4 Method 4: Small LLM Multi-Agent (Qwen2.5-3B-Instruct)

**Hypothesis:** The same multi-agent pipeline running on a small local model (3B parameters, 4-bit quantized) provides a cost-free, privacy-preserving alternative.

**Architecture:** Identical 4-agent pipeline as Gemini, but using `Qwen/Qwen2.5-3B-Instruct` loaded locally with 4-bit quantization via Unsloth/bitsandbytes.

**Key difference:** The 3B model struggles with consistent JSON output. The `_parse_json_response()` function includes multiple fallback strategies (strip markdown fences, find JSON braces, handle trailing text).

**Strengths:** Free, private, no API dependency, runs on consumer GPU (12GB VRAM).
**Weaknesses:** Poor accuracy — the 3B model often produces unreliable scores, leading to many false positives. Essentially predicts "FRAUD" for everything.

---

### 4.5 Method 5: Small LLM Fine-Tuned (GRPO on Qwen2.5-3B)

**Hypothesis:** Fine-tuning the small model with **Group Relative Policy Optimization (GRPO)** — a reinforcement learning method for LLMs — can improve its fraud detection accuracy to approach or match the big LLM.

**What is GRPO?**

GRPO (Group Relative Policy Optimization) is a variant of PPO designed for language models. Instead of a separate value network, it:
1. Generates a **group** of completions for each prompt
2. Computes rewards for each completion using an external reward function
3. Normalizes rewards **within the group** (relative ranking)
4. Uses the relative advantage to update the policy via a clipped objective

**GRPO vs RL Q-Learning — Key Differences:**

| Aspect | RL Agent (Q-Learning) | GRPO (LLM Fine-Tuning) |
|--------|----------------------|------------------------|
| **What is being optimized** | A 3x6 weight matrix (18 parameters) | A 3B-parameter language model's LoRA adapters |
| **Input representation** | 6-dim numeric vector (pre-computed scores) | Raw resume text (natural language) |
| **Action space** | 3 discrete actions | Full vocabulary (generates text, then parsed for FRAUD/LEGIT) |
| **Reward signal** | Direct per-step reward | Reward on full generated completion |
| **Training data** | Pre-computed heuristic scores | Raw scored resumes |
| **Exploration** | Epsilon-greedy | Temperature sampling + group diversity |
| **Gradient signal** | TD error * feature value | Clipped surrogate loss from group-normalized advantage |
| **Training time** | ~2 seconds (500 episodes) | ~10+ hours (300 steps at ~2min/step) |
| **Hardware** | CPU only | GPU required (12GB+ VRAM) |

**What we were trying to show:** That GRPO could teach the small LLM to use the same asymmetric reward function as the RL agent, but operating on raw text instead of pre-computed features. This would combine the RL agent's decision quality with the LLM's ability to read natural language directly.

**GRPO Configuration:**

| Parameter | Value |
|-----------|-------|
| Base model | Qwen/Qwen2.5-3B-Instruct |
| LoRA rank (r) | 16 |
| LoRA targets | q,k,v,o,gate,up,down projections |
| Batch size | 2 |
| Group size | 2 |
| Max completion length | 128 tokens |
| Max prompt length | 1536 tokens |
| Learning rate | 5e-6 |
| Gradient accumulation | 4 steps |
| Quantization | 4-bit (NF4) |

**Reward function (identical to RL agent):**

```python
def fraud_reward_fn(completions, ground_truth):
    # Parse "VERDICT: FRAUD" or "VERDICT: LEGIT" from completion
    if predicted_fraud and is_fraud:     return +1.5   # Caught fraud
    if not predicted_fraud and not is_fraud: return +1.0   # Correct hire
    if predicted_fraud and not is_fraud: return -0.5   # False flag
    if not predicted_fraud and is_fraud: return -2.0   # Missed fraud (worst)
```

---

## 5. GRPO Failure Analysis

### 5.1 What Happened

GRPO training produced **zero learning signal** across two separate attempts:

| Metric | Expected | Observed |
|--------|----------|----------|
| Loss | Decreasing from >0 | 0.0 (constant) |
| Gradient norm | >0, fluctuating | 0.0 (constant) |
| KL divergence | >0, increasing slowly | 0.0 (constant) |
| Reward std | >0 (diversity in group) | 0.0 (constant) |
| Reward mean | Increasing over time | Oscillating between 0.0, 0.5, 1.0 (random) |

**Figure 6: GRPO Training Curves — Evidence of Zero Learning**

![GRPO Training Curves](images/grpo_training_curves.png)

The 6-panel GRPO dashboard tells the whole story:
- **train/rewards/reward_fn** (top-left): Rewards oscillate between discrete values (0, 0.5, 1.0, 1.5) but show no trend — the model isn't improving.
- **train/reward_std** (top-center): **Flat line at 0.0 for the entire run.** This is the smoking gun — zero variance within each group means zero gradient signal for GRPO.
- **train/reward** (top-right): Same oscillation pattern as reward_fn, no upward trend.
- **train/loss** (bottom-left): **Flat line at 0.0.** No loss = no learning.
- **train/learning_rate** (bottom-center): The learning rate schedule operates normally (warmup then linear decay), but it has nothing to optimize.
- **train/kl** (bottom-right): **Flat line at 0.0.** The model's distribution hasn't moved at all from its initialization — confirming zero weight updates.

### 5.2 Root Cause: Group Size = 2 on 12GB VRAM

GRPO's gradient signal depends on **reward variance within each group**:

```
advantage(completion_i) = (reward_i - mean(group_rewards)) / std(group_rewards)
```

With `group_size=2` (the maximum that fits in 12GB VRAM):
- The model generates **2 completions** per prompt
- If both completions predict the same label (both "FRAUD" or both "LEGIT"), they get the **same reward**
- `reward_std = 0` → `advantage = 0` → **zero gradient**

Since Qwen2.5-3B is already a competent instruction-following model, it produces **consistent** predictions — both completions in a group almost always agree. This means:
- For fraud resumes: both say "FRAUD" → both get +1.5 → std=0
- For legit resumes: both say "LEGIT" → both get +1.0 → std=0
- Occasionally both say "FRAUD" for legit → both get -0.5 → std=0

**The model never receives gradient signal because GRPO requires disagreement within the group to compute advantages, and the group is too small to produce meaningful disagreement.**

### 5.3 Why It Can't Be Fixed on This Hardware

| Potential Fix | Why It Doesn't Work |
|---------------|-------------------|
| Increase group_size to 8+ | OOM — 12GB VRAM can't fit 8 parallel completions |
| Use gradient checkpointing | Already enabled, still OOM at group_size > 2 |
| Reduce model size | Smaller models (1B) have even worse JSON compliance |
| Increase temperature | Model becomes incoherent, still often agrees with itself |
| Use longer completions | More VRAM usage, doesn't address the core variance issue |

### 5.4 What Would Be Needed

GRPO on this task would require:
- **24GB+ VRAM** (A10G, L4, or RTX 4090) to support group_size=8
- Or a **multi-GPU setup** to distribute the group across devices
- Or switching to **PPO with a value head** (doesn't need group variance, but requires a separate critic network)

---

## 6. Ablation Results

### 6.1 Summary Table

| System | Test Set | Accuracy | Precision | Recall | F1 | Miss Rate | FP | FN |
|--------|----------|----------|-----------|--------|-----|-----------|----|----|
| **RL Agent** | 100 | **98.0%** | **96.2%** | **100%** | **98.0%** | **0.0%** | 2 | 0 |
| Gemini Multi-Agent | 20 | 95.0% | 90.9% | 100% | 95.2% | 0.0% | 1 | 0 |
| Heuristic Baseline | 100 | 92.0% | 86.2% | 100% | 92.6% | 0.0% | 8 | 0 |
| Qwen-3B Multi-Agent | 20 | 50.0% | 50.0% | 100% | 66.7% | 0.0% | 10 | 0 |
| Qwen-3B LoRA/GRPO | — | — | — | — | — | — | — | — |


### 6.2 Confusion Matrices

**RL Agent (100 test resumes):**
```
              Predicted
              PASS    FLAG
Actual LEGIT  48(TN)  2(FP)
Actual FRAUD  0(FN)   50(TP)
```

**Heuristic (100 test resumes):**
```
              Predicted
              PASS    FLAG
Actual LEGIT  42(TN)  8(FP)
Actual FRAUD  0(FN)   50(TP)
```

**Gemini Multi-Agent (20 test resumes):**
```
              Predicted
              PASS    FLAG
Actual LEGIT  9(TN)   1(FP)
Actual FRAUD  0(FN)   10(TP)
```

**Qwen-3B Multi-Agent (20 test resumes):**
```
              Predicted
              PASS    FLAG
Actual LEGIT  0(TN)   10(FP)
Actual FRAUD  0(FN)   10(TP)
```

### 6.3 Key Observations

1. **All systems achieve 0% miss rate (100% recall).** No system lets a fraudulent resume through. This is by design — the asymmetric reward/threshold heavily penalizes missed fraud.

2. **The RL agent has the best precision (96.2%).** It learned to be more selective about flagging, reducing false positives from 8 (heuristic) to 2. This means fewer legitimate candidates are wrongly rejected.

3. **Gemini is strong but was only tested on 20 resumes** due to API rate limits. Its 95% accuracy on a small sample is consistent but not directly comparable to the RL agent's 100-resume evaluation.

4. **Qwen-3B base model is useless for this task.** It flags everyone as fraud (100% recall, 50% precision = random guessing). The 3B model cannot reliably parse the nuanced signals that distinguish fraud from legitimate resumes.

5. **GRPO produced no results** due to the group_size=2 limitation discussed in Section 5.

### 6.4 Why Does the RL Agent Beat the Heuristic?

The heuristic uses **fixed weights** (specificity=0.35, temporal=0.25, coherence=0.15, naturalness=0.15, burst=0.10) chosen by the developer. The RL agent **learned its own weights** through 500 episodes of trial-and-error:

| Feature | Heuristic Weight | RL Agent Learned (FLAG) |
|---------|-----------------|------------------------|
| fraud_score_raw | (composite) | **+1.337** (strongest) |
| skill_coherence | 0.15 | **-0.864** (2nd strongest) |
| screening_specificity | 0.35 | -0.690 |
| temporal_consistency | 0.25 | -0.605 |
| profile_naturalness | 0.15 | -0.520 |
| experience_density | (not used) | -0.138 |

The RL agent discovered that **skill_coherence is much more important than the heuristic assumed** (2nd strongest signal vs 4th in the heuristic). This makes intuitive sense: uniform endorsement counts are one of the hardest-to-fake aspects of a profile.

---

## 7. System Architecture

### 7.1 Pipeline Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                        DATA GENERATION                          │
│  opensporks/resumes → filter → parse → adversarial corruption   │
│  Output: train.jsonl (400), test.jsonl (100)                    │
└────────────────────────┬────────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────────┐
│                      HEURISTIC SCORING                          │
│  scorer.py: heuristic_score() → 5 signals per resume           │
│  Output: scored_train.jsonl, scored_test.jsonl                  │
└────────────────────────┬────────────────────────────────────────┘
                         │
          ┌──────────────┼──────────────┐
          │              │              │
┌─────────▼────┐ ┌──────▼──────┐ ┌─────▼──────────┐
│ RL TRAINING  │ │   GEMINI    │ │   LOCAL LLM    │
│ 500 episodes │ │ Multi-Agent │ │  Multi-Agent   │
│ Q-learning   │ │ 4 agents    │ │  4 agents      │
│ on scored    │ │ on raw text │ │  on raw text   │
│ train data   │ │             │ │                │
└──────┬───────┘ └──────┬──────┘ └──────┬─────────┘
       │                │               │
┌──────▼────────────────▼───────────────▼─────────────────────────┐
│                      EVALUATION                                  │
│  All systems evaluated on test.jsonl (100 resumes)               │
│  Metrics: accuracy, precision, recall, F1, miss_rate             │
│  Output: ablation_comparison.json                                │
└─────────────────────────────────────────────────────────────────┘
```

### 7.2 File Structure

```
expert_fraud_detection/
├── run_pipeline.py          # End-to-end pipeline orchestrator
├── run_ablation.py          # Ablation study runner + comparison
├── dashboard.py             # Streamlit visualization dashboard
├── api.py                   # FastAPI serving endpoint
├── rl.md                    # RL agent detailed documentation
├── projectdetails.md        # This document
│
├── kive/                    # Main package
│   ├── data/
│   │   ├── generator.py         # Synthetic data generation
│   │   ├── real_data_pipeline.py # Real resume pipeline (opensporks)
│   │   └── loader.py            # JSONL/JSON I/O utilities
│   │
│   ├── agents/
│   │   ├── scorer.py            # Heuristic scorer + LLM judge
│   │   ├── gemini_scorer.py     # Gemini multi-agent pipeline
│   │   ├── local_llm_scorer.py  # Local Qwen multi-agent pipeline
│   │   └── rl.py                # RL environment + Q-learning agent
│   │
│   ├── training/
│   │   ├── unsloth_grpo.py      # GRPO fine-tuning module
│   │   └── dpo.py               # DPO pair building
│   │
│   ├── eval/
│   │   └── pipeline.py          # Unified evaluation
│   │
│   └── tracking.py              # W&B integration
│
└── data/
    ├── train.jsonl              # 400 training resumes
    ├── test.jsonl               # 100 test resumes
    ├── scored_train.jsonl       # Heuristic-scored training data
    ├── scored_test.jsonl        # Heuristic-scored test data
    ├── rl_agent.json            # Saved RL weights (W: 3x6, b: 3)
    ├── rl_metrics.json          # RL evaluation results
    ├── rl_training_rewards.json # Per-episode rewards
    └── ablation_comparison.json # All system metrics
```

---

## 8. Running the Pipeline

### Generate data + score + train RL + evaluate:
```bash
python run_pipeline.py --all --real-data --n-legit 250 --n-fraud 250
```

### Run full ablation study:
```bash
python run_ablation.py --heuristic --rl --gemini --local-llm --compare
```

### Train GRPO (requires GPU):
```bash
python -m kive.training.unsloth_grpo --model "Qwen/Qwen2.5-3B-Instruct" --epochs 3
```

### Score a single resume:
```python
from kive.agents.rl import QAgent, extract_obs, ACTIONS

agent = QAgent()
agent.load("data/rl_agent.json")

obs = extract_obs(scored_resume)  # 6-dim vector
action = agent.act(obs, greedy=True)
print(f"Decision: {ACTIONS[action]}")  # PASS, FLAG, or PROBE
```

---

## 9. Conclusions

### 9.1 What We Showed

1. **A linear RL agent (18 parameters) outperforms all other systems** on this fraud detection task, achieving 98% F1 with zero missed frauds and only 2 false positives.

2. **Feature engineering > model size.** The heuristic scoring pipeline extracts 5 interpretable signals that capture the core fraud pattern. A simple linear model on these features beats a 3B-parameter LLM reading raw text.

3. **Asymmetric rewards change behavior.** The RL agent's superior precision (96.2% vs 86.2% heuristic) comes from learning that some feature combinations are more predictive than others — something a fixed-threshold heuristic cannot capture.

4. **Small LLMs (3B) cannot do this task in zero-shot.** Qwen2.5-3B flags everything as fraud, achieving 50% accuracy (equivalent to random guessing with 100% recall).

5. **GRPO is not viable on consumer hardware (12GB VRAM)** for this task structure, because group_size=2 produces zero reward variance and thus zero gradient signal.

### 9.2 Limitations

- **Dataset homogeneity:** All fraud cases are generated from the same adversarial template. Real-world fraud would be more diverse.
- **Gemini was only tested on 20 resumes** due to API rate limits. A full 100-resume evaluation might change its ranking.
- **The heuristic features are engineered for this specific fraud pattern.** A different fraud type (e.g., educational credential fraud) would need different features.
- **No temporal validation.** All systems are evaluated on a single test split. Cross-validation would provide more robust estimates.

### 9.3 Future Work

- **Increase GRPO group_size** on larger GPU (A10G/A100) to get actual gradient signal
- **Add more fraud patterns** beyond "ChatGPT expert" (e.g., credential fraud, employment gap inflation)
- **Deploy RL agent via API** (the FastAPI endpoint in `api.py` already supports this)
- **Human evaluation** to validate that the 2 false positives are genuinely borderline cases
- **Online learning** — update the RL agent's weights as new labeled data arrives

---

## 10. Figure Index

| Figure | Description | Location in Report |
|--------|-------------|-------------------|
| Figure 1 | RL rolling average reward (50-ep window) | Section 4.2 |
| Figure 2 | RL per-episode reward | Section 4.2 |
| Figure 3 | Epsilon decay curve | Section 4.2 |
| Figure 4 | RL learned weights — PASS action | Section 4.2 |
| Figure 5 | RL learned weights — PROBE action | Section 4.2 |
| Figure 6 | GRPO training curves (failure evidence) | Section 5.1 |

All figures sourced from W&B dashboard. Images stored in `images/` directory.
