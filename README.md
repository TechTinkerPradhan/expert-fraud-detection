# Knowledge Integrity & Expert Verification Engine
## RL + Agentic Fraud Detection PoC

---

## Architecture

```
LLM generates resumes → train/test split
        │
        ├── [TRAIN] → Agentic scorer (LLM judge) → RL agent trains on scores
        │
        └── [TEST]  → Agentic scorer → RL eval
                    → Gemini multi-agent eval
                    → Heuristic baseline eval
                              │
                    Compare all systems
```

## Setup

```bash
# 1. Create a virtual environment
python -m venv venv
source venv/bin/activate

# 2. Install dependencies and create directories
bash setup.sh

# 3. Configure environment variables
cp .env.example .env
# Required:  ANTHROPIC_API_KEY (for Claude-based scoring)
# Optional:  WANDB_API_KEY, HF_TOKEN, GOOGLE_API_KEY (for Gemini ablation)
```

Or use Docker (GPU support):
```bash
docker-compose up -d
# Streamlit: http://localhost:8000 | API: http://localhost:8001 | Jupyter: http://localhost:8888
```

## Run Order

### Full Pipeline (recommended)

```bash
python run_pipeline.py --all
```

This runs: generate → score → train RL → evaluate.

### Individual Stages

```bash
python run_pipeline.py --generate       # Generate synthetic resumes
python run_pipeline.py --score          # Score with agentic judge
python run_pipeline.py --train-rl       # Train RL agent
python run_pipeline.py --evaluate       # Unified evaluation
```

### Ablation Study (compare all systems)

```bash
python run_ablation.py --all            # Heuristic + RL + Gemini + comparison
python run_ablation.py --compare        # Compare cached results only
```

### Web UI

```bash
streamlit run dashboard.py --server.port 8000   # Dashboard
uvicorn api:app --host 0.0.0.0 --port 8001      # REST API
```

## File Structure

```
├── run_pipeline.py              # Main pipeline orchestrator
├── run_ablation.py              # Ablation study (multi-system comparison)
├── api.py                       # FastAPI backend
├── dashboard.py                 # Streamlit UI
├── setup.sh                     # Environment setup script
├── requirements.txt             # Python dependencies
├── docker-compose.yml           # GPU container orchestration
│
├── kive/                        # Core package
│   ├── tracking.py              # W&B experiment tracking
│   ├── data/
│   │   ├── loader.py            # JSONL/JSON read-write utilities
│   │   ├── generator.py         # Synthetic resume generator
│   │   └── real_data_pipeline.py  # Real resume downloader + adversarial corruption
│   ├── agents/
│   │   ├── scorer.py            # Heuristic + LLM judge (4 fraud signals)
│   │   ├── rl.py                # Q-learning agent + FraudEnv environment
│   │   ├── gemini_scorer.py     # Gemini 2.5 Flash multi-agent ablation
│   │   └── local_llm_scorer.py  # Qwen2.5-3B multi-agent ablation
│   ├── training/
│   │   ├── dpo.py               # DPO pair builder
│   │   └── unsloth_grpo.py      # GRPO fine-tuning (Qwen2.5-3B + LoRA)
│   └── eval/
│       ├── pipeline.py          # Unified evaluation (all systems on test set)
│       └── human.py             # Human labeling CLI
│
└── data/                        # Generated at runtime
    ├── train.jsonl              # Training resumes (80% split)
    ├── test.jsonl               # Test resumes (20% split)
    ├── scored_train.jsonl       # Train + agent scores
    ├── scored_test.jsonl        # Test + agent scores
    ├── rl_agent.json            # Saved RL agent weights
    ├── rl_metrics.json          # RL evaluation results
    └── ablation_comparison.json # System comparison results
```

## Key Design Choices

### Why the agentic scorer sits between LLM and RL
The RL agent doesn't read raw resumes — it reads structured scores from the LLM judge.
The LLM handles natural language understanding, the RL agent handles decision policy.
You can improve either independently.

### Why PROBE matters
The 3-action space (PASS / FLAG / PROBE) reflects real hiring:
- PASS on FRAUD: -2.0 (worst outcome, bad hire)
- FLAG on LEGIT: -0.5 (friction, but recoverable)
- PROBE: -0.05 (request follow-up screening when uncertain)

The asymmetric reward is the core business logic.
