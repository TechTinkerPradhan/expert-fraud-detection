"""
Streamlit dashboard for KIVE Fraud Detection.

Launch: streamlit run dashboard.py --server.port 8000
"""

import json
import os
import time
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def read_jsonl(path: str) -> list:
    p = Path(path)
    if not p.exists():
        return []
    with open(p) as f:
        return [json.loads(line) for line in f if line.strip()]


def read_json(path: str, default=None):
    p = Path(path)
    if not p.exists():
        return default
    with open(p) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="KIVE Fraud Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("KIVE — Expert Fraud Detection Dashboard")

# Auto-refresh
REFRESH_INTERVAL = 30
if "last_refresh" not in st.session_state:
    st.session_state.last_refresh = time.time()

if time.time() - st.session_state.last_refresh > REFRESH_INTERVAL:
    st.session_state.last_refresh = time.time()
    st.rerun()

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

all_resumes = read_jsonl("data/all.jsonl")
scored_train = read_jsonl("data/scored_train.jsonl")
scored_test = read_jsonl("data/scored_test.jsonl")
scored_all = scored_train + scored_test
eval_comparison = read_json("data/eval_comparison.json", default={})
ablation_comparison = read_json("data/ablation_comparison.json", default={})
gemini_scored = read_jsonl("data/gemini_scored_test.jsonl")
rl_rewards = read_json("data/rl_training_rewards.json", default=[])
rl_agent_data = read_json("data/rl_agent.json")
grpo_log = read_json("data/grpo_training_log.json")

# Sidebar status
with st.sidebar:
    st.header("Data Status")
    st.write(f"All resumes: {len(all_resumes)}")
    st.write(f"Scored train: {len(scored_train)}")
    st.write(f"Scored test: {len(scored_test)}")
    st.write(f"RL rewards: {len(rl_rewards)} episodes")
    st.write(f"GRPO log: {'available' if grpo_log else 'not yet'}")
    st.write(f"Eval comparison: {'available' if eval_comparison else 'not yet'}")

    st.divider()
    st.header("Environment")
    st.write(f"ANTHROPIC_API_KEY: {'set' if os.environ.get('ANTHROPIC_API_KEY') else 'missing'}")
    st.write(f"WANDB_API_KEY: {'set' if os.environ.get('WANDB_API_KEY') else 'missing'}")

    wandb_url = os.environ.get("WANDB_PROJECT", "kive-fraud-detection")
    st.write(f"W&B project: {wandb_url}")


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Data Overview", "Agent Scores", "Ablation Study", "Model Comparison", "Training Curves"
])


# ===== TAB 1: Data Overview =====
with tab1:
    if not all_resumes:
        st.warning("No data yet. Run: `python run_pipeline.py --generate`")
    else:
        col1, col2, col3 = st.columns(3)
        n_fraud = sum(1 for r in all_resumes if r.get("is_fraud"))
        n_legit = len(all_resumes) - n_fraud
        col1.metric("Total Candidates", len(all_resumes))
        col2.metric("Fraud", n_fraud)
        col3.metric("Legit", n_legit)

        # Donut chart
        col_chart, col_info = st.columns([1, 1])
        with col_chart:
            fig = go.Figure(data=[go.Pie(
                labels=["Fraud", "Legit"],
                values=[n_fraud, n_legit],
                hole=0.5,
                marker_colors=["#EF553B", "#00CC96"],
            )])
            fig.update_layout(title="Fraud/Legit Split", height=350)
            st.plotly_chart(fig, use_container_width=True, key="donut_split")

        # Fraud score distribution (if scored)
        with col_info:
            if scored_all:
                scores = [r["agent_scores"]["fraud_score"] for r in scored_all]
                labels = ["Fraud" if r["is_fraud"] else "Legit" for r in scored_all]
                df_hist = pd.DataFrame({"fraud_score": scores, "label": labels})
                fig2 = px.histogram(df_hist, x="fraud_score", color="label",
                                    nbins=20, barmode="overlay",
                                    color_discrete_map={"Fraud": "#EF553B", "Legit": "#00CC96"},
                                    title="Fraud Score Distribution")
                st.plotly_chart(fig2, use_container_width=True, key="score_dist")
            else:
                st.info("Score resumes to see distribution: `python run_pipeline.py --score`")

        # Sample resumes
        st.subheader("Sample Resumes")
        display_data = scored_all if scored_all else all_resumes
        for resume in display_data[:10]:
            is_fraud = resume.get("is_fraud", False)
            border_color = "#EF553B" if is_fraud else "#00CC96"
            label = "FRAUD" if is_fraud else "LEGIT"
            name = resume.get("name", "Unknown")
            headline = resume.get("headline", "")
            agent_scores = resume.get("agent_scores", {})
            fraud_score = agent_scores.get("fraud_score", "N/A")

            with st.expander(f"{'🔴' if is_fraud else '🟢'} [{label}] {name} — {headline} (score: {fraud_score})"):
                col_a, col_b = st.columns(2)
                with col_a:
                    st.write("**Skills:**", ", ".join(s["name"] for s in resume.get("skills", [])[:8]))
                    st.write("**Screening Answer:**")
                    st.write(resume.get("screening_qa", {}).get("answer", "N/A"))
                with col_b:
                    if agent_scores:
                        st.write(f"**Fraud Score:** {fraud_score}")
                        st.write(f"**Screening Specificity:** {agent_scores.get('screening_specificity', 'N/A')}")
                        st.write(f"**Temporal Consistency:** {agent_scores.get('temporal_consistency', 'N/A')}")
                        st.write(f"**Skill Coherence:** {agent_scores.get('skill_coherence', 'N/A')}")
                        st.write(f"**Profile Naturalness:** {agent_scores.get('profile_naturalness', 'N/A')}")
                        st.write(f"**Top Red Flag:** {agent_scores.get('top_red_flag', 'N/A')}")
                    meta = resume.get("profile_metadata", {})
                    st.write(f"**Skills added over:** {meta.get('skills_added_over_months', '?')} months")
                    st.write(f"**Edit burst:** {meta.get('edit_burst_days', '?')} days")


# ===== TAB 2: Agent Scores =====
with tab2:
    if not scored_all:
        st.warning("No scored data. Run: `python run_pipeline.py --score`")
    else:
        # Scores table
        rows = []
        for r in scored_all:
            s = r.get("agent_scores", {})
            rows.append({
                "ID": r.get("candidate_id"),
                "True Label": "FRAUD" if r["is_fraud"] else "LEGIT",
                "fraud_score": round(s.get("fraud_score", 0), 3),
                "screening_specificity": round(s.get("screening_specificity", 0), 3),
                "temporal_consistency": round(s.get("temporal_consistency", 0), 3),
                "skill_coherence": round(s.get("skill_coherence", 0), 3),
                "profile_naturalness": round(s.get("profile_naturalness", 0), 3),
                "top_red_flag": s.get("top_red_flag", ""),
            })
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, height=400)

        # Scatter plots
        col1, col2 = st.columns(2)
        with col1:
            fig = px.scatter(df, x="fraud_score", y="temporal_consistency",
                           color="True Label",
                           color_discrete_map={"FRAUD": "#EF553B", "LEGIT": "#00CC96"},
                           title="Fraud Score vs Temporal Consistency")
            st.plotly_chart(fig, use_container_width=True, key="scatter_fraud_temporal")
        with col2:
            fig = px.scatter(df, x="screening_specificity", y="profile_naturalness",
                           color="True Label",
                           color_discrete_map={"FRAUD": "#EF553B", "LEGIT": "#00CC96"},
                           title="Screening Specificity vs Profile Naturalness")
            st.plotly_chart(fig, use_container_width=True, key="scatter_screen_natural")

        # Confusion matrix at adjustable threshold
        st.subheader("Confusion Matrix (Agent Scores)")
        threshold = st.slider("Classification Threshold", 0.0, 1.0, 0.5, 0.05)

        tp = sum(1 for r in scored_all if r["agent_scores"]["fraud_score"] > threshold and r["is_fraud"])
        fp = sum(1 for r in scored_all if r["agent_scores"]["fraud_score"] > threshold and not r["is_fraud"])
        fn = sum(1 for r in scored_all if r["agent_scores"]["fraud_score"] <= threshold and r["is_fraud"])
        tn = sum(1 for r in scored_all if r["agent_scores"]["fraud_score"] <= threshold and not r["is_fraud"])

        cm = np.array([[tp, fn], [fp, tn]])
        fig = go.Figure(data=go.Heatmap(
            z=cm, x=["Predicted Fraud", "Predicted Legit"],
            y=["Actual Fraud", "Actual Legit"],
            text=cm, texttemplate="%{text}",
            colorscale="RdYlGn_r", showscale=False,
        ))
        fig.update_layout(title=f"Confusion Matrix (threshold={threshold})", height=350)
        st.plotly_chart(fig, use_container_width=True, key="cm_threshold")

        accuracy = (tp + tn) / max(tp + fp + tn + fn, 1)
        miss_rate = fn / max(tp + fn, 1)
        col_m1, col_m2, col_m3 = st.columns(3)
        col_m1.metric("Accuracy", f"{accuracy:.1%}")
        col_m2.metric("Miss Rate", f"{miss_rate:.1%}")
        col_m3.metric("False Flags", fp)


# ===== TAB 3: Ablation Study =====
with tab3:
    if not ablation_comparison:
        st.warning("No ablation data. Run: `python run_ablation.py --gemini --rl --heuristic --compare`")
    else:
        st.subheader("Ablation Study: Big LLM vs Small LLM vs Fine-tuned vs RL")

        system_display = {
            "Gemini Multi-Agent": {"color": "#636EFA", "desc": "Gemini 2.5 Flash, 4-agent pipeline via API"},
            "Qwen-3B Multi-Agent": {"color": "#EF553B", "desc": "Qwen2.5-3B-Instruct, same 4-agent pipeline, local GPU"},
            "Qwen-3B LoRA/GRPO": {"color": "#00CC96", "desc": "Qwen2.5-3B + LoRA fine-tuned with GRPO reward"},
            "RL Agent": {"color": "#AB63FA", "desc": "Q-learning on heuristic feature scores"},
            "Heuristic": {"color": "#FFA15A", "desc": "Rule-based scoring (no LLM)"},
        }

        metrics_list = ["accuracy", "precision", "recall", "f1", "miss_rate"]

        # Bar chart
        ab_rows = []
        for sys_name, m in ablation_comparison.items():
            if m:
                for metric in metrics_list:
                    ab_rows.append({
                        "System": sys_name,
                        "Metric": metric,
                        "Value": m.get(metric, 0),
                    })

        if ab_rows:
            df_ab = pd.DataFrame(ab_rows)
            fig = px.bar(df_ab, x="Metric", y="Value", color="System",
                        barmode="group", title="Ablation: All Systems Compared",
                        color_discrete_sequence=px.colors.qualitative.Set2)
            fig.update_layout(yaxis_tickformat=".0%", height=450)
            st.plotly_chart(fig, use_container_width=True, key="ablation_bar")

        # Detailed metrics table
        st.subheader("Metrics Table")
        table_rows = []
        for sys_name, m in ablation_comparison.items():
            if m:
                table_rows.append({
                    "System": sys_name,
                    "Accuracy": f"{m['accuracy']:.1%}",
                    "Precision": f"{m['precision']:.1%}",
                    "Recall": f"{m['recall']:.1%}",
                    "F1": f"{m['f1']:.1%}",
                    "Miss Rate": f"{m['miss_rate']:.1%}",
                    "TP": m.get("tp", "—"),
                    "FP": m.get("fp", "—"),
                    "FN": m.get("fn", "—"),
                    "TN": m.get("tn", "—"),
                })
            else:
                table_rows.append({"System": sys_name, "Accuracy": "N/A", "Precision": "N/A",
                                   "Recall": "N/A", "F1": "N/A", "Miss Rate": "N/A",
                                   "TP": "", "FP": "", "FN": "", "TN": ""})
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True)

        # System descriptions
        for sys_name, info in system_display.items():
            m = ablation_comparison.get(sys_name)
            if m:
                st.write(f"**{sys_name}**: {info['desc']} — F1: {m['f1']:.1%}, Miss rate: {m['miss_rate']:.1%}")
            else:
                st.write(f"**{sys_name}**: {info['desc']} — *not yet run*")

        # Confusion matrices
        st.subheader("Confusion Matrices")
        active_systems = {k: v for k, v in ablation_comparison.items() if v}
        ab_cols = st.columns(min(len(active_systems), 5))
        for i, (sys_name, m) in enumerate(active_systems.items()):
            with ab_cols[i % len(ab_cols)]:
                st.write(f"**{sys_name}**")
                if all(k in m for k in ["tp", "fp", "tn", "fn"]):
                    cm = np.array([[m["tp"], m["fn"]], [m["fp"], m["tn"]]])
                    fig = go.Figure(data=go.Heatmap(
                        z=cm, x=["Pred F", "Pred L"], y=["Act F", "Act L"],
                        text=cm, texttemplate="%{text}",
                        colorscale="RdYlGn_r", showscale=False,
                    ))
                    fig.update_layout(height=220, margin=dict(l=20, r=20, t=30, b=20))
                    st.plotly_chart(fig, use_container_width=True, key=f"ab_cm_{sys_name}")

        # Key insights
        if active_systems:
            best_miss = min(active_systems.items(), key=lambda x: x[1].get("miss_rate", 1))
            best_f1 = max(active_systems.items(), key=lambda x: x[1].get("f1", 0))
            st.success(f"Best miss rate: **{best_miss[0]}** ({best_miss[1]['miss_rate']:.1%})")
            st.success(f"Best F1: **{best_f1[0]}** ({best_f1[1]['f1']:.1%})")

        # Gemini per-resume details
        if gemini_scored:
            st.subheader("Gemini Scoring Details")
            gem_rows = []
            for r in gemini_scored:
                s = r.get("agent_scores", {})
                gem_rows.append({
                    "ID": r.get("candidate_id"),
                    "True": "FRAUD" if r["is_fraud"] else "LEGIT",
                    "fraud_score": round(float(s.get("fraud_score", 0)), 3),
                    "Correct": (float(s.get("fraud_score", 0)) > 0.5) == r["is_fraud"],
                    "top_red_flag": str(s.get("top_red_flag", "")),
                    "reasoning": str(s.get("reasoning", ""))[:80],
                })
            st.dataframe(pd.DataFrame(gem_rows), use_container_width=True)


# ===== TAB 4: Model Comparison =====
with tab4:
    if not eval_comparison:
        st.warning("No evaluation data. Run: `python run_pipeline.py --evaluate`")
    else:
        systems = ["rl_agent", "llm_base", "llm_grpo", "human"]
        system_names = {"rl_agent": "RL Agent", "llm_base": "LLM Base",
                       "llm_grpo": "LLM GRPO", "human": "Human"}
        metrics_to_show = ["accuracy", "precision", "recall", "f1", "miss_rate"]

        # Bar chart comparison
        chart_rows = []
        for sys_key in systems:
            m = eval_comparison.get(sys_key)
            if m:
                for metric in metrics_to_show:
                    chart_rows.append({
                        "System": system_names[sys_key],
                        "Metric": metric,
                        "Value": m.get(metric, 0),
                    })
            else:
                for metric in metrics_to_show:
                    chart_rows.append({
                        "System": system_names[sys_key],
                        "Metric": metric,
                        "Value": None,
                    })

        df_chart = pd.DataFrame(chart_rows)
        df_valid = df_chart.dropna(subset=["Value"])

        if not df_valid.empty:
            fig = px.bar(df_valid, x="Metric", y="Value", color="System",
                        barmode="group", title="Model Comparison",
                        color_discrete_sequence=px.colors.qualitative.Set2)
            fig.update_layout(yaxis_tickformat=".0%")
            st.plotly_chart(fig, use_container_width=True, key="comparison_bar")

        # Show which systems are not available
        for sys_key in systems:
            if not eval_comparison.get(sys_key):
                st.info(f"{system_names[sys_key]}: not yet available")

        # Confusion matrices side by side
        st.subheader("Confusion Matrices")
        cols = st.columns(len(systems))
        for i, sys_key in enumerate(systems):
            m = eval_comparison.get(sys_key)
            with cols[i]:
                st.write(f"**{system_names[sys_key]}**")
                if m and all(k in m for k in ["tp", "fp", "tn", "fn"]):
                    cm = np.array([[m["tp"], m["fn"]], [m["fp"], m["tn"]]])
                    fig = go.Figure(data=go.Heatmap(
                        z=cm, x=["Pred F", "Pred L"], y=["Act F", "Act L"],
                        text=cm, texttemplate="%{text}",
                        colorscale="RdYlGn_r", showscale=False,
                    ))
                    fig.update_layout(height=250, margin=dict(l=20, r=20, t=30, b=20))
                    st.plotly_chart(fig, use_container_width=True, key=f"cm_{sys_key}")
                else:
                    st.write("N/A")

        # Key insight
        active = {k: v for k, v in eval_comparison.items() if v}
        if active:
            best = min(active.items(), key=lambda x: x[1].get("miss_rate", 1.0))
            st.success(f"Lowest miss rate: **{system_names[best[0]]}** ({best[1]['miss_rate']:.1%})")


# ===== TAB 5: Training Curves =====
with tab5:
    if not rl_rewards:
        st.warning("No RL training data. Run: `python run_pipeline.py --train-rl`")
    else:
        st.subheader("RL Training Reward Curve")

        # Rolling average
        window = 50
        rolling = []
        for i in range(len(rl_rewards)):
            start = max(0, i - window + 1)
            rolling.append(sum(rl_rewards[start:i+1]) / (i - start + 1))

        df_rl = pd.DataFrame({
            "Episode": range(len(rl_rewards)),
            "Reward": rl_rewards,
            "Rolling Avg (50)": rolling,
        })

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_rl["Episode"], y=df_rl["Reward"],
                                mode="markers", name="Episode Reward",
                                marker=dict(size=3, opacity=0.3)))
        fig.add_trace(go.Scatter(x=df_rl["Episode"], y=df_rl["Rolling Avg (50)"],
                                mode="lines", name="Rolling Avg (50)",
                                line=dict(width=2, color="#636EFA")))
        fig.update_layout(title="RL Training Rewards", xaxis_title="Episode",
                         yaxis_title="Reward", height=400)
        st.plotly_chart(fig, use_container_width=True, key="rl_reward_curve")

    # RL learned weights
    if rl_agent_data:
        st.subheader("RL Learned Weights")
        obs_labels = [
            "screening_specificity", "temporal_consistency", "skill_coherence",
            "profile_naturalness", "fraud_score_raw", "experience_density",
        ]
        action_names = {0: "PASS", 1: "FLAG", 2: "PROBE"}

        cols = st.columns(3)
        for a_idx, a_name in action_names.items():
            with cols[a_idx]:
                weights = rl_agent_data["W"][a_idx]
                df_w = pd.DataFrame({
                    "Feature": obs_labels,
                    "Weight": weights,
                })
                fig = go.Figure(go.Bar(
                    x=df_w["Weight"], y=df_w["Feature"],
                    orientation="h",
                    marker_color=["#EF553B" if w < 0 else "#00CC96" for w in weights],
                ))
                fig.update_layout(title=a_name, height=300,
                                 margin=dict(l=20, r=20, t=40, b=20))
                st.plotly_chart(fig, use_container_width=True, key=f"weights_{a_name}")

    # W&B link
    if os.environ.get("WANDB_API_KEY"):
        project = os.environ.get("WANDB_PROJECT", "kive-fraud-detection")
        st.info(f"W&B project: {project}")

    # GRPO training curves
    if grpo_log:
        st.subheader("GRPO Training Curves")
        log_history = grpo_log.get("log_history", [])
        if log_history:
            losses = [(e.get("step", i), e.get("loss")) for i, e in enumerate(log_history) if "loss" in e]
            if losses:
                steps, loss_vals = zip(*losses)
                fig = go.Figure(go.Scatter(x=list(steps), y=list(loss_vals), mode="lines"))
                fig.update_layout(title="GRPO Training Loss", xaxis_title="Step",
                                 yaxis_title="Loss", height=350)
                st.plotly_chart(fig, use_container_width=True, key="grpo_loss")

        st.write(f"**Model:** {grpo_log.get('model_name', 'N/A')}")
        st.write(f"**Epochs:** {grpo_log.get('n_epochs', 'N/A')}")
        st.write(f"**Final Loss:** {grpo_log.get('train_loss', 'N/A')}")
    else:
        st.info("GRPO training log not available. Run: `python run_pipeline.py --train-grpo`")
