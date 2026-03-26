"""
RL environment and Q-learning agent.

Refactored from rl_agent.py. All original logic preserved.
"""

import json
import random
from pathlib import Path

from kive.data.loader import read_jsonl, write_json, read_json
from kive.tracking import WandbTracker

ACTIONS = {0: "PASS", 1: "FLAG", 2: "PROBE"}
OBS_LABELS = [
    "screening_specificity",
    "temporal_consistency",
    "skill_coherence",
    "profile_naturalness",
    "fraud_score_raw",
    "experience_density",
]


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def extract_obs(scored_resume: dict) -> list:
    """Convert a scored resume into the 6-dim observation vector."""
    scores = scored_resume.get("agent_scores", {})
    experience = scored_resume.get("experience", [])

    n_jobs = len(experience)
    avg_duration = (
        sum(j.get("duration_months", 12) for j in experience) / n_jobs
        if n_jobs > 0 else 12
    )
    exp_density = min(1.0, (n_jobs * avg_duration) / 120)

    return [
        float(scores.get("screening_specificity", 0.5)),
        float(scores.get("temporal_consistency", 0.5)),
        float(scores.get("skill_coherence", 0.5)),
        float(scores.get("profile_naturalness", 0.5)),
        float(scores.get("fraud_score", 0.5)),
        exp_density,
    ]


# ---------------------------------------------------------------------------
# RL Environment
# ---------------------------------------------------------------------------

class FraudEnv:
    def __init__(self, scored_resumes: list):
        self.data = scored_resumes
        self._idx = 0
        self._current = None
        self._probed = False

    def reset(self) -> list:
        if self._idx >= len(self.data):
            self._idx = 0
            random.shuffle(self.data)
        self._current = self.data[self._idx]
        self._idx += 1
        self._probed = False
        return extract_obs(self._current)

    def step(self, action: int):
        is_fraud = self._current["is_fraud"]

        if action == 2 and not self._probed:
            self._probed = True
            obs = extract_obs(self._current)
            obs = [max(0, min(1, v + random.gauss(0, 0.04))) for v in obs]
            return obs, -0.05, False, {"action": "PROBE", "is_fraud": is_fraud}

        rewards = {
            0: {False: +1.0, True: -2.0},   # PASS
            1: {False: -0.5, True: +1.5},   # FLAG
            2: {False: -0.1, True: +0.3},   # second PROBE
        }
        reward = rewards[action][is_fraud]
        done = True
        correct = (action == 1 and is_fraud) or (action == 0 and not is_fraud)
        return extract_obs(self._current), reward, done, {
            "action": ACTIONS[action],
            "is_fraud": is_fraud,
            "correct": correct,
            "candidate_id": self._current.get("candidate_id"),
        }


# ---------------------------------------------------------------------------
# Q-Learning Agent
# ---------------------------------------------------------------------------

class QAgent:
    """Linear Q-agent: Q(s, a) = W[a] . s + b[a]"""

    def __init__(self, obs_dim=6, n_actions=3, lr=0.05, gamma=0.95,
                 eps_start=1.0, eps_end=0.05, eps_decay=0.97):
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.lr = lr
        self.gamma = gamma
        self.epsilon = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay

        random.seed(42)
        self.W = [[random.gauss(0, 0.01) for _ in range(obs_dim)] for _ in range(n_actions)]
        self.b = [0.0] * n_actions

    def q_values(self, obs: list) -> list:
        return [
            sum(self.W[a][i] * obs[i] for i in range(self.obs_dim)) + self.b[a]
            for a in range(self.n_actions)
        ]

    def act(self, obs: list, greedy=False) -> int:
        if not greedy and random.random() < self.epsilon:
            return random.randint(0, self.n_actions - 1)
        qs = self.q_values(obs)
        return qs.index(max(qs))

    def update(self, obs, action, reward, next_obs, done):
        current_q = self.q_values(obs)[action]
        target = reward if done else reward + self.gamma * max(self.q_values(next_obs))
        td_error = target - current_q
        for i in range(self.obs_dim):
            self.W[action][i] += self.lr * td_error * obs[i]
        self.b[action] += self.lr * td_error

    def decay_epsilon(self):
        self.epsilon = max(self.eps_end, self.epsilon * self.eps_decay)

    def save(self, path: str):
        write_json({"W": self.W, "b": self.b}, path)

    def load(self, path: str):
        d = read_json(path)
        if d:
            self.W, self.b = d["W"], d["b"]

    def weight_report(self):
        """Print which features drive each action."""
        print("\n  Learned weights (what drives each action):")
        for a, name in ACTIONS.items():
            weights = sorted(zip(OBS_LABELS, self.W[a]), key=lambda x: abs(x[1]), reverse=True)
            print(f"\n  {name}:")
            for feat, w in weights:
                bar = ("+" if w >= 0 else "-") * min(20, int(abs(w) * 15))
                print(f"    {feat:<26} {w:+.4f}  {bar}")

    def get_weight_dict(self) -> dict:
        """Return weights as a dict for logging/visualization."""
        result = {}
        for a, name in ACTIONS.items():
            result[name] = {OBS_LABELS[i]: self.W[a][i] for i in range(self.obs_dim)}
            result[name]["bias"] = self.b[a]
        return result


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(env: FraudEnv, agent: QAgent, n_episodes: int = 400,
          tracker: WandbTracker = None) -> list:
    """Train the RL agent, saving rewards episode-by-episode."""
    print(f"\n  Training for {n_episodes} episodes...")
    rewards_window = []
    all_rewards = []

    for ep in range(n_episodes):
        obs = env.reset()
        ep_reward = 0

        for _ in range(2):
            action = agent.act(obs)
            next_obs, reward, done, _ = env.step(action)
            agent.update(obs, action, reward, next_obs, done)
            ep_reward += reward
            obs = next_obs
            if done:
                break

        agent.decay_epsilon()
        all_rewards.append(ep_reward)
        rewards_window.append(ep_reward)
        if len(rewards_window) > 50:
            rewards_window.pop(0)

        avg_reward = sum(rewards_window) / len(rewards_window)

        # W&B per-episode logging
        if tracker:
            try:
                tracker.log_metrics(ep, {
                    "episode_reward": ep_reward,
                    "epsilon": agent.epsilon,
                    "rolling_avg_reward_50": avg_reward,
                })
            except Exception:
                pass

        if (ep + 1) % 100 == 0:
            print(f"    Episode {ep+1:>4}/{n_episodes} | "
                  f"Avg reward (last 50): {avg_reward:+.3f} | "
                  f"eps={agent.epsilon:.3f}")

    # Save training rewards for dashboard
    write_json(all_rewards, "data/rl_training_rewards.json")

    return all_rewards


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(env: FraudEnv, agent: QAgent, n_episodes: int) -> dict:
    tp = fp = tn = fn = probe_count = 0

    for _ in range(n_episodes):
        obs = env.reset()
        done = False
        probed = False

        for _ in range(2):
            action = agent.act(obs, greedy=True)
            obs, reward, done, info = env.step(action)
            if info["action"] == "PROBE":
                probed = True
            if done:
                break

        if probed:
            probe_count += 1

        is_fraud = info["is_fraud"]
        final_action = action
        if final_action == 1:
            if is_fraud: tp += 1
            else:        fp += 1
        elif final_action == 0:
            if is_fraud: fn += 1
            else:        tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy  = (tp + tn) / n_episodes

    return {
        "accuracy": accuracy, "precision": precision,
        "recall": recall, "f1": f1,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "probe_rate": probe_count / n_episodes,
        "miss_rate": fn / max(tp + fn, 1),
    }


# ---------------------------------------------------------------------------
# Full train + eval flow
# ---------------------------------------------------------------------------

def train_and_evaluate(n_episodes: int = 500, tracker: WandbTracker = None) -> dict:
    """Complete RL training and evaluation pipeline."""
    Path("data").mkdir(exist_ok=True)

    train_data = read_jsonl("data/scored_train.jsonl")
    test_data = read_jsonl("data/scored_test.jsonl") or train_data

    if not train_data:
        print("ERROR: data/scored_train.jsonl not found. Run scoring first.")
        return {}

    print(f"Loaded {len(train_data)} train, {len(test_data)} test resumes")

    train_env = FraudEnv(train_data)
    test_env = FraudEnv(test_data)
    agent = QAgent(obs_dim=6, n_actions=3, lr=0.05, gamma=0.95)

    print("\n" + "=" * 55)
    print("  RL TRAINING PHASE")
    print("=" * 55)
    train(train_env, agent, n_episodes=n_episodes, tracker=tracker)

    agent.weight_report()

    # Log learned weights
    if tracker:
        try:
            import plotly.graph_objects as go
            weight_dict = agent.get_weight_dict()
            for action_name, weights in weight_dict.items():
                features = [k for k in weights if k != "bias"]
                values = [weights[k] for k in features]
                fig = go.Figure(go.Bar(x=values, y=features, orientation="h"))
                fig.update_layout(title=f"RL Learned Weights — {action_name}")
                tracker.log_figure(f"rl_weights_{action_name}", fig)
        except Exception:
            pass

    print("\n" + "=" * 55)
    print("  RL EVALUATION PHASE")
    print("=" * 55)
    n_eval = len(test_data)
    metrics = evaluate(test_env, agent, n_eval)

    print(f"\n  Accuracy:   {metrics['accuracy']:.1%}")
    print(f"  Precision:  {metrics['precision']:.1%}")
    print(f"  Recall:     {metrics['recall']:.1%}")
    print(f"  F1:         {metrics['f1']:.1%}")
    print(f"  Miss rate:  {metrics['miss_rate']:.1%}  (fraud that slipped through)")
    print(f"  PROBE rate: {metrics['probe_rate']:.1%}  (uncertain cases escalated)")

    agent.save("data/rl_agent.json")
    write_json(metrics, "data/rl_metrics.json")
    print(f"\n  Agent saved to data/rl_agent.json")

    # W&B eval metrics
    if tracker:
        try:
            tracker.log_metrics(n_episodes, {
                "rl_accuracy": metrics["accuracy"],
                "rl_precision": metrics["precision"],
                "rl_recall": metrics["recall"],
                "rl_f1": metrics["f1"],
                "rl_miss_rate": metrics["miss_rate"],
            })
        except Exception:
            pass

    return metrics


if __name__ == "__main__":
    train_and_evaluate()
