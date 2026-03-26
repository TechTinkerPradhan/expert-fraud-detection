"""
Human evaluation CLI.

Refactored from human_eval.py. All original logic preserved.
"""

import json
import os
import sys
from pathlib import Path

from kive.data.loader import read_jsonl, read_json, write_json


def clear():
    os.system("cls" if os.name == "nt" else "clear")


def format_resume(resume: dict) -> str:
    """Format a resume for terminal display."""
    lines = []
    lines.append("=" * 65)
    lines.append(f"  {resume.get('name', 'Candidate')}  |  {resume.get('headline', '')}")
    lines.append(f"  {resume.get('location', '')}")
    lines.append("=" * 65)

    lines.append("\nSUMMARY:")
    lines.append(f"  {resume.get('summary', '')}")

    lines.append("\nEXPERIENCE:")
    for job in resume.get("experience", []):
        dur = job.get("duration_months", "?")
        lines.append(f"  [{dur}mo] {job.get('title', '')} @ {job.get('company', '')}")
        desc = job.get("description", "")
        if desc:
            words = desc.split()
            line, wrapped = "         ", []
            for w in words:
                if len(line) + len(w) > 63:
                    wrapped.append(line)
                    line = "         " + w + " "
                else:
                    line += w + " "
            wrapped.append(line)
            lines.extend(wrapped)

    lines.append("\nSKILLS:")
    skills = resume.get("skills", [])
    skill_strs = [f"{s['name']} ({s.get('endorsements', 0)} endorsements)" for s in skills[:10]]
    lines.append("  " + " | ".join(skill_strs))

    meta = resume.get("profile_metadata", {})
    lines.append("\nPROFILE METADATA:")
    lines.append(f"  Skills added over: {meta.get('skills_added_over_months', '?')} months")
    lines.append(f"  Edit burst window: {meta.get('edit_burst_days', '?')} days")
    lines.append(f"  Profile completeness: {meta.get('profile_completeness_score', '?')}")

    qa = resume.get("screening_qa", {})
    lines.append("\nSCREENING Q&A:")
    lines.append(f"  Q: {qa.get('question', '')}")
    lines.append(f"\n  A: {qa.get('answer', '')}")

    lines.append("\n" + "-" * 65)
    return "\n".join(lines)


def compute_human_metrics(test_data: list, human_labels: dict) -> dict:
    """Compute metrics from human labels."""
    labeled = [(r, human_labels[str(r["candidate_id"])])
               for r in test_data if str(r["candidate_id"]) in human_labels]

    if not labeled:
        return {}

    tp = sum(1 for r, pred in labeled if pred and r["is_fraud"])
    fp = sum(1 for r, pred in labeled if pred and not r["is_fraud"])
    tn = sum(1 for r, pred in labeled if not pred and not r["is_fraud"])
    fn = sum(1 for r, pred in labeled if not pred and r["is_fraud"])
    n = len(labeled)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        "accuracy": (tp + tn) / n,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "miss_rate": fn / max(tp + fn, 1),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def run_human_eval():
    """Interactive CLI for human labeling."""
    test_path = "data/test.jsonl"
    labels_path = "data/human_labels.json"

    test_data = read_jsonl(test_path)
    if not test_data:
        print(f"ERROR: {test_path} not found. Run generate first.")
        sys.exit(1)

    labels = read_json(labels_path, default={})

    already_done = len(labels)
    total = len(test_data)
    remaining = [r for r in test_data if str(r["candidate_id"]) not in labels]

    if already_done > 0:
        print(f"\n  Resuming: {already_done}/{total} already labeled. {len(remaining)} remaining.")
        input("  Press Enter to continue...")

    for i, resume in enumerate(remaining):
        clear()
        cid = str(resume["candidate_id"])
        current_num = already_done + i + 1

        print(f"\n  CANDIDATE {current_num}/{total}  |  ID: {cid}")
        print(format_resume(resume))

        while True:
            choice = input("\n  Your verdict -> [f]raud / [l]egit / [s]kip / [q]uit: ").strip().lower()
            if choice in ("f", "fraud"):
                labels[cid] = True
                break
            elif choice in ("l", "legit"):
                labels[cid] = False
                break
            elif choice in ("s", "skip"):
                break
            elif choice in ("q", "quit"):
                write_json(labels, labels_path)
                print(f"\n  Saved {len(labels)} labels. Run again to continue.")
                return
            else:
                print("  Please type f, l, s, or q")

        write_json(labels, labels_path)
        print(f"  Saved ({len(labels)}/{total})")

    clear()
    metrics = compute_human_metrics(test_data, labels)
    if metrics:
        write_json(metrics, "data/human_metrics.json")
        print("\n  Human evaluation complete!")
        print(f"  Accuracy: {metrics['accuracy']:.1%}")
        print(f"  F1:       {metrics['f1']:.1%}")


if __name__ == "__main__":
    run_human_eval()
