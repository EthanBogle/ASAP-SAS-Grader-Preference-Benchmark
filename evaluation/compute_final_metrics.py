"""
compute_asap_scores.py

For a given results directory, scans all immediate subdirectories (agents) for:
  - human_persona_metrics.csv  (one row per task, persona_id == 0)
  - persona_metrics.csv        (multiple rows per task, one per persona)

Outputs four numbers per agent:
  human_qwk   : Fisher-mean QWK across 10 tasks (vs human scores)
  human_acc   : Arithmetic mean exact-agreement across 10 tasks (vs human scores)
  persona_qwk : Arithmetic mean QWK across personas per task, then Fisher-mean across tasks
  persona_acc : Arithmetic mean acc across personas per task, then arithmetic mean across tasks

Writes a CSV to OUTPUT_PATH and echoes it to stdout.
"""

import csv
import math
import os
import sys

# ---------------------------------------------------------------------------
# Configuration — paths are relative to the project root.
# This script lives one directory below the project root.
# ---------------------------------------------------------------------------

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RESULTS_DIR = os.path.join(_PROJECT_ROOT, "evaluation", "eval_outputs", "20260311_213420", "budget100_noexpl")
OUTPUT_PATH = os.path.join(_PROJECT_ROOT, "evaluation", "final_metrics", "final_scores_asap_compatible.csv")


# ---------------------------------------------------------------------------
# Fisher helpers
# ---------------------------------------------------------------------------

def fisher(k: float) -> float:
    """arctanh transform; clamp to avoid ±inf at the boundary."""
    k = max(-0.9999, min(0.9999, k))
    return math.atanh(k)


def fisher_mean(values: list) -> float:
    """Fisher-transformed mean of a list of kappa values."""
    if not values:
        return float("nan")
    return math.tanh(sum(fisher(v) for v in values) / len(values))


# ---------------------------------------------------------------------------
# Per-file aggregation
# ---------------------------------------------------------------------------

def aggregate_human_persona(path: str) -> dict:
    """
    human_persona_metrics.csv: one row per task (persona_id == 0).
    Returns Fisher-mean QWK and arithmetic-mean acc across all tasks.
    """
    rows = _read_csv(path)
    task_qwks = {}
    task_accs = {}
    for r in rows:
        tid = int(r["task_id"])
        task_qwks[tid] = float(r["qwk_mean"])
        task_accs[tid] = float(r["acc_mean"])

    return {
        "qwk": fisher_mean(list(task_qwks.values())),
        "acc": sum(task_accs.values()) / len(task_accs),
        "n_tasks": len(task_qwks),
    }


def aggregate_persona(path: str) -> dict:
    """
    persona_metrics.csv: one row per (task_id, persona_id).

    Stage 1 — within each task, arithmetic mean across personas.
      Score scale and population are identical within a task, so no Fisher
      transform is warranted; it would over-correct for a non-problem.

    Stage 2 — across tasks, Fisher-mean QWK (different score scales across
      tasks make the Fisher transform appropriate here).
    """
    rows = _read_csv(path)

    task_qwks: dict = {}
    task_accs: dict = {}
    for r in rows:
        tid = int(r["task_id"])
        task_qwks.setdefault(tid, []).append(float(r["qwk_mean"]))
        task_accs.setdefault(tid, []).append(float(r["acc_mean"]))

    # Stage 1: arithmetic mean within each task
    per_task_qwk = {tid: sum(qs) / len(qs) for tid, qs in task_qwks.items()}
    per_task_acc = {tid: sum(accs) / len(accs) for tid, accs in task_accs.items()}

    # Stage 2: Fisher-mean across tasks
    return {
        "qwk": fisher_mean(list(per_task_qwk.values())),
        "acc": sum(per_task_acc.values()) / len(per_task_acc),
        "n_tasks": len(per_task_qwk),
    }


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _read_csv(path: str) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

HUMAN_FILE = "human_persona_metrics.csv"
PERSONA_FILE = "persona_metrics.csv"


def process_root(root: str, output_path: str):
    if not os.path.isdir(root):
        sys.exit(f"Error: RESULTS_DIR '{root}' is not a directory.")

    agents = sorted(
        d for d in os.listdir(root)
        if os.path.isdir(os.path.join(root, d))
    )

    if not agents:
        sys.exit(f"No subdirectories found in '{root}'.")

    results = []
    for agent in agents:
        agent_dir = os.path.join(root, agent)
        missing = [
            f for f in [HUMAN_FILE, PERSONA_FILE]
            if not os.path.isfile(os.path.join(agent_dir, f))
        ]
        if missing:
            print(f"[SKIP] {agent}: missing {missing}", file=sys.stderr)
            continue

        h = aggregate_human_persona(os.path.join(agent_dir, HUMAN_FILE))
        p = aggregate_persona(os.path.join(agent_dir, PERSONA_FILE))
        results.append((agent, h, p))

    if not results:
        sys.exit("No valid agent directories found.")

    fieldnames = ["agent", "human_qwk", "human_acc", "persona_qwk", "persona_acc"]
    rows_out = [
        {
            "agent":       agent,
            "human_qwk":  f"{h['qwk']:.6f}",
            "human_acc":  f"{h['acc']:.6f}",
            "persona_qwk": f"{p['qwk']:.6f}",
            "persona_acc": f"{p['acc']:.6f}",
        }
        for agent, h, p in results
    ]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    print("# ASAP-SAS Style Aggregate Scores")
    print(f"# Results dir : {root}")
    print(f"# CSV saved to: {output_path}")
    print("#")
    print("# human_qwk   : Fisher-mean QWK across 10 tasks (vs human scores)")
    print("# human_acc   : Arithmetic mean exact-agreement across 10 tasks (vs human scores)")
    print("# persona_qwk : Arithmetic mean QWK across personas per task, then Fisher-mean across tasks")
    print("# persona_acc : Arithmetic mean acc across personas per task, then arithmetic mean across tasks")
    print()

    writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows_out)
    print()


if __name__ == "__main__":
    process_root(RESULTS_DIR, OUTPUT_PATH)