"""
Evaluation pipeline for automated essay scoring (AES) Oracle-Agent experiments.

Architecture
------------
For each (reveal_budget, explanation_config) pair specified in EVAL_CONFIGS, and
for each (name, constructor) pair in AGENTS, the pipeline:

  1. Validates that the observed persona set in model_scores.tsv matches the
     expected set declared in MAX_PERSONA_ID for every task.  Any mismatch
     immediately halts the run with a descriptive error before any trials begin.
  2. Iterates over every task and every model persona (1..MAX_PERSONA_ID[task]).
     Persona 0 (human scores) is run separately per task: its metrics are
     printed and saved, but it is NOT included in per-persona averaging.
  3. Runs N_TRIALS_PER_PERSONA independent trials per persona (each trial uses a
     distinct random seed so the Oracle shuffles ids differently each time).
     The same trial count applies to the human-score persona.
  4. Computes two metrics per trial:
       - QWK : quadratic weighted kappa  (primary AES metric)
       - Acc : exact-match accuracy
  5. Averages metrics first over trials (→ per-persona mean ± std), then over
     model personas (→ per-task mean), then over tasks (→ overall mean).
     Human-score trials are only reflected in the human_* output files.
  6. Writes results to a timestamped output directory:

       eval_outputs/{run_id}/
         {config_tag}/agent_{name}/
           trial_results.csv           raw score pairs — all model-persona trials
           human_trial_results.csv     raw score pairs — all human-persona trials
           persona_metrics.csv         per-(task,persona) mean ± std (model only)
           human_persona_metrics.csv   per-task human-score mean ± std
           task_metrics.csv            per-task mean averaged over model personas
           agent_summary.csv           overall mean across all tasks
         run_summary.csv               cross-agent × cross-config comparison table
         run_summary.txt               human-readable log (also printed to console)

Global constants (edit to configure)
--------------------------------------
N_TRIALS_PER_PERSONA : int
    Number of independent random trials per (task, persona) pair, including
    the human-score persona.

MAX_PERSONA_ID : dict[int, int]
    Maps task_id → maximum model persona id (personas 1..n per task).
    At startup the pipeline verifies that the observed set in model_scores.tsv
    matches exactly; any discrepancy raises PersonaMismatchError and halts.

EVAL_CONFIGS : list[tuple]
    List of (reveal_budget, explanation_config) pairs.
    reveal_budget: int (fixed) or float in (0, 1] (fraction of dataset size).
    explanation_config: bool.
    Must be non-empty at runtime — an empty list raises ConfigError.

AGENTS : list[tuple[str, Callable]]
    List of (display_name, factory_function) pairs.  Populate this list before
    running.  display_name is used verbatim in output filenames and tables.

ORACLE_DIR : Path
    Directory containing main_oracle.py and facilitator.py.
    Resolved as (script location)/../oracles/.
    The directory is prepended to sys.path at import time.

AGENTS_DIR : Path
    Directory containing agent modules (root/agents/).
    Resolved as (script location)/../agents/.
    Also prepended to sys.path at import time.

OUTPUTS_FOLDER : Path
    Root directory under which per-run subdirectories are created.

Agent protocol
--------------
Each factory must be a zero-argument callable returning a fresh agent callable:

    def MyAgent():
        def agent(msg):
            if msg is None:
                return ["get_ids", [], {}]
            ...
            return ["submit_predictions", [predictions], {}]
        return agent

    AGENTS = [("MyAgent", MyAgent), ...]

Created by Ethan with assistance from Claude (Anthropic), March 2026.
"""

from __future__ import annotations

import csv
import math
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Callable

# ── Global constants ─────────────────────────────────────────────────────────

# Number of independent random trials per (task, persona) pair.
N_TRIALS_PER_PERSONA: int = 5

# Maps task_id → maximum model persona id (personas numbered 1..n).
MAX_PERSONA_ID: dict[int, int] = {
    1:  7,
    2:  7,
    3:  7,
    4:  5,
    5:  6,
    6:  7,
    7:  10,
    8:  5,
    9:  7,
    10: 8,
}

# List of (reveal_budget, explanation_config) pairs.
# Must be non-empty at runtime; populate before calling run_evaluation().
EVAL_CONFIGS: list[tuple] = [
    (100, False),
    # (100, True),
    # (5,    False),
    # (5,    True),
    # (0.10, False),
    # (0.10, True),
]

# Directory containing main_oracle.py and facilitator.py.
# These live in a sibling folder relative to this script; adjust the name to
# match your actual layout (e.g. "oracle", "src", "grading_oracle", …).
ORACLE_DIR: Path = Path(__file__).parent.parent / "oracles"

# Directory containing agent modules (root/agents/).
AGENTS_DIR: Path = Path(__file__).parent.parent / "agents"

# Root directory for all output files.
OUTPUTS_FOLDER: Path = Path(__file__).parent / "eval_outputs"

# ── Oracle and agents path injection ─────────────────────────────────────────
# Prepend both directories so that `import main_oracle`, `import facilitator`,
# and any agent modules resolve correctly regardless of working directory.
for _dir in (ORACLE_DIR, AGENTS_DIR):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

# ── Agent registry ────────────────────────────────────────────────────────────
# Each entry is (display_name: str, factory: Callable[[], agent_callable]).
# display_name is used verbatim in filenames and summary tables.
#
# Example:
#   from my_agents import MyAgentFactory
#   AGENTS = [
#       ("MyAgent", MyAgentFactory),
#   ]
from mode_baseline import ModeBaselineAgent
from bow_upfront_reveal_baseline import BoWUpfrontRevealAgent
from bow_dynamic_reveal_baseline import BoWDynamicRevealAgent
from knn_upfront_reveal_baseline import KNNUpfrontRevealAgent
from knn_dynamic_reveal_baseline import KNNDynamicRevealAgent
from sentence_transformers import SentenceTransformer
_shared_model = SentenceTransformer("all-MiniLM-L6-v2")
_emb_cache = {}  # dict[task_id, dict[text, np.ndarray]]
AGENTS: list[tuple[str, Callable]] = [
    # ("AgentName", factory_function),
    ("Mode Baseline", ModeBaselineAgent),
    ("Bag-of-Words Upfront Reveal Baseline", lambda: BoWUpfrontRevealAgent(k=5)),
    ("Bag-of-Words Dynamic Reveal Baseline", lambda: BoWDynamicRevealAgent(k=5)),
    ("KNN Upfront Reveal Baseline", lambda: KNNUpfrontRevealAgent(k=5, model=_shared_model, embedding_cache=_emb_cache)),
    ("KNN Dynamic Reveal Baseline", lambda: KNNDynamicRevealAgent(k=5, model=_shared_model, embedding_cache=_emb_cache)),
]

# ── Metrics ───────────────────────────────────────────────────────────────────

METRIC_NAMES: list[str] = ["qwk", "acc"]

# ── Exceptions ────────────────────────────────────────────────────────────────

class ConfigError(Exception):
    """Raised for invalid pipeline configuration before any trials are run."""


class PersonaMismatchError(Exception):
    """Raised when the observed persona set does not match MAX_PERSONA_ID."""


# ── Metric implementations ────────────────────────────────────────────────────

def _qwk(y_true: list[int], y_pred: list[int]) -> float:
    """Quadratic weighted kappa (pure Python, handles any contiguous int range)."""
    if not y_true:
        return float("nan")
    min_r = min(min(y_true), min(y_pred))
    max_r = max(max(y_true), max(y_pred))
    n_classes = max_r - min_r + 1
    if n_classes == 1:
        return 1.0

    n = len(y_true)
    W = [[((i - j) ** 2) / ((n_classes - 1) ** 2)
          for j in range(n_classes)] for i in range(n_classes)]

    O = [[0] * n_classes for _ in range(n_classes)]
    for t, p in zip(y_true, y_pred):
        O[t - min_r][p - min_r] += 1

    hist_t = [0] * n_classes
    hist_p = [0] * n_classes
    for t, p in zip(y_true, y_pred):
        hist_t[t - min_r] += 1
        hist_p[p - min_r] += 1

    E = [[hist_t[i] * hist_p[j] / n for j in range(n_classes)]
         for i in range(n_classes)]

    num = sum(W[i][j] * O[i][j]
              for i in range(n_classes) for j in range(n_classes))
    den = sum(W[i][j] * E[i][j]
              for i in range(n_classes) for j in range(n_classes))
    return 1.0 if den == 0 else 1.0 - num / den


def _accuracy(y_true: list[int], y_pred: list[int]) -> float:
    if not y_true:
        return float("nan")
    return sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)


def _compute_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    return {"qwk": _qwk(y_true, y_pred), "acc": _accuracy(y_true, y_pred)}


# ── Aggregation helpers ───────────────────────────────────────────────────────

def _mean(values: list[float]) -> float:
    valid = [v for v in values if not (isinstance(v, float) and math.isnan(v))]
    return sum(valid) / len(valid) if valid else float("nan")


def _std(values: list[float]) -> float:
    valid = [v for v in values if not (isinstance(v, float) and math.isnan(v))]
    if len(valid) < 2:
        return float("nan")
    mu = sum(valid) / len(valid)
    return math.sqrt(sum((v - mu) ** 2 for v in valid) / (len(valid) - 1))


def _metrics_for_rows(rows: list[dict]) -> tuple[dict[str, float], int]:
    """
    Compute metrics for a list of per-response result dicts.

    Pairs where ``true_score`` is ``None`` are sentinel records for
    null-score responses that were excluded from grading by the Oracle (they
    were never assigned agent ids and were never submitted as predictions).
    Both ``true_score`` and ``predicted_score`` are ``None`` for these rows.
    They are excluded before computing metrics; the second return value
    reports how many were skipped so callers can log or accumulate the count.

    Returns
    -------
    metrics : dict[str, float]
    n_null  : int — number of sentinel pairs skipped
    """
    valid = [r for r in rows if r["true_score"] is not None]
    n_null = len(rows) - len(valid)
    if not valid:
        return {m: float("nan") for m in METRIC_NAMES}, n_null
    return _compute_metrics(
        [r["true_score"]      for r in valid],
        [r["predicted_score"] for r in valid],
    ), n_null


def _average_metrics(mlist: list[dict[str, float]]) -> dict[str, float]:
    return {m: _mean([d[m] for d in mlist]) for m in METRIC_NAMES}


def _std_metrics(mlist: list[dict[str, float]]) -> dict[str, float]:
    return {m: _std([d[m] for d in mlist]) for m in METRIC_NAMES}


# ── I/O helpers ───────────────────────────────────────────────────────────────

def _fmt(v: float, decimals: int = 4) -> str:
    return "nan" if (isinstance(v, float) and math.isnan(v)) else f"{v:.{decimals}f}"


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# ── Persona-set validation ────────────────────────────────────────────────────

def _validate_persona_sets() -> None:
    """
    Load model_scores.tsv and confirm that for every task in MAX_PERSONA_ID the
    set of observed persona ids is exactly {1..MAX_PERSONA_ID[task_id]}.

    Raises PersonaMismatchError listing all mismatches found, halting the run
    before any trial is executed.
    """
    try:
        from main_oracle import MODEL_SCORES_PATH
    except ImportError as exc:
        raise ImportError(
            "Could not import MODEL_SCORES_PATH from main_oracle. "
            "Ensure main_oracle.py is on sys.path."
        ) from exc

    path = Path(MODEL_SCORES_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"model_scores.tsv not found at {path}. Cannot validate persona sets."
        )

    # Collect (task_id, persona_id) pairs present in the file.
    observed: dict[int, set[int]] = {}
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for raw in reader:
            row = {k.lower(): v for k, v in raw.items()}
            try:
                tid = int(row["task_id"])
                pid = int(row["persona_id"])
            except (KeyError, ValueError):
                continue
            observed.setdefault(tid, set()).add(pid)

    mismatches: list[str] = []
    for task_id, max_pid in sorted(MAX_PERSONA_ID.items()):
        expected = set(range(1, max_pid + 1))
        found    = observed.get(task_id, set())
        if found != expected:
            parts = []
            if expected - found:
                parts.append(f"missing from data: {sorted(expected - found)}")
            if found - expected:
                parts.append(f"unexpected in data: {sorted(found - expected)}")
            mismatches.append(
                f"  task {task_id}: expected {sorted(expected)} — {'; '.join(parts)}"
            )

    if mismatches:
        raise PersonaMismatchError(
            "Persona set mismatch(es) — halting before any trials:\n"
            + "\n".join(mismatches)
        )


# ── Single-trial runner ───────────────────────────────────────────────────────

def _run_single_trial(
    factory: Callable,
    task_id: int,
    persona_id: int,
    reveal_budget,
    explanation_config: bool,
    seed: int,
) -> list[dict] | None:
    """Run one trial; return per-response result rows or None on failure."""
    try:
        from main_oracle import Oracle
        from facilitator import Facilitator
    except ImportError as exc:
        raise ImportError(
            "Could not import Oracle/Facilitator. "
            "Ensure main_oracle.py and facilitator.py are on sys.path."
        ) from exc

    oracle = Oracle(
        task_id=task_id,
        persona_id=persona_id,
        reveal_budget=reveal_budget,
        explanation_config=explanation_config,
        seed=seed,
        raise_on_error=True,
    )

    try:
        from facilitator import Facilitator
        Facilitator(factory(), oracle).run()
    except Exception:
        print(
            f"    [WARN] seed={seed} task={task_id} "
            f"persona={'human' if persona_id == 0 else persona_id} raised:\n"
            + traceback.format_exc(limit=5),
            file=sys.stderr,
        )
        return None

    if oracle.results is None:
        print(
            f"    [WARN] seed={seed} task={task_id} "
            f"persona={'human' if persona_id == 0 else persona_id}: "
            "oracle.results is None (agent never called submit_predictions?).",
            file=sys.stderr,
        )
        return None

    return [
        {
            "task_id":         task_id,
            "persona_id":      persona_id,
            "trial_seed":      seed,
            "trial_idx":       seed,
            "response_id":     real_id,
            "true_score":      entry["true_score"],
            "predicted_score": entry["predicted_score"],
        }
        for real_id, entry in oracle.results.items()
    ]


# ── Per-persona trial loop ────────────────────────────────────────────────────

def _run_persona_trials(
    factory: Callable,
    task_id: int,
    persona_id: int,
    reveal_budget,
    explanation_config: bool,
    log: Callable[[str], None],
    prefix: str = "",
) -> tuple[list[dict], list[dict[str, float]]]:
    """
    Run N_TRIALS_PER_PERSONA trials for one (task, persona) pair.

    Returns (all_rows, trial_metric_list) — rows from all successful trials and
    a list of per-trial metric dicts (one per successful trial).
    """
    all_rows: list[dict] = []
    trial_metrics: list[dict[str, float]] = []
    total_null = 0

    persona_label = "human" if persona_id == 0 else str(persona_id)

    for trial_idx in range(N_TRIALS_PER_PERSONA):
        seed = trial_idx
        log(
            f"    {prefix}task={task_id} persona={persona_label} "
            f"trial={trial_idx + 1}/{N_TRIALS_PER_PERSONA} seed={seed}"
        )
        rows = _run_single_trial(
            factory, task_id, persona_id, reveal_budget, explanation_config, seed
        )
        if rows is None:
            continue
        all_rows.extend(rows)
        metrics, n_null = _metrics_for_rows(rows)
        total_null += n_null
        if n_null:
            log(f"      [null] {n_null} sentinel record(s) (null-score responses excluded from grading) skipped in metrics")
        trial_metrics.append(metrics)

    return all_rows, trial_metrics, total_null


# ── Main evaluation function ──────────────────────────────────────────────────

def _config_tag(reveal_budget, explanation_config: bool) -> str:
    budget_str = (
        f"{reveal_budget:.2f}".replace(".", "p")
        if isinstance(reveal_budget, float)
        else str(reveal_budget)
    )
    return f"budget{budget_str}_{'expl' if explanation_config else 'noexpl'}"


def run_evaluation(
    agents: list[tuple[str, Callable]] | None = None,
    output_root: Path | None = None,
) -> None:
    """
    Run the full evaluation sweep and write results to disk.

    Parameters
    ----------
    agents : list of (name, factory) pairs, optional
        Overrides module-level AGENTS if supplied.
    output_root : Path, optional
        Overrides OUTPUTS_FOLDER if supplied.
    """
    # ── Validate config ───────────────────────────────────────────────────────
    if not EVAL_CONFIGS:
        raise ConfigError(
            "EVAL_CONFIGS is empty. "
            "Populate it with (reveal_budget, explanation_config) pairs before running."
        )

    named_agents = agents if agents is not None else AGENTS
    if not named_agents:
        raise ConfigError(
            "No agents registered. "
            "Populate AGENTS (or pass the agents= argument) before running."
        )

    # ── Persona-set check (halts on any mismatch) ─────────────────────────────
    _validate_persona_sets()

    # ── Set up output directory ───────────────────────────────────────────────
    root    = Path(output_root) if output_root is not None else OUTPUTS_FOLDER
    run_id  = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []

    def _log(line: str = "") -> None:
        print(line)
        log_lines.append(line)

    _log("=" * 72)
    _log(f"AES Evaluation Pipeline — run {run_id}")
    _log(f"Tasks:          {sorted(MAX_PERSONA_ID.keys())}")
    _log(f"Trials/persona: {N_TRIALS_PER_PERSONA}")
    _log(f"Eval configs:   {EVAL_CONFIGS}")
    _log(f"Agents:         {[n for n, _ in named_agents]}")
    _log(f"Metrics:        {METRIC_NAMES}")
    _log("=" * 72)

    summary_rows: list[dict] = []

    for reveal_budget, explanation_config in EVAL_CONFIGS:
        cfg_tag = _config_tag(reveal_budget, explanation_config)
        _log(f"\n{'─' * 72}")
        _log(f"CONFIG: {cfg_tag}")
        _log(f"{'─' * 72}")

        for agent_name, factory in named_agents:
            _log(f"\n  Agent: {agent_name}")

            agent_dir = run_dir / cfg_tag / f"agent_{agent_name}"
            agent_dir.mkdir(parents=True, exist_ok=True)

            # Model-persona accumulators
            all_trial_rows:       list[dict]              = []
            persona_metric_rows:  list[dict]              = []
            task_metric_rows:     list[dict]              = []
            all_task_metrics:     list[dict[str, float]]  = []

            # Human-persona accumulators (collected but NOT averaged into overall)
            all_human_trial_rows:      list[dict] = []
            human_persona_metric_rows: list[dict] = []

            for task_id in sorted(MAX_PERSONA_ID.keys()):
                _log(f"\n  ── task {task_id} ──")

                # ── Human-score run (persona 0) ───────────────────────────────
                h_rows, h_trial_metrics, h_null = _run_persona_trials(
                    factory, task_id, 0,
                    reveal_budget, explanation_config,
                    _log, prefix="[human] ",
                )
                all_human_trial_rows.extend(h_rows)

                if h_trial_metrics:
                    h_avg = _average_metrics(h_trial_metrics)
                    h_std = _std_metrics(h_trial_metrics)
                    h_prow = {
                        "task_id":    task_id,
                        "persona_id": 0,
                        "n_trials":   len(h_trial_metrics),
                        "n_null_skipped": h_null,
                        **{f"{m}_mean": h_avg[m] for m in METRIC_NAMES},
                        **{f"{m}_std":  h_std[m] for m in METRIC_NAMES},
                    }
                    human_persona_metric_rows.append(h_prow)
                    null_note = f"  ({h_null} null skipped)" if h_null else ""
                    _log(
                        f"    → [human] task={task_id}{null_note}: "
                        + "  ".join(f"{m}={_fmt(h_avg[m])}" for m in METRIC_NAMES)
                    )
                else:
                    _log(f"    [WARN] No successful human trials for task={task_id}.")

                # ── Model-persona runs ────────────────────────────────────────
                task_persona_metrics: list[dict[str, float]] = []

                for persona_id in range(1, MAX_PERSONA_ID[task_id] + 1):
                    rows, trial_metrics, p_null = _run_persona_trials(
                        factory, task_id, persona_id,
                        reveal_budget, explanation_config,
                        _log,
                    )
                    all_trial_rows.extend(rows)

                    if not trial_metrics:
                        _log(
                            f"    [WARN] No successful trials for "
                            f"task={task_id} persona={persona_id}; skipping."
                        )
                        continue

                    avg = _average_metrics(trial_metrics)
                    std = _std_metrics(trial_metrics)
                    task_persona_metrics.append(avg)

                    persona_metric_rows.append({
                        "task_id":        task_id,
                        "persona_id":     persona_id,
                        "n_trials":       len(trial_metrics),
                        "n_null_skipped": p_null,
                        **{f"{m}_mean": avg[m] for m in METRIC_NAMES},
                        **{f"{m}_std":  std[m] for m in METRIC_NAMES},
                    })

                if not task_persona_metrics:
                    _log(f"    [WARN] No model-persona metrics for task={task_id}; skipping.")
                    continue

                task_avg = _average_metrics(task_persona_metrics)
                all_task_metrics.append(task_avg)

                task_metric_rows.append({
                    "task_id":    task_id,
                    "n_personas": len(task_persona_metrics),
                    **{f"{m}_mean": task_avg[m] for m in METRIC_NAMES},
                })
                _log(
                    f"    → task={task_id} model avg "
                    f"({len(task_persona_metrics)} persona(s)): "
                    + "  ".join(f"{m}={_fmt(task_avg[m])}" for m in METRIC_NAMES)
                )

            # ── Write per-agent CSV files ─────────────────────────────────────
            _write_csv(agent_dir / "trial_results.csv",          all_trial_rows)
            _write_csv(agent_dir / "human_trial_results.csv",    all_human_trial_rows)
            _write_csv(agent_dir / "persona_metrics.csv",        persona_metric_rows)
            _write_csv(agent_dir / "human_persona_metrics.csv",  human_persona_metric_rows)
            _write_csv(agent_dir / "task_metrics.csv",           task_metric_rows)

            # Overall (model personas only)
            overall = (
                _average_metrics(all_task_metrics)
                if all_task_metrics
                else {m: float("nan") for m in METRIC_NAMES}
            )
            agent_summary_row = {
                "config":  cfg_tag,
                "agent":   agent_name,
                "n_tasks": len(all_task_metrics),
                **{f"{m}_mean": overall[m] for m in METRIC_NAMES},
            }
            _write_csv(agent_dir / "agent_summary.csv", [agent_summary_row])
            summary_rows.append(agent_summary_row)

            # Human overall (informational only, printed but not in summary table)
            h_overall_str = ""
            if human_persona_metric_rows:
                h_overall = _average_metrics(
                    [{m: r[f"{m}_mean"] for m in METRIC_NAMES}
                     for r in human_persona_metric_rows]
                )
                h_overall_str = (
                    "  |  human (informational): "
                    + "  ".join(f"{m}={_fmt(h_overall[m])}" for m in METRIC_NAMES)
                )

            _log(
                f"\n  ✓ {agent_name} | {cfg_tag}"
                f"\n    model overall: "
                + "  ".join(f"{m}={_fmt(overall[m])}" for m in METRIC_NAMES)
                + h_overall_str
            )

    # ── Cross-agent comparison table ──────────────────────────────────────────
    _write_csv(run_dir / "run_summary.csv", summary_rows)

    _log(f"\n{'=' * 72}")
    _log("CROSS-AGENT / CROSS-CONFIG SUMMARY  (model personas only)")
    _log(f"{'=' * 72}")
    col_w = max((len(n) for n, _ in named_agents), default=8) + 2
    hdr = (
        f"{'Config':<32} {'Agent':<{col_w}} "
        + "  ".join(f"{m:>8}" for m in METRIC_NAMES)
    )
    _log(hdr)
    _log("─" * len(hdr))
    for row in summary_rows:
        _log(
            f"{row['config']:<32} {row['agent']:<{col_w}} "
            + "  ".join(f"{_fmt(row[f'{m}_mean']):>8}" for m in METRIC_NAMES)
        )

    _log(f"\nOutputs written to: {run_dir}")

    (run_dir / "run_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    print(f"\nLog saved to: {run_dir / 'run_summary.txt'}")


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_evaluation()