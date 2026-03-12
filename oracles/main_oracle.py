"""
Oracle for automated essay scoring experiments (task- and persona-specific).

Each Oracle instance is bound to a single task and persona at creation time.
Persona 0 is special: it reads human scores from the merged dataset rather
than model-generated persona scores.

Overview
--------
The Oracle is instantiated by the experiment designer with a task id, persona
id, reveal budget, and explanation config flag. It is then passed to a
Facilitator along with a user-written Agent.

To prevent the agent from correlating student response ids with any external
ordering, the Oracle randomizes ids at init time: the real response ids are
shuffled and reassigned as sequential integers starting from 1. All agent-
facing commands use these randomized ids. Predictions submitted by the agent
are automatically mapped back to original ids before storage.

File Paths
----------
All data files are resolved relative to PROJECT_ROOT / "data" / "merged_datasets".
By convention the oracle module lives one directory below the project root, so
PROJECT_ROOT is set to ``Path(__file__).parent.parent``.

    MODEL_SCORES_PATH   — model_scores.tsv
                          columns: task_id, persona_id, response_id, score,
                                   explanation
    HUMAN_SCORES_PATH   — merged_dataset_human_scores.csv
                          columns: Id, EssaySet, Score
    PROMPTS_PATH        — merged_dataset.tsv
                          columns: Id, EssaySet, EssayText
    GRADING_SCALE_PATH  — grading_scale_human_scores.csv
                          columns: EssaySet, MinScore, MaxScore

Message Protocol
----------------
All messages sent to the Oracle must be of the form::

    [command: str, args: list, kwargs: dict]

``args`` and ``kwargs`` may be omitted (defaulting to [] and {} respectively).
A bare string is treated as [string, [], {}].

Null Scores
-----------
Responses whose true score is null in the source file are silently excluded
from the active grading set at init time.  They are never assigned an agent
id and never appear in ``get_ids`` results, so agents cannot waste reveal
budget on them.  After ``submit_predictions`` is called, these responses are
appended to ``self.results`` with ``predicted_score=None`` and
``true_score=None`` so that record counts remain consistent.  The evaluation
pipeline recognises these sentinel pairs and excludes them from all metric
computations.

Commands
--------

### ``get_task``
    Return the task id this Oracle is bound to.

    - Args: none
    - Returns: ``int``

### ``get_ids``
    Return the list of randomized response ids available in this experiment.
    Responses with a null true score are excluded and will never appear here.

    - Args: none
    - Returns: ``list[int]`` — sequential ids 1..N in sorted order.

### ``get_essay_texts``
    Return essay texts for this task, using randomized ids.
    Only non-null-score responses are included.

    - Args: none
    - Returns: ``pd.DataFrame`` with columns ``[Id, EssayText]`` where Id is
      the randomized id, sorted by Id.

### ``get_score_range``
    Return the declared score range for this task from the grading scale file.

    - Args: none
    - Returns: ``(min_score: int, max_score: int)``

### ``get_remaining_budget``
    Return the number of label reveals remaining.

    - Args: none
    - Returns: ``int``

### ``reveal_labels``
    Reveal ground-truth labels for the given randomized ids. Re-revealing a
    previously revealed id is free and does not consume budget. Because all
    agent-facing ids are guaranteed to have a non-null true score, every
    granted reveal returns a valid integer score.

    If ``explanation_config`` is True, each revealed entry includes both the
    score and the explanation string.  Explanations may be ``None`` — this is
    distinct from an empty string and means no explanation was recorded for
    that response.  Agents must check ``entry["explanation"] is not None``
    before treating the value as a string.

    - Args:
        - ``ids`` (list[int]): Randomized response ids to reveal.
    - Returns:
        - If ``explanation_config`` is False: ``dict[int, int | None]``
          mapping randomized id to score. A value of ``None`` means the id
          was denied due to budget exhaustion (score is always a valid int
          when granted).
        - If ``explanation_config`` is True: ``dict[int, dict | None]``
          mapping randomized id to ``{"score": int, "explanation": str | None}``,
          or ``None`` (top-level) if the id was denied due to budget
          exhaustion.

### ``submit_predictions``
    Submit final predictions and end the experiment. Predictions use
    randomized ids; results are stored internally keyed by original ids.

    - Args:
        - ``predictions`` (dict[int, int]): Randomized id → predicted score.
          Must cover exactly the ids returned by ``get_ids`` (i.e. the
          non-null-score responses).  Null predictions are not permitted.
    - Returns: ``None`` (signals completion to the Facilitator).
    - Side effects: Populates ``self.results``.

    ``self.results`` is a ``dict[int, dict]`` keyed by original response id::

        {
            original_id: {
                "predicted_score": int | None,
                "true_score":      int | None,
            }
        }

    Entries for non-null-score responses have integer values for both fields.
    Entries for null-score responses (those excluded from grading) have
    ``predicted_score=None`` and ``true_score=None``; these are sentinel
    records for bookkeeping only and are excluded from all metric computations.

Error Handling
--------------
By default (``raise_on_error=True``), invalid commands or arguments raise
exceptions. If ``raise_on_error=False``, errors are returned as strings of the
form ``"ERROR: ..."``.

Created by Ethan with assistance from Claude (Anthropic), March 2026.
"""

import random
import warnings
from pathlib import Path

import pandas as pd

# numpy is used only for isinstance checks against np.integer in score
# validation. Gracefully degrade if not installed.
try:
    import numpy as np
except ImportError:
    class _FakeNumpy:
        integer = ()
    np = _FakeNumpy()

# ── Project paths ──────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).parent.parent

_DATA_DIR = PROJECT_ROOT / "data" / "merged_dataset"

MODEL_SCORES_PATH  = _DATA_DIR / "model_scores.tsv"
HUMAN_SCORES_PATH  = _DATA_DIR / "merged_dataset_human_scores.csv"
PROMPTS_PATH       = _DATA_DIR / "merged_dataset.tsv"
GRADING_SCALE_PATH = _DATA_DIR / "grading_scale_human_scores.csv"


# ── Oracle ─────────────────────────────────────────────────────────────────

class Oracle:
    """
    Task- and persona-specific oracle for automated essay scoring experiments.

    Parameters
    ----------
    task_id : int
        The essay task (EssaySet) this oracle is bound to.
    persona_id : int
        The persona whose grades are used. 0 means human scores.
    reveal_budget : int or float
        Controls how many labels the agent may reveal.
        - ``int``: fixed number of reveals.
        - ``float`` (0 < x <= 1): fraction of the total ids in this task.
    explanation_config : bool
        If True, ``reveal_labels`` returns both score and explanation per id.
        If False, only the score is returned.
    seed : int or None
        Random seed for id shuffling. If None, shuffling is non-deterministic.
    raise_on_error : bool
        If True (default), errors raise exceptions.
        If False, errors are returned as ``"ERROR: ..."`` strings.

    Attributes
    ----------
    task_id : int
    persona_id : int
    explanation_config : bool
    results : dict or None
        Populated after ``submit_predictions`` is called. None until then.
    """

    def __init__(
        self,
        task_id,
        persona_id,
        reveal_budget,
        explanation_config,
        seed=None,
        raise_on_error=True,
    ):
        self.task_id = task_id
        self.persona_id = persona_id
        self.explanation_config = explanation_config
        self.results = None
        self._raise_on_error = raise_on_error

        # ── Load prompts ───────────────────────────────────────────────
        self._prompts = self._load_prompts(PROMPTS_PATH, task_id)
        if self._prompts.empty:
            raise ValueError(
                f"No essay texts found for task_id={task_id} in {PROMPTS_PATH}"
            )

        # ── Load grades ────────────────────────────────────────────────
        if persona_id == 0:
            self._grades = self._load_human_grades(HUMAN_SCORES_PATH, task_id)
        else:
            self._grades = self._load_model_grades(
                MODEL_SCORES_PATH, task_id, persona_id
            )

        if self._grades.empty:
            raise ValueError(
                f"No grades found for task_id={task_id}, "
                f"persona_id={persona_id}."
            )

        # ── Restrict to ids present in both prompts and grades ─────────
        common_ids = set(self._prompts["Id"]) & set(self._grades["Id"])
        if not common_ids:
            raise ValueError(
                f"No ids in common between prompts and grades for "
                f"task_id={task_id}, persona_id={persona_id}."
            )

        missing_from_grades = set(self._prompts["Id"]) - common_ids
        if missing_from_grades:
            warnings.warn(
                f"{len(missing_from_grades)} prompt id(s) have no matching "
                f"grade and will be excluded."
            )

        self._prompts = (
            self._prompts[self._prompts["Id"].isin(common_ids)]
            .sort_values("Id")
            .reset_index(drop=True)
        )
        self._grades = (
            self._grades[self._grades["Id"].isin(common_ids)]
            .sort_values("Id")
            .reset_index(drop=True)
        )

        # ── Score range (from declared grading scale) ──────────────────
        scale = self._load_scale_file(GRADING_SCALE_PATH)
        if task_id not in scale:
            raise ValueError(
                f"No score scale found for task_id={task_id} in "
                f"{GRADING_SCALE_PATH}"
            )
        self._score_min, self._score_max = scale[task_id]

        # ── Separate null-score rows from valid rows ───────────────────
        # Null scores indicate missing grades, not a score of zero. These
        # responses are excluded from the active grading set so agents never
        # see or spend budget on them. Their real ids are stored in
        # _null_real_ids and appended to self.results as sentinel records
        # after submit_predictions is called.
        null_mask = self._grades["Score"].isna()
        null_count = null_mask.sum()
        if null_count:
            warnings.warn(
                f"[Oracle] task={task_id} persona={persona_id}: "
                f"{null_count} response(s) have null Score and will be "
                f"excluded from the grading set (not assigned agent ids)."
            )
        self._null_real_ids: list[int] = (
            self._grades.loc[null_mask, "Id"].astype(int).tolist()
        )
        valid_grades = self._grades[~null_mask].reset_index(drop=True)

        # ── Validate non-null true grades against declared range ───────
        bad_true = [
            (int(row["Id"]), int(row["Score"]))
            for _, row in valid_grades.iterrows()
            if not (self._score_min <= int(row["Score"]) <= self._score_max)
        ]
        if bad_true:
            lines = [
                f"  Id {id_val}: score {score} not in "
                f"[{self._score_min}, {self._score_max}]"
                for id_val, score in bad_true[:10]
            ]
            suffix = f"\n  ... and {len(bad_true) - 10} more" if len(bad_true) > 10 else ""
            raise ValueError(
                f"[Oracle] task={task_id} persona={persona_id}: "
                f"{len(bad_true)} true grade(s) violate the declared score "
                f"range [{self._score_min}, {self._score_max}]:\n"
                + "\n".join(lines) + suffix
            )

        # ── Id randomization (valid rows only) ────────────────────────
        # Shuffle real ids of valid responses; assign sequential agent ids 1..N.
        real_ids = valid_grades["Id"].tolist()
        rng = random.Random(seed)
        rng.shuffle(real_ids)

        self._agent_to_real = {agent_id: real_id
                               for agent_id, real_id in enumerate(real_ids, start=1)}
        self._real_to_agent = {real_id: agent_id
                               for agent_id, real_id in self._agent_to_real.items()}

        # ── Build lookup: real_id → grade row (valid rows only) ───────
        self._grades_by_real_id = {
            int(row["Id"]): row
            for _, row in valid_grades.iterrows()
        }

        # ── Reveal budget (sized against valid set) ────────────────────
        n_ids = len(real_ids)
        if isinstance(reveal_budget, float):
            budget = max(0, int(reveal_budget * n_ids))
        else:
            budget = max(0, int(reveal_budget))

        self._max_budget = budget
        self._remaining_budget = budget
        self._revealed_agent_ids = set()   # agent ids revealed so far

        # ── Command dispatch ───────────────────────────────────────────
        self._dispatch = {
            "get_task":             self._cmd_get_task,
            "get_ids":              self._cmd_get_ids,
            "get_essay_texts":      self._cmd_get_essay_texts,
            "get_score_range":      self._cmd_get_score_range,
            "get_remaining_budget": self._cmd_get_remaining_budget,
            "reveal_labels":        self._cmd_reveal_labels,
            "submit_predictions":   self._cmd_submit_predictions,
        }

    # ── Error handling ─────────────────────────────────────────────────────

    def _error(self, message):
        if self._raise_on_error:
            raise ValueError(message)
        return f"ERROR: {message}"

    # ── Data loading helpers ───────────────────────────────────────────────

    @staticmethod
    def _load_prompts(path, task_id):
        """Load merged_dataset.tsv and filter to task_id."""
        df = pd.read_csv(path, sep="\t")
        col_map = {c.lower(): c for c in df.columns}
        df = df.rename(columns={
            col_map.get("id",        "Id"):        "Id",
            col_map.get("essayset",  "EssaySet"):  "EssaySet",
            col_map.get("essaytext", "EssayText"): "EssayText",
        })
        df = df[["Id", "EssaySet", "EssayText"]].copy()
        return df[df["EssaySet"] == task_id].copy()

    @staticmethod
    def _load_human_grades(path, task_id):
        """Load merged_dataset_human_scores.csv and filter to task_id."""
        df = pd.read_csv(path)
        col_map = {c.lower(): c for c in df.columns}
        df = df.rename(columns={
            col_map.get("id",       "Id"):       "Id",
            col_map.get("essayset", "EssaySet"): "EssaySet",
            col_map.get("score",    "Score"):    "Score",
        })
        df = df[["Id", "EssaySet", "Score"]].copy()
        # Human grades have no explanation column
        df["Explanation"] = None
        return df[df["EssaySet"] == task_id].copy()

    @staticmethod
    def _load_model_grades(path, task_id, persona_id):
        """Load model_scores.tsv and filter to task_id and persona_id."""
        df = pd.read_csv(path, sep="\t")
        col_map = {c.lower(): c for c in df.columns}
        df = df.rename(columns={
            col_map.get("task_id",    "task_id"):    "EssaySet",
            col_map.get("persona_id", "persona_id"): "PersonaId",
            col_map.get("response_id","response_id"):"Id",
            col_map.get("score",      "score"):      "Score",
            col_map.get("explanation","explanation"):"Explanation",
        })
        df = df[["Id", "EssaySet", "PersonaId", "Score", "Explanation"]].copy()
        df = df[
            (df["EssaySet"] == task_id) & (df["PersonaId"] == persona_id)
        ].copy()
        return df[["Id", "EssaySet", "Score", "Explanation"]].copy()

    @staticmethod
    def _load_scale_file(path):
        """Load grading_scale_human_scores.csv and return a dict mapping
        task_id (EssaySet) to (min_score, max_score)."""
        df = pd.read_csv(path)
        col_map = {c.lower(): c for c in df.columns}
        df = df.rename(columns={
            col_map.get("essayset",  "EssaySet"):  "EssaySet",
            col_map.get("minscore",  "MinScore"):  "MinScore",
            col_map.get("maxscore",  "MaxScore"):  "MaxScore",
        })
        return {
            int(row["EssaySet"]): (int(row["MinScore"]), int(row["MaxScore"]))
            for _, row in df.iterrows()
        }

    # ── Message dispatch ───────────────────────────────────────────────────

    def __call__(self, message):
        """
        Process a message from the agent.

        Parameters
        ----------
        message : str or list
            Either a bare command string, or ``[command, args, kwargs]``.
            ``args`` and ``kwargs`` may be omitted.

        Returns
        -------
        object or None
            The response to return to the agent, or None to signal
            the end of the experiment.
        """
        if isinstance(message, str):
            command, args, kwargs = message, [], {}
        elif isinstance(message, (list, tuple)):
            command = message[0]
            args    = message[1] if len(message) > 1 else []
            kwargs  = message[2] if len(message) > 2 else {}
        else:
            return self._error(
                f"Unrecognized message format: {type(message).__name__}"
            )

        handler = self._dispatch.get(command)
        if handler is None:
            return self._error(
                f"Unknown command '{command}'. "
                f"Available: {sorted(self._dispatch.keys())}"
            )

        try:
            return handler(*args, **kwargs)
        except TypeError as e:
            return self._error(f"Bad arguments for '{command}': {e}")

    # ── Command implementations ────────────────────────────────────────────

    def _cmd_get_task(self):
        """Return the task id this oracle is bound to."""
        return self.task_id

    def _cmd_get_ids(self):
        """Return the sorted list of randomized agent ids."""
        return sorted(self._agent_to_real.keys())

    def _cmd_get_essay_texts(self):
        """Return essay texts with randomized ids."""
        rows = []
        for agent_id, real_id in self._agent_to_real.items():
            prompt_row = self._prompts[self._prompts["Id"] == real_id]
            if prompt_row.empty:
                continue
            rows.append({
                "Id":        agent_id,
                "EssayText": prompt_row.iloc[0]["EssayText"],
            })
        df = pd.DataFrame(rows, columns=["Id", "EssayText"])
        return df.sort_values("Id").reset_index(drop=True)

    def _cmd_get_score_range(self):
        """Return (min_score, max_score) derived from grades data."""
        return (self._score_min, self._score_max)

    def _cmd_get_remaining_budget(self):
        """Return the number of reveals remaining."""
        return self._remaining_budget

    def _cmd_reveal_labels(self, ids):
        """
        Reveal ground-truth labels for the given randomized agent ids.

        Re-revealing a previously revealed id is free. Ids that cannot be
        revealed due to budget exhaustion receive None as their value.

        Returns a dict keyed by agent id. Values are scores (int) if
        explanation_config is False, or {"score": int, "explanation": str}
        if explanation_config is True. A value of None means the id was
        denied due to budget exhaustion.
        """
        all_agent_ids = set(self._agent_to_real.keys())
        invalid = set(ids) - all_agent_ids
        if invalid:
            return self._error(
                f"The following agent ids are not valid: {sorted(invalid)}"
            )

        new_ids      = [i for i in ids if i not in self._revealed_agent_ids]
        rereveal_ids = [i for i in ids if i in self._revealed_agent_ids]

        # Apply budget to new reveals only
        budget = self._remaining_budget
        granted_new = new_ids[:budget]
        denied_new  = new_ids[budget:]

        self._remaining_budget -= len(granted_new)
        self._revealed_agent_ids.update(granted_new)

        result = {}

        for agent_id in list(granted_new) + list(rereveal_ids):
            real_id = self._agent_to_real[agent_id]
            row = self._grades_by_real_id[real_id]
            score = int(row["Score"])   # guaranteed non-null for all agent ids
            if self.explanation_config:
                expl_raw = row["Explanation"]
                result[agent_id] = {
                    "score":       score,
                    "explanation": expl_raw if (expl_raw is not None and not pd.isna(expl_raw)) else None,
                }
            else:
                result[agent_id] = score

        for agent_id in denied_new:
            result[agent_id] = None

        return result

    def _cmd_submit_predictions(self, predictions):
        """
        Accept final predictions, validate them, populate self.results,
        and return None to signal experiment completion.

        Parameters
        ----------
        predictions : dict[int, int]
            Mapping of randomized agent id to predicted integer score.

        Returns None (signals completion to the Facilitator).
        """
        if not isinstance(predictions, dict):
            return self._error(
                "predictions must be a dict mapping agent id to score."
            )

        all_agent_ids = set(self._agent_to_real.keys())
        submitted     = set(predictions.keys())
        missing       = all_agent_ids - submitted
        extra         = submitted - all_agent_ids

        if missing:
            return self._error(
                f"{len(missing)} agent id(s) missing from predictions: "
                f"{sorted(missing)[:20]}"
                f"{'...' if len(missing) > 20 else ''}"
            )
        if extra:
            return self._error(
                f"{len(extra)} unrecognized agent id(s) in predictions: "
                f"{sorted(extra)[:20]}"
                f"{'...' if len(extra) > 20 else ''}"
            )

        # Validate score types and ranges
        bad_type     = []
        out_of_range = []
        for agent_id, score in predictions.items():
            if not isinstance(score, int):
                bad_type.append(agent_id)
                continue
            if score < self._score_min or score > self._score_max:
                out_of_range.append((agent_id, score))

        if bad_type:
            return self._error(
                f"{len(bad_type)} prediction(s) have non-integer scores. "
                f"First few agent ids: {bad_type[:10]}"
            )
        if out_of_range:
            examples = [
                f"agent_id={a}: score {s} not in "
                f"[{self._score_min}, {self._score_max}]"
                for a, s in out_of_range[:5]
            ]
            return self._error(
                f"{len(out_of_range)} prediction(s) out of range. "
                f"Examples: {'; '.join(examples)}"
            )

        # Build results keyed by original (real) id — valid predictions
        self.results = {}
        for agent_id, predicted_score in predictions.items():
            real_id    = self._agent_to_real[agent_id]
            true_score = int(self._grades_by_real_id[real_id]["Score"])
            self.results[real_id] = {
                "predicted_score": predicted_score,
                "true_score":      true_score,
            }

        # Append sentinel records for null-score responses.
        # Both fields are None: these are excluded from all metric computations
        # but ensure self.results has an entry for every response in the task.
        for real_id in self._null_real_ids:
            self.results[real_id] = {
                "predicted_score": None,
                "true_score":      None,
            }

        # Print reveal usage summary
        used  = self._max_budget - self._remaining_budget
        total = self._max_budget
        n_ids = len(self._agent_to_real)
        print(
            f"  [Oracle] task={self.task_id} persona={self.persona_id} — "
            f"{used}/{total} reveals used "
            f"({used}/{n_ids} ids = {used / n_ids:.1%} of set)"
            + (f"  [{len(self._null_real_ids)} null-score response(s) excluded from grading]"
               if self._null_real_ids else "")
        )

        return None