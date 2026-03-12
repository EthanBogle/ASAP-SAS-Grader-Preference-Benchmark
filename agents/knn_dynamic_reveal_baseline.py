"""
KNNDynamicRevealAgent for automated essay scoring experiments.

Strategy
--------
Uses sentence-transformer embeddings (all-MiniLM-L6-v2) with uncertainty-
sampling active learning to select which labels to reveal each round.

After an initial random seed reveal, each subsequent batch selects the
unrevealed responses whose current KNN neighborhood has the highest label
disagreement (margin uncertainty). This targets the decision boundary rather
than sampling uniformly, making better use of a limited budget.

Uncertainty measure
-------------------
For each unrevealed response, we compute the margin over its k nearest
already-revealed neighbors:

    margin(x) = 1 - (votes_for_plurality_class / k_available)

where k_available = min(k, n_revealed). Higher margin -> higher uncertainty.

Budget tracking
---------------
Budget is retrieved once via get_remaining_budget at the start and then
tracked locally. Batch size is derived as budget // n_rounds once budget
is known. The final round spends all remaining budget to absorb any
integer remainder. Denials (None values in reveal results) are detected
and used to correct any local tracking discrepancy.

State machine:
    INIT            -> send get_task
    GET_IDS         -> send get_ids                    (has task_id)
    GET_TEXTS       -> send get_essay_texts            (has ids)
    GET_SCORE_RANGE -> send get_score_range            (has texts + embeddings)
    GET_BUDGET      -> send get_remaining_budget       (has score range)
    INIT_REVEAL     -> send reveal_labels seed batch   (has budget)
    LOOP_REVEAL     -> send reveal_labels OR submit_predictions
                       (loops until rounds or budget exhausted)

Requires: sentence-transformers, numpy

Created by Ethan with assistance from Claude (Anthropic), March 2026.
"""

import random
import warnings

import numpy as np
from sentence_transformers import SentenceTransformer


class KNNDynamicRevealAgent:
    """
    Active-learning agent using uncertainty-sampled batched reveal.

    Embeds all responses upfront, then iteratively reveals labels for the
    most uncertain (highest KNN margin uncertainty) unrevealed responses
    until rounds or budget are exhausted.

    Parameters
    ----------
    k : int
        Number of neighbors for uncertainty estimation and final prediction.
        Automatically clamped to n_revealed when necessary.
    n_rounds : int
        Number of reveal rounds. Batch size = budget // n_rounds; remainder
        is absorbed into the final round. Round 1 is a random seed reveal;
        rounds 2..n use uncertainty sampling.
    seed : int or None
        Random seed for the initial seed-reveal shuffle and tie-breaking.
        None -> non-deterministic.
    model_name : str
        Sentence-transformer model to use. Defaults to all-MiniLM-L6-v2.
    model : SentenceTransformer or None
        Pre-loaded model instance. If provided, model_name is ignored.
        Pass a shared instance to avoid reloading weights across trials.
    embedding_cache : dict[int, dict[str, np.ndarray]] or None
        Shared cache mapping task_id -> {essay_text -> embedding vector}.
        Pass the same dict across all trials and agents to ensure embeddings
        are encoded at most once per unique (task, text) pair.
        If None, a private per-instance cache is created (no cross-trial reuse).
    """

    _INIT            = "INIT"
    _GET_IDS         = "GET_IDS"
    _GET_TEXTS       = "GET_TEXTS"
    _GET_SCORE_RANGE = "GET_SCORE_RANGE"
    _GET_BUDGET      = "GET_BUDGET"
    _INIT_REVEAL     = "INIT_REVEAL"
    _LOOP_REVEAL     = "LOOP_REVEAL"

    def __init__(self, k=5, n_rounds=5, seed=None, model_name="all-MiniLM-L6-v2",
                 model=None, embedding_cache=None):
        self._k        = k
        self._n_rounds = n_rounds
        self._rng      = random.Random(seed)
        self._state    = self._INIT

        self._task_id          = None
        self._all_ids          = None
        self._id_to_text       = None
        self._score_min        = None
        self._score_max        = None
        self._remaining_budget = None
        self._batch_size       = None
        self._rounds_remaining = None

        self._id_to_emb       = None   # dict[int, np.ndarray] — built per trial
        self._revealed_scores = {}     # dict[int, int] — accumulated across rounds

        # Shared cache: dict[task_id, dict[text, np.ndarray]].
        # Scoped by task_id so lookups only hash texts within the current task,
        # and cross-task key collisions are impossible by construction.
        self._embedding_cache = embedding_cache if embedding_cache is not None else {}

        if model is not None:
            self._model = model
        else:
            print(f"[KNNDynamicRevealAgent] Loading sentence-transformer: {model_name}")
            self._model = SentenceTransformer(model_name)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def __call__(self, message):
        if self._state == self._INIT:
            return self._handle_init(message)
        elif self._state == self._GET_IDS:
            return self._handle_get_ids(message)
        elif self._state == self._GET_TEXTS:
            return self._handle_get_texts(message)
        elif self._state == self._GET_SCORE_RANGE:
            return self._handle_get_score_range(message)
        elif self._state == self._GET_BUDGET:
            return self._handle_get_budget(message)
        elif self._state == self._INIT_REVEAL:
            return self._handle_init_reveal(message)
        elif self._state == self._LOOP_REVEAL:
            return self._handle_loop_reveal(message)
        else:
            raise RuntimeError(f"Unknown state: {self._state!r}")

    # ------------------------------------------------------------------
    # State handlers
    # ------------------------------------------------------------------

    def _handle_init(self, message):
        assert message is None, f"Expected None on first call, got {message!r}"
        self._state = self._GET_IDS
        return ["get_task", [], {}]

    def _handle_get_ids(self, message):
        self._task_id = int(message)
        if self._task_id not in self._embedding_cache:
            self._embedding_cache[self._task_id] = {}
        self._state = self._GET_TEXTS
        return ["get_ids", [], {}]

    def _handle_get_texts(self, message):
        self._all_ids = list(message)
        self._state = self._GET_SCORE_RANGE
        return ["get_essay_texts", [], {}]

    def _handle_get_score_range(self, message):
        df = message
        self._id_to_text = dict(zip(df["Id"].tolist(), df["EssayText"].tolist()))
        # Embed all responses now — one-time cost before any reveals.
        self._embed_all()
        self._state = self._GET_BUDGET
        return ["get_score_range", [], {}]

    def _handle_get_budget(self, message):
        self._score_min, self._score_max = message
        self._state = self._INIT_REVEAL
        return ["get_remaining_budget", [], {}]

    def _handle_init_reveal(self, message):
        """INIT_REVEAL: received budget. Derive batch_size, send seed batch."""
        self._remaining_budget = message

        if self._remaining_budget == 0:
            warnings.warn(
                "KNNDynamicRevealAgent: budget is 0. Predicting midpoint for all.",
                RuntimeWarning,
            )
            self._state = self._LOOP_REVEAL
            return self._submit_predictions()

        n_rounds_eff           = max(1, self._n_rounds)
        self._batch_size       = max(1, self._remaining_budget // n_rounds_eff)
        self._rounds_remaining = n_rounds_eff

        batch = self._select_seed_batch()
        self._state = self._LOOP_REVEAL
        return ["reveal_labels", [batch], {}]

    def _handle_loop_reveal(self, message):
        """
        LOOP_REVEAL: received a reveal result dict.
        Ingest labels, decrement round counter, then either reveal the next
        uncertainty-sampled batch or submit if rounds/budget are exhausted.
        """
        if isinstance(message, dict):
            self._ingest_reveal(message)
            self._rounds_remaining -= 1

        if self._remaining_budget <= 0 or self._rounds_remaining <= 0 or not self._all_unrevealed():
            return self._submit_predictions()

        batch = self._select_uncertainty_batch()
        if not batch:
            return self._submit_predictions()

        return ["reveal_labels", [batch], {}]

    # ------------------------------------------------------------------
    # Core helpers
    # ------------------------------------------------------------------

    def _embed_all(self):
        """
        Populate self._id_to_emb for all responses, using the task-scoped
        cache to skip texts that have already been encoded in a previous trial.
        """
        task_cache = self._embedding_cache[self._task_id]
        all_texts  = [self._id_to_text[rid] for rid in self._all_ids]

        missing = [t for t in all_texts if t not in task_cache]
        if missing:
            print(
                f"[KNNDynamicRevealAgent] task={self._task_id}: "
                f"encoding {len(missing)} new response(s)..."
            )
            new_embs = self._model.encode(
                missing,
                convert_to_numpy=True,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            for text, emb in zip(missing, new_embs):
                task_cache[text] = emb

        self._id_to_emb = {
            rid: task_cache[self._id_to_text[rid]]
            for rid in self._all_ids
        }

    def _ingest_reveal(self, revealed_raw):
        """
        Merge a reveal result into self._revealed_scores.
        Counts newly granted reveals to update local budget tracking.
        """
        newly_revealed = 0
        for agent_id, value in revealed_raw.items():
            if value is None:
                continue
            if agent_id not in self._revealed_scores:
                newly_revealed += 1
            if isinstance(value, dict):
                self._revealed_scores[agent_id] = int(value["score"])
            else:
                self._revealed_scores[agent_id] = int(value)
        self._remaining_budget -= newly_revealed

    def _all_unrevealed(self):
        """Return list of ids that have not yet been revealed."""
        return [rid for rid in self._all_ids if rid not in self._revealed_scores]

    def _select_seed_batch(self):
        """Select the initial seed batch at random."""
        n = min(self._batch_size, self._remaining_budget)
        shuffled = list(self._all_ids)
        self._rng.shuffle(shuffled)
        return shuffled[:n]

    def _select_uncertainty_batch(self):
        """
        Select the next batch by margin uncertainty sampling.
        The final round spends all remaining budget to absorb any remainder.
        """
        unrevealed = self._all_unrevealed()
        if not unrevealed:
            return []

        n_to_reveal = (self._remaining_budget if self._rounds_remaining == 1
                       else min(self._batch_size, self._remaining_budget))

        if not self._revealed_scores:
            self._rng.shuffle(unrevealed)
            return unrevealed[:n_to_reveal]

        revealed_ids    = list(self._revealed_scores.keys())
        revealed_embs   = np.array([self._id_to_emb[rid] for rid in revealed_ids])
        revealed_labels = np.array([self._revealed_scores[rid] for rid in revealed_ids])
        k_eff           = min(self._k, len(revealed_ids))

        uncertainties = []
        for rid in unrevealed:
            margin = self._margin_uncertainty(
                self._id_to_emb[rid], revealed_embs, revealed_labels, k_eff
            )
            uncertainties.append((rid, margin))

        self._rng.shuffle(uncertainties)  # pre-shuffle for random tie-breaking
        uncertainties.sort(key=lambda x: -x[1])
        return [rid for rid, _ in uncertainties[:n_to_reveal]]

    @staticmethod
    def _margin_uncertainty(query_emb, revealed_embs, revealed_labels, k_eff):
        """margin = 1 - (plurality_votes / k_eff). Returns 1.0 if k_eff == 0."""
        if k_eff == 0:
            return 1.0
        sims     = revealed_embs @ query_emb
        top_idx  = np.argsort(sims)[-k_eff:]
        top_lbls = revealed_labels[top_idx]
        counts   = {}
        for lbl in top_lbls:
            counts[int(lbl)] = counts.get(int(lbl), 0) + 1
        return 1.0 - (max(counts.values()) / k_eff)

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def _submit_predictions(self):
        """Weighted cosine KNN prediction for all unrevealed responses."""
        if not self._revealed_scores:
            warnings.warn(
                "KNNDynamicRevealAgent: no labels revealed. "
                "Predicting midpoint for all responses.",
                RuntimeWarning,
            )
            midpoint = (self._score_min + self._score_max) // 2
            return ["submit_predictions", [{rid: midpoint for rid in self._all_ids}], {}]

        revealed_ids    = list(self._revealed_scores.keys())
        revealed_embs   = np.array([self._id_to_emb[rid] for rid in revealed_ids])
        revealed_labels = np.array([self._revealed_scores[rid] for rid in revealed_ids])
        k_eff           = min(self._k, len(revealed_ids))

        predictions = {}
        for rid in self._all_ids:
            if rid in self._revealed_scores:
                predictions[rid] = self._revealed_scores[rid]
                continue

            sims     = revealed_embs @ self._id_to_emb[rid]
            top_idx  = np.argsort(sims)[-k_eff:]
            top_lbls = revealed_labels[top_idx]
            top_sims = sims[top_idx]

            score_weights: dict[int, float] = {}
            for label, weight in zip(top_lbls, top_sims):
                score_weights[int(label)] = score_weights.get(int(label), 0.0) + float(weight)

            best = min(score_weights, key=lambda s: (-score_weights[s], s))
            predictions[rid] = best

        return ["submit_predictions", [predictions], {}]