"""
KNNUpfrontRevealAgent for automated essay scoring experiments.

Strategy
--------
Uses sentence-transformer embeddings (all-MiniLM-L6-v2) with cosine-
similarity K-Nearest Neighbors. Reveals the full budget upfront (random
selection), then for each unrevealed response predicts by weighted vote
among its k nearest revealed neighbors (weights = cosine similarity).

If fewer than k responses are revealed, k is reduced to the number of
revealed responses. If no responses are revealed (budget == 0), falls back
to the score range midpoint.

State machine:
    INIT            -> send get_task
    GET_IDS         -> send get_ids                  (has task_id)
    GET_TEXTS       -> send get_essay_texts          (has ids)
    GET_SCORE_RANGE -> send get_score_range          (has texts)
    GET_BUDGET      -> send get_remaining_budget     (has score range)
    REVEAL          -> send reveal_labels            (has budget)
    SUBMIT          -> send submit_predictions       (has revealed labels)

Requires: sentence-transformers, numpy

Created by Ethan with assistance from Claude (Anthropic), March 2026.
"""

import random
import warnings

import numpy as np
from sentence_transformers import SentenceTransformer


class KNNUpfrontRevealAgent:
    """
    Agent using sentence-transformer embeddings and weighted cosine KNN.

    Reveals the full budget in a single upfront call (random selection),
    embeds all responses with all-MiniLM-L6-v2, and predicts unrevealed
    responses via weighted KNN over the revealed subset.

    Parameters
    ----------
    k : int
        Number of neighbors for KNN prediction. Automatically clamped to
        the number of revealed responses if fewer than k labels are available.
    seed : int or None
        Random seed for id shuffle. None -> non-deterministic.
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
    _REVEAL          = "REVEAL"
    _SUBMIT          = "SUBMIT"

    def __init__(self, k=5, seed=None, model_name="all-MiniLM-L6-v2", model=None,
                 embedding_cache=None):
        self._k     = k
        self._rng   = random.Random(seed)
        self._state = self._INIT

        self._task_id       = None
        self._all_ids       = None
        self._id_to_text    = None
        self._score_min     = None
        self._score_max     = None
        self._budget        = None
        self._ids_to_reveal = None

        # Shared cache: dict[task_id, dict[text, np.ndarray]].
        # Scoped by task_id so lookups only hash texts within the current task,
        # and cross-task key collisions are impossible by construction.
        self._embedding_cache = embedding_cache if embedding_cache is not None else {}

        if model is not None:
            self._model = model
        else:
            print(f"[KNNUpfrontRevealAgent] Loading sentence-transformer: {model_name}")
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
        elif self._state == self._REVEAL:
            return self._handle_reveal(message)
        elif self._state == self._SUBMIT:
            return self._handle_submit(message)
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
        self._state = self._GET_BUDGET
        return ["get_score_range", [], {}]

    def _handle_get_budget(self, message):
        self._score_min, self._score_max = message
        self._state = self._REVEAL
        return ["get_remaining_budget", [], {}]

    def _handle_reveal(self, message):
        self._budget = message
        shuffled = list(self._all_ids)
        self._rng.shuffle(shuffled)
        self._ids_to_reveal = shuffled[: self._budget]
        self._state = self._SUBMIT
        return ["reveal_labels", [self._ids_to_reveal], {}]

    def _handle_submit(self, message):
        revealed_raw = message
        revealed_scores = {}
        for agent_id, value in revealed_raw.items():
            if value is None:
                continue
            if isinstance(value, dict):
                revealed_scores[agent_id] = int(value["score"])
            else:
                revealed_scores[agent_id] = int(value)

        predictions = self._predict(revealed_scores)
        return ["submit_predictions", [predictions], {}]

    # ------------------------------------------------------------------
    # Prediction logic
    # ------------------------------------------------------------------

    def _predict(self, revealed_scores):
        """
        Embed all responses (via task-scoped cache) and predict via weighted
        cosine KNN. Revealed responses receive their true label directly.
        """
        if not revealed_scores:
            warnings.warn(
                "KNNUpfrontRevealAgent: no labels revealed (budget == 0?). "
                "Predicting score range midpoint for all responses.",
                RuntimeWarning,
            )
            midpoint = (self._score_min + self._score_max) // 2
            return {rid: midpoint for rid in self._all_ids}

        task_cache = self._embedding_cache[self._task_id]
        all_texts  = [self._id_to_text[rid] for rid in self._all_ids]

        missing = [t for t in all_texts if t not in task_cache]
        if missing:
            print(
                f"[KNNUpfrontRevealAgent] task={self._task_id}: "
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

        id_to_emb = {rid: task_cache[self._id_to_text[rid]] for rid in self._all_ids}

        revealed_ids    = list(revealed_scores.keys())
        revealed_embs   = np.array([id_to_emb[rid] for rid in revealed_ids])
        revealed_labels = np.array([revealed_scores[rid] for rid in revealed_ids])
        k_eff           = min(self._k, len(revealed_ids))

        predictions = {}
        for rid in self._all_ids:
            if rid in revealed_scores:
                predictions[rid] = revealed_scores[rid]
                continue

            sims         = revealed_embs @ id_to_emb[rid]
            top_k_idx    = np.argsort(sims)[-k_eff:]
            top_k_labels = revealed_labels[top_k_idx]
            top_k_sims   = sims[top_k_idx]

            score_weights: dict[int, float] = {}
            for label, weight in zip(top_k_labels, top_k_sims):
                score_weights[int(label)] = score_weights.get(int(label), 0.0) + float(weight)

            best_score = min(score_weights, key=lambda s: (-score_weights[s], s))
            predictions[rid] = best_score

        return predictions