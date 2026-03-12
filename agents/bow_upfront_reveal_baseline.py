"""
BoWUpfrontRevealAgent for automated essay scoring experiments.

Strategy
--------
Uses a TF-IDF bag-of-words representation with a K-Nearest Neighbors
classifier. Reveals the full budget upfront (random selection), trains
KNN on the revealed labels, and predicts all unrevealed responses.

If fewer than k responses are revealed, k is reduced to the number of
revealed responses. If no responses are revealed (budget == 0), falls back
to the mode of the score range midpoint.

State machine:
    INIT            → send get_ids
    GET_TEXTS       → send get_essay_texts          (has ids)
    GET_SCORE_RANGE → send get_score_range           (has texts)
    GET_BUDGET      → send get_remaining_budget      (has score range)
    REVEAL          → send reveal_labels             (has budget)
    SUBMIT          → send submit_predictions        (has revealed labels)

Requires: scikit-learn

Created by Ethan with assistance from Claude (Anthropic), March 2026.
"""

import random
import warnings
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier


class BoWUpfrontRevealAgent:
    """
    Baseline agent using TF-IDF features and KNN classification.

    Reveals as many labels as the budget allows (randomly selected),
    fits a TF-IDF + KNN model on the revealed subset, and predicts the
    remaining responses.

    Parameters
    ----------
    k : int
        Number of neighbors for KNN. Automatically clamped to the number
        of revealed responses if fewer than k labels are available.
    seed : int or None
        Random seed for id shuffle. None → non-deterministic.
    """

    _INIT            = "INIT"
    _GET_TEXTS       = "GET_TEXTS"
    _GET_SCORE_RANGE = "GET_SCORE_RANGE"
    _GET_BUDGET      = "GET_BUDGET"
    _REVEAL          = "REVEAL"
    _SUBMIT          = "SUBMIT"

    def __init__(self, k=5, seed=None):
        self._k    = k
        self._rng  = random.Random(seed)
        self._state = self._INIT

        self._all_ids      = None   # list[int]
        self._id_to_text   = None   # dict[int, str]
        self._score_min    = None   # int
        self._score_max    = None   # int
        self._budget       = None   # int
        self._ids_to_reveal = None  # list[int]

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def __call__(self, message):
        if self._state == self._INIT:
            return self._handle_init(message)
        elif self._state == self._GET_TEXTS:
            return self._handle_get_texts(message)
        elif self._state == self._GET_SCORE_RANGE:
            return self._handle_get_score_range(message)
        elif self._state == self._GET_BUDGET:
            return self._handle_get_budget(message)
        elif self._state == self._REVEAL:
            return self._handle_reveal(message)
        elif self._state == self._SUBMIT:
            raise RuntimeError("Agent called after experiment should have ended.")
        else:
            raise RuntimeError(f"Unknown state: {self._state!r}")

    # ------------------------------------------------------------------
    # State handlers
    # ------------------------------------------------------------------

    def _handle_init(self, message):
        """INIT: first call (message is None). Request all ids."""
        assert message is None, f"Expected None on first call, got {message!r}"
        self._state = self._GET_TEXTS
        return ["get_ids", [], {}]

    def _handle_get_texts(self, message):
        """GET_TEXTS: received list of ids. Request essay texts."""
        self._all_ids = list(message)
        self._state = self._GET_SCORE_RANGE
        return ["get_essay_texts", [], {}]

    def _handle_get_score_range(self, message):
        """GET_SCORE_RANGE: received essay texts DataFrame. Request score range."""
        df = message
        self._id_to_text = dict(zip(df["Id"].tolist(), df["EssayText"].tolist()))
        self._state = self._GET_BUDGET
        return ["get_score_range", [], {}]

    def _handle_get_budget(self, message):
        """GET_BUDGET: received score range. Request remaining budget."""
        self._score_min, self._score_max = message
        self._state = self._REVEAL
        return ["get_remaining_budget", [], {}]

    def _handle_reveal(self, message):
        """REVEAL: received budget. Reveal as many random ids as possible."""
        self._budget = message

        shuffled = list(self._all_ids)
        self._rng.shuffle(shuffled)
        self._ids_to_reveal = shuffled[: self._budget]

        self._state = self._SUBMIT
        return ["reveal_labels", [self._ids_to_reveal], {}]

    def _handle_submit(self, message):
        """SUBMIT: received revealed labels. Fit TF-IDF+KNN and submit predictions."""
        revealed_raw = message  # dict[int, int | dict | None]

        # Extract scores (handle both explanation_config modes)
        revealed_scores = {}
        for agent_id, value in revealed_raw.items():
            if value is None:
                continue  # budget exhausted for this id
            if isinstance(value, dict):
                revealed_scores[agent_id] = int(value["score"])
            else:
                revealed_scores[agent_id] = int(value)

        predictions = self._predict(revealed_scores)
        self._state = self._SUBMIT  # terminal; will raise if called again
        return ["submit_predictions", [predictions], {}]

    # Override __call__ to route SUBMIT correctly (avoids duplicate dispatch).
    def __call__(self, message):  # noqa: F811
        if self._state == self._INIT:
            return self._handle_init(message)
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
    # Prediction logic
    # ------------------------------------------------------------------

    def _predict(self, revealed_scores):
        """
        Build a TF-IDF + KNN model from revealed labels and predict all ids.

        Parameters
        ----------
        revealed_scores : dict[int, int]
            Mapping of agent id → true score for revealed responses.

        Returns
        -------
        dict[int, int]
            Predicted scores for every agent id.
        """
        # If no labels were revealed, fall back to midpoint of score range.
        if not revealed_scores:
            warnings.warn(
                "BoWUpfrontRevealAgent: no labels revealed (budget == 0?). "
                "Predicting score range midpoint for all responses.",
                RuntimeWarning,
            )
            midpoint = (self._score_min + self._score_max) // 2
            return {rid: midpoint for rid in self._all_ids}

        revealed_ids = list(revealed_scores.keys())
        unrevealed_ids = [rid for rid in self._all_ids if rid not in revealed_scores]

        train_texts  = [self._id_to_text[rid] for rid in revealed_ids]
        train_labels = [revealed_scores[rid]   for rid in revealed_ids]

        # Clamp k to the number of training examples.
        k_eff = min(self._k, len(train_texts))

        vectorizer = TfidfVectorizer(
            sublinear_tf=True,
            min_df=1,
            analyzer="word",
            stop_words="english",
        )
        X_train = vectorizer.fit_transform(train_texts)

        clf = KNeighborsClassifier(
            n_neighbors=k_eff,
            metric="cosine",
            algorithm="brute",
        )
        clf.fit(X_train, train_labels)

        predictions = {}

        # Revealed ids: use true label directly.
        for rid, score in revealed_scores.items():
            predictions[rid] = score

        # Unrevealed ids: predict with KNN.
        if unrevealed_ids:
            test_texts = [self._id_to_text[rid] for rid in unrevealed_ids]
            X_test     = vectorizer.transform(test_texts)
            preds      = clf.predict(X_test)
            for rid, pred in zip(unrevealed_ids, preds):
                predictions[rid] = int(pred)

        return predictions