"""
BoWDynamicRevealAgent for automated essay scoring experiments.

Strategy
--------
Uses TF-IDF bag-of-words features with uncertainty-sampling active learning
to select which labels to reveal each round.

The TF-IDF vectorizer is fit on the full corpus of essay texts upfront
(unsupervised, no labels required), producing a fixed feature matrix.
After a random seed reveal, each subsequent batch selects the unrevealed
responses whose current KNN neighborhood in TF-IDF cosine space has the
highest label disagreement (margin uncertainty).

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

State machine
-------------
    INIT            -> send get_ids
    GET_TEXTS       -> send get_essay_texts          (has ids)
    GET_SCORE_RANGE -> send get_score_range           (has texts + TF-IDF fit)
    GET_BUDGET      -> send get_remaining_budget      (has score range)
    INIT_REVEAL     -> send reveal_labels seed batch  (has budget)
    LOOP_REVEAL     -> send reveal_labels OR submit_predictions
                       (loops until rounds or budget exhausted)

Requires: scikit-learn, numpy

Created by Ethan with assistance from Claude (Anthropic), March 2026.
"""

import random
import warnings

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class BoWDynamicRevealAgent:
    """
    Active-learning agent using TF-IDF features and uncertainty-sampled reveal.

    Fits a TF-IDF vectorizer on the full corpus upfront, then iteratively
    reveals labels for the most uncertain unrevealed responses (highest KNN
    margin uncertainty in TF-IDF cosine space) until rounds or budget are
    exhausted.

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
    """

    _INIT            = "INIT"
    _GET_TEXTS       = "GET_TEXTS"
    _GET_SCORE_RANGE = "GET_SCORE_RANGE"
    _GET_BUDGET      = "GET_BUDGET"
    _INIT_REVEAL     = "INIT_REVEAL"
    _LOOP_REVEAL     = "LOOP_REVEAL"

    def __init__(self, k=5, n_rounds=5, seed=None):
        self._k        = k
        self._n_rounds = n_rounds
        self._rng      = random.Random(seed)
        self._state    = self._INIT

        self._all_ids          = None   # list[int]
        self._id_to_text       = None   # dict[int, str]
        self._score_min        = None
        self._score_max        = None
        self._remaining_budget = None   # tracked locally
        self._batch_size       = None   # derived from budget // n_rounds
        self._rounds_remaining = None   # counts down from n_rounds

        # Populated after TF-IDF fitting.
        self._id_to_vec       = None    # dict[int, np.ndarray] — L2-normalised dense
        self._revealed_scores = {}      # dict[int, int] — accumulated across rounds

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
        self._state = self._GET_TEXTS
        return ["get_ids", [], {}]

    def _handle_get_texts(self, message):
        self._all_ids = list(message)
        self._state = self._GET_SCORE_RANGE
        return ["get_essay_texts", [], {}]

    def _handle_get_score_range(self, message):
        df = message
        self._id_to_text = dict(zip(df["Id"].tolist(), df["EssayText"].tolist()))
        # Fit TF-IDF on the full corpus upfront — no labels needed.
        self._fit_tfidf()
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
                "BoWDynamicRevealAgent: budget is 0. Predicting midpoint for all.",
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

    def _fit_tfidf(self):
        """
        Fit TF-IDF on the full corpus and store L2-normalised dense vectors.

        Normalising upfront means cosine similarity reduces to a dot product
        during uncertainty sampling and prediction, matching the approach
        used in the embedding KNN agents.
        """
        print("[BoWDynamicRevealAgent] Fitting TF-IDF on full corpus...")
        all_texts = [self._id_to_text[rid] for rid in self._all_ids]

        vectorizer = TfidfVectorizer(
            sublinear_tf=True,
            min_df=1,
            analyzer="word",
            stop_words="english",
        )
        X = vectorizer.fit_transform(all_texts)  # sparse, shape (N, vocab)

        # L2-normalise each row so cosine similarity = dot product.
        norms = np.asarray(X.multiply(X).sum(axis=1)).flatten() ** 0.5
        norms[norms == 0] = 1.0  # avoid divide-by-zero for empty texts
        # Convert to dense for fast dot-product operations later.
        X_dense = X.toarray()
        X_dense = X_dense / norms[:, np.newaxis]

        self._id_to_vec = {
            rid: X_dense[i] for i, rid in enumerate(self._all_ids)
        }

    def _ingest_reveal(self, revealed_raw):
        """
        Merge a reveal result into self._revealed_scores.
        Counts newly granted reveals to update local budget tracking.
        """
        newly_revealed = 0
        for agent_id, value in revealed_raw.items():
            if value is None:
                continue  # denied due to budget exhaustion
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
        Select the next batch by margin uncertainty sampling in TF-IDF space.

        Returns min(batch_size, remaining_budget) ids, or all remaining
        budget on the final round to absorb any integer remainder.
        """
        unrevealed = self._all_unrevealed()
        if not unrevealed:
            return []

        # Final round: spend all remaining budget.
        if self._rounds_remaining == 1:
            n_to_reveal = self._remaining_budget
        else:
            n_to_reveal = min(self._batch_size, self._remaining_budget)

        if not self._revealed_scores:
            self._rng.shuffle(unrevealed)
            return unrevealed[:n_to_reveal]

        revealed_ids    = list(self._revealed_scores.keys())
        revealed_vecs   = np.array([self._id_to_vec[rid] for rid in revealed_ids])
        revealed_labels = np.array([self._revealed_scores[rid] for rid in revealed_ids])

        k_eff = min(self._k, len(revealed_ids))

        uncertainties = []
        for rid in unrevealed:
            margin = self._margin_uncertainty(
                self._id_to_vec[rid], revealed_vecs, revealed_labels, k_eff
            )
            uncertainties.append((rid, margin))

        # Sort descending by uncertainty; pre-shuffle for random tie-breaking.
        self._rng.shuffle(uncertainties)
        uncertainties.sort(key=lambda x: -x[1])

        return [rid for rid, _ in uncertainties[:n_to_reveal]]

    @staticmethod
    def _margin_uncertainty(query_vec, revealed_vecs, revealed_labels, k_eff):
        """
        Margin uncertainty = 1 - (plurality_votes / k_eff).
        Returns 1.0 if k_eff == 0 (maximally uncertain).
        """
        if k_eff == 0:
            return 1.0

        sims     = revealed_vecs @ query_vec          # dot product of L2-normed vecs
        top_idx  = np.argsort(sims)[-k_eff:]
        top_lbls = revealed_labels[top_idx]

        counts   = {}
        for lbl in top_lbls:
            counts[int(lbl)] = counts.get(int(lbl), 0) + 1
        plurality = max(counts.values())
        return 1.0 - (plurality / k_eff)

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def _submit_predictions(self):
        """
        Build final predictions and return the submit command.

        Revealed ids get their true label. Unrevealed ids are predicted via
        similarity-weighted KNN vote over the revealed set in TF-IDF space.
        """
        if not self._revealed_scores:
            warnings.warn(
                "BoWDynamicRevealAgent: no labels revealed. "
                "Predicting midpoint for all responses.",
                RuntimeWarning,
            )
            midpoint = (self._score_min + self._score_max) // 2
            return ["submit_predictions", [{rid: midpoint for rid in self._all_ids}], {}]

        revealed_ids    = list(self._revealed_scores.keys())
        revealed_vecs   = np.array([self._id_to_vec[rid] for rid in revealed_ids])
        revealed_labels = np.array([self._revealed_scores[rid] for rid in revealed_ids])

        k_eff = min(self._k, len(revealed_ids))

        predictions = {}
        for rid in self._all_ids:
            if rid in self._revealed_scores:
                predictions[rid] = self._revealed_scores[rid]
                continue

            sims     = revealed_vecs @ self._id_to_vec[rid]
            top_idx  = np.argsort(sims)[-k_eff:]
            top_lbls = revealed_labels[top_idx]
            top_sims = sims[top_idx]

            score_weights: dict[int, float] = {}
            for label, weight in zip(top_lbls, top_sims):
                score_weights[int(label)] = score_weights.get(int(label), 0.0) + float(weight)

            best = min(score_weights, key=lambda s: (-score_weights[s], s))
            predictions[rid] = best

        return ["submit_predictions", [predictions], {}]