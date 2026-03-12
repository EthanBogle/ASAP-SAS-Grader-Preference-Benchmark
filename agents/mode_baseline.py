"""
ModeBaselineAgent for automated essay scoring experiments.

Strategy
--------
1. Fetch all available response ids from the Oracle.
2. Fetch the remaining reveal budget.
3. Randomly select min(budget, n_ids) ids and reveal their labels.
4. Build predictions:
   - Revealed ids  → their true label.
   - Unrevealed ids → the mode of the revealed labels.
     Ties are broken by choosing the smallest score value.
     If somehow no labels were revealed (budget == 0), falls back to
     the midpoint of the score range.
5. Submit predictions.

State machine (each __call__ corresponds to one agent turn):
    INIT         → send get_ids
    GET_BUDGET   → send get_remaining_budget       (has ids)
    REVEAL       → send reveal_labels              (has ids + budget)
    SUBMIT       → send submit_predictions         (has revealed labels)

Created by Ethan with assistance from Claude (Anthropic), March 2026.
"""

import random
from collections import Counter


class ModeBaselineAgent:
    """
    Baseline agent that reveals as many labels as the budget allows
    (chosen uniformly at random), then predicts:
      - the true label  for every revealed response, and
      - the modal label for every unrevealed response.

    Parameters
    ----------
    seed : int or None
        Seed for the random id shuffle. None → non-deterministic.
    """

    # Internal states
    _INIT       = "INIT"
    _GET_BUDGET = "GET_BUDGET"
    _REVEAL     = "REVEAL"
    _SUBMIT     = "SUBMIT"

    def __init__(self, seed=None):
        self._seed  = seed
        self._rng   = random.Random(seed)
        self._state = self._INIT

        # Populated as the conversation progresses
        self._all_ids      = None   # list[int] — all randomized response ids
        self._budget       = None   # int       — reveal budget
        self._ids_to_reveal = None  # list[int] — randomly chosen ids
        self._revealed     = None   # dict[int, int | dict] — oracle response

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def __call__(self, message):
        """
        Receive a message from the Oracle (via the Facilitator) and return
        the next command.

        The very first call always receives ``None`` (experiment start signal).
        """
        if self._state == self._INIT:
            return self._handle_init(message)
        elif self._state == self._GET_BUDGET:
            return self._handle_get_budget(message)
        elif self._state == self._REVEAL:
            return self._handle_reveal(message)
        elif self._state == self._SUBMIT:
            # Should not be called after submit (oracle returns None → loop ends)
            raise RuntimeError("Agent called after experiment should have ended.")
        else:
            raise RuntimeError(f"Unknown state: {self._state!r}")

    # ------------------------------------------------------------------
    # State handlers
    # ------------------------------------------------------------------

    def _handle_init(self, message):
        """State INIT: first call, message is None. Request all ids."""
        assert message is None, f"Expected None on first call, got {message!r}"
        self._state = self._GET_BUDGET
        return ["get_ids", [], {}]

    def _handle_get_budget(self, message):
        """State GET_BUDGET: received list of ids. Request reveal budget."""
        self._all_ids = message
        self._state = self._REVEAL
        return ["get_remaining_budget", [], {}]

    def _handle_reveal(self, message):
        """State REVEAL: received budget. Reveal as many random ids as possible."""
        self._budget = message

        # Randomly shuffle and pick up to budget-many ids
        shuffled = list(self._all_ids)
        self._rng.shuffle(shuffled)
        self._ids_to_reveal = shuffled[: self._budget]

        self._state = self._SUBMIT
        return ["reveal_labels", [self._ids_to_reveal], {}]

    def _handle_submit(self, message):
        """State SUBMIT: received revealed labels. Build and submit predictions."""
        self._revealed = message  # dict[int, int | dict | None]

        # Extract score from each revealed entry (handle both explanation modes)
        revealed_scores = {}
        for agent_id, value in self._revealed.items():
            if value is None:
                # Budget was exhausted mid-batch; treat as unrevealed
                continue
            if isinstance(value, dict):
                revealed_scores[agent_id] = value["score"]
            else:
                revealed_scores[agent_id] = int(value)

        # Compute modal score among revealed labels
        fallback_score = self._compute_mode(revealed_scores)

        # Build full prediction dict for every id
        predictions = {}
        for agent_id in self._all_ids:
            if agent_id in revealed_scores:
                predictions[agent_id] = revealed_scores[agent_id]
            else:
                predictions[agent_id] = fallback_score

        return ["submit_predictions", [predictions], {}]

    # Override __call__ to also route SUBMIT state correctly
    def __call__(self, message):  # noqa: F811  (intentional redefinition)
        if self._state == self._INIT:
            return self._handle_init(message)
        elif self._state == self._GET_BUDGET:
            return self._handle_get_budget(message)
        elif self._state == self._REVEAL:
            return self._handle_reveal(message)
        elif self._state == self._SUBMIT:
            return self._handle_submit(message)
        else:
            raise RuntimeError(f"Unknown state: {self._state!r}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _compute_mode(self, revealed_scores):
        """
        Return the modal score from *revealed_scores*.

        Ties are broken by returning the smallest score value.
        If revealed_scores is empty, returns 0 as a last-resort fallback
        (the caller should warn in that case).
        """
        if not revealed_scores:
            # No labels revealed; cannot compute mode.
            # Caller should ideally handle this, but we return 0 as a safe default.
            import warnings
            warnings.warn(
                "ModeBaselineAgent: no labels were revealed (budget == 0?). "
                "Predicting 0 for all responses.",
                RuntimeWarning,
            )
            return 0

        counts = Counter(revealed_scores.values())
        # max by count, tie-broken by smallest score
        mode_score = min(counts, key=lambda s: (-counts[s], s))
        return mode_score