"""Tabular Q-Learning agent for the Risk-Aware Decision Engine (Blackjack-v1)."""

from __future__ import annotations

import pickle
from collections import defaultdict
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

# State: (player_sum, dealer_showing_card, usable_ace)
State = Tuple[int, int, int]
# Actions in Blackjack-v1: 0 = Stick (Stop / Cap Exposure), 1 = Hit (Continue / Extend Exposure)
ACTION_STICK = 0
ACTION_HIT = 1


class TabularQLearningAgent:
    """Simple tabular Q-learning agent with decaying epsilon-greedy exploration.

    Interpreted in our Credit Line Expansion domain:
      - Action 0 (Stick): Cap credit exposure and secure the current expected outcome.
      - Action 1 (Hit):   Extend additional credit to pursue higher return under risk.
    """

    def __init__(
        self,
        n_actions: int = 2,
        learning_rate: float = 0.01,
        discount_factor: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.99997,
        seed: int = 42,
    ) -> None:
        self.n_actions = n_actions
        self.alpha = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)
        self.q_table: Dict[State, np.ndarray] = defaultdict(
            lambda: np.zeros(self.n_actions, dtype=np.float64)
        )

    def select_action(self, state: State, greedy: bool = False) -> int:
        """Select an action using epsilon-greedy (or purely greedy during evaluation)."""
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        q_values = self.q_table[state]
        # Tie-breaking deterministically toward Stick (conservative) during greedy eval
        if q_values[ACTION_HIT] > q_values[ACTION_STICK]:
            return ACTION_HIT
        return ACTION_STICK

    def update(
        self,
        state: State,
        action: int,
        reward: float,
        next_state: State,
        terminated: bool,
    ) -> float:
        """Perform one tabular Q-learning TD update and return the TD error."""
        current_q = self.q_table[state][action]
        future_q = 0.0 if terminated else float(np.max(self.q_table[next_state]))
        td_target = reward + self.gamma * future_q
        td_error = td_target - current_q
        self.q_table[state][action] = current_q + self.alpha * td_error
        return td_error

    def decay_epsilon(self) -> None:
        """Decay exploration rate after each episode."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def get_policy_snapshot(self) -> Dict[State, int]:
        """Return greedy action for every standard decision state (sums 12..21)."""
        snapshot: Dict[State, int] = {}
        for usable_ace in (0, 1):
            for player_sum in range(12, 22):
                for dealer_card in range(1, 11):
                    s = (player_sum, dealer_card, usable_ace)
                    snapshot[s] = self.select_action(s, greedy=True)
        return snapshot

    def save(self, path: Path) -> None:
        """Persist Q-table to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(dict(self.q_table), f)

    def load(self, path: Path) -> None:
        """Load a previously saved Q-table."""
        with path.open("rb") as f:
            raw = pickle.load(f)
        self.q_table = defaultdict(
            lambda: np.zeros(self.n_actions, dtype=np.float64), raw
        )
