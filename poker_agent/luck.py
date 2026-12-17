"""Take card luck out of a result without favouring anyone.

Whenever cards are dealt, the player's chance of winning the hand jumps. On average it jumps by
exactly zero, whatever anyone's strategy is. So subtracting (jump x chips at stake) from the result
removes luck but cannot shift the long-run average. This is the idea behind AIVAT, with a simple
estimate of what each jump is worth. When the betting is over, what remains is the usual all-in
adjustment: the pot is shared by the chances of winning it.
"""

from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np
from numba import njit

from poker_env import Rules
from poker_env.cards import cards
from poker_env.evaluator import high_value, straight_table

SAMPLES = 50_000  # boards tried when there are too many to try them all
# How many pots a jump is worth while betting continues, as later bets make the pot grow. Fitted on
# 40,000 heads-up hands between agents and bots, where they cut the hands needed by about 40%.
# Any fixed values are fair; good ones remove more luck. They must not be refitted on test results.
WEIGHTS = {"hole": 8.8, "flop": 3.4, "later": 2.2}


@njit(cache=True)
def _share(holes, hero, board, runouts, R, T):
    """Average share of the pot won by ``hero`` (a row of ``holes``) over the given runouts."""
    known = len(board)
    full = np.zeros(known + runouts.shape[1], np.int64)
    full[:known] = board
    total = 0.0
    for r in range(len(runouts)):
        full[known:] = runouts[r]
        mine = high_value(holes[hero], full, R, T)
        ties = 1
        for p in range(len(holes)):
            if p != hero:
                v = high_value(holes[p], full, R, T)
                if v > mine:
                    ties = 0
                    break
                ties += v == mine
        if ties:
            total += 1 / ties
    return total / len(runouts)


class Luck:
    """Scores finished hands, given as the list of steps that the UI replays."""

    def __init__(self, rules: Rules, seed=None):
        self.rules = rules
        self._R, self._T = rules.compile(), straight_table(rules)
        self._width = sum(rules.board_cards)
        self._deck = range(52 - rules.deck_size, 52)
        self._rng = np.random.default_rng(seed)

    def equity(self, holes: list[str], hero: int, boards: list[str], live: list[int]) -> float:
        """Share of the pot ``hero`` wins on average if all ``live`` seats see every card.

        Cards held by folded players count as gone: the dealer cannot deal them."""
        if hero not in live:
            return 0.0
        hands = np.array([cards(holes[p]) for p in live], dtype=np.int64)
        shown = [cards(b) for b in boards] or [[]]
        gone = {c for h in holes for c in cards(h)} | {c for b in shown for c in b}
        rest = np.array([c for c in self._deck if c not in gone], dtype=np.int64)
        missing = self._width - len(shown[0])
        if comb(len(rest), missing) <= SAMPLES:
            runouts = np.array(list(combinations(rest.tolist(), missing)), np.int64)
            runouts = runouts.reshape(comb(len(rest), missing), missing)
        else:
            order = np.argpartition(self._rng.random((SAMPLES, len(rest))), missing, axis=1)
            runouts = rest[order[:, :missing]]
        return float(np.mean([_share(hands, live.index(hero), np.array(b, dtype=np.int64), runouts,
                                     self._R, self._T) for b in shown]))

    def jumps(self, steps: list[dict], hero: int = 0) -> list[tuple[str, float]]:
        """(kind, chips) for each deal of the hand: how much better than average it was."""
        first = steps[0]
        dealt = [p for p, x in enumerate(first["status"]) if x != "out"]
        if hero not in dealt:
            return []
        holes = first["holes"]
        before = self.equity(holes, hero, [], dealt)
        out = [("hole", first["pot"] * (before - 1 / len(dealt)))]
        seen: list[str] = []
        for s in steps:
            if len(s["boards"][0]) == len(seen[0] if seen else ""):
                continue
            live = [p for p, x in enumerate(s["status"]) if x in ("live", "all-in")]
            if hero in live and len(live) > 1:
                # The boards so far: several runs share the cards dealt before the all-in.
                earlier = (seen + seen[:1] * len(s["boards"]))[: len(s["boards"])]
                jump = self.equity(holes, hero, s["boards"], live) - self.equity(holes, hero, earlier, live)
                pot = s["pot"] + (sum(s["rewards"]) if s["done"] else 0)  # rewards add up to -rake
                kind = "all-in" if s["done"] else "later" if seen and seen[0] else "flop"
                out.append((kind, pot * jump))
            seen = s["boards"]
        return out

    def adjust(self, steps: list[dict], hero: int = 0) -> float:
        """The hand's result for ``hero`` in chips, with the luck of the cards taken out."""
        luck = sum(WEIGHTS.get(kind, 1.0) * chips for kind, chips in self.jumps(steps, hero))
        return steps[-1]["rewards"][hero] - luck
