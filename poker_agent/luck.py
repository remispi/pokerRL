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
from poker_env.evaluator import _bit, _mask, evaluate_masks, high_value, straight_table
from poker_env.rules import R_HOLE_USED

SAMPLES = 50_000  # boards tried when there are too many to try them all
# How many pots a jump is worth while betting continues, as later bets make the pot grow. Fitted on
# 40,000 heads-up hands between agents and bots, where they cut the hands needed by about 40%.
# Any fixed values are fair; good ones remove more luck. They must not be refitted on test results.
WEIGHTS = {"hole": 8.8, "flop": 3.4, "later": 2.2}


@njit(cache=True)
def _hand_masks(holes, board):
    hmasks = np.zeros(len(holes), np.int64)
    for p in range(len(holes)):
        m = np.int64(0)
        for c in holes[p]:
            m |= _bit(c)
        hmasks[p] = m
    bmask = np.int64(0)
    for c in board:
        bmask |= _bit(c)
    return hmasks, bmask


@njit(cache=True)
def _fast_share(hmasks, hero, rmask, R, T):
    mh = hmasks[hero] | rmask
    mine = evaluate_masks(_mask(mh, 0), _mask(mh, 1), _mask(mh, 2), _mask(mh, 3), R, T)
    ties = 1
    for p in range(len(hmasks)):
        if p != hero:
            mp = hmasks[p] | rmask
            v = evaluate_masks(_mask(mp, 0), _mask(mp, 1), _mask(mp, 2), _mask(mp, 3), R, T)
            if v > mine:
                return 0.0
            ties += v == mine
    return 1.0 / ties


@njit(cache=True)
def _slow_share(holes, hero, full, R, T):
    mine = high_value(holes[hero], full, R, T)
    ties = 1
    for p in range(len(holes)):
        if p != hero:
            v = high_value(holes[p], full, R, T)
            if v > mine:
                return 0.0
            ties += v == mine
    return 1.0 / ties


@njit(cache=True)
def _share_zero(holes, hero, board, R, T):
    if R[R_HOLE_USED] == 0:
        hmasks, bmask = _hand_masks(holes, board)
        return _fast_share(hmasks, hero, bmask, R, T)
    return _slow_share(holes, hero, board, R, T)


@njit(cache=True)
def _share_pairs(holes, hero, board, rest, R, T):
    """Exact share over all unordered 2-card runouts from ``rest``."""
    m = len(rest)
    known = len(board)
    total_pairs = m * (m - 1) // 2
    total = 0.0
    if R[R_HOLE_USED] == 0:
        hmasks, bmask = _hand_masks(holes, board)
        for i in range(m - 1):
            base = bmask | _bit(rest[i])
            for j in range(i + 1, m):
                total += _fast_share(hmasks, hero, base | _bit(rest[j]), R, T)
    else:
        full = np.zeros(known + 2, np.int64)
        full[:known] = board
        for i in range(m - 1):
            full[known] = rest[i]
            for j in range(i + 1, m):
                full[known + 1] = rest[j]
                total += _slow_share(holes, hero, full, R, T)
    return total / total_pairs


@njit(cache=True)
def _share(holes, hero, board, runouts, R, T):
    """Average share of the pot won by ``hero`` (a row of ``holes``) over the given runouts."""
    known = len(board)
    n = len(runouts)
    total = 0.0
    if R[R_HOLE_USED] == 0:
        hmasks, bmask = _hand_masks(holes, board)
        for r in range(n):
            rmask = bmask
            for c in runouts[r]:
                rmask |= _bit(c)
            total += _fast_share(hmasks, hero, rmask, R, T)
        return total / n
    full = np.zeros(known + runouts.shape[1], np.int64)
    full[:known] = board
    for r in range(n):
        full[known:] = runouts[r]
        total += _slow_share(holes, hero, full, R, T)
    return total / n


@njit(cache=True)
def _share_mc(holes, hero, board, rest, missing, seed, samples, R, T):
    """Monte Carlo share using partial Fisher-Yates draws without huge allocations."""
    m = len(rest)
    known = len(board)
    fast = R[R_HOLE_USED] == 0
    hmasks, bmask = _hand_masks(holes, board)
    pool = rest.copy()
    full = np.zeros(known + missing, np.int64)
    full[:known] = board
    x = seed | np.uint64(1)
    total = 0.0
    for _ in range(samples):
        for j in range(missing):
            x ^= x << np.uint64(13)
            x ^= x >> np.uint64(7)
            x ^= x << np.uint64(17)
            k = j + np.int64(x >> np.uint64(33)) % (m - j)
            tmp = pool[j]
            pool[j] = pool[k]
            pool[k] = tmp
        if fast:
            rmask = bmask
            for j in range(missing):
                rmask |= _bit(pool[j])
            total += _fast_share(hmasks, hero, rmask, R, T)
        else:
            for j in range(missing):
                full[known + j] = pool[j]
            total += _slow_share(holes, hero, full, R, T)
    return total / samples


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
        hero_idx = live.index(hero)
        if missing == 0:
            return float(np.mean([
                _share_zero(hands, hero_idx, np.array(b, dtype=np.int64), self._R, self._T)
                for b in shown
            ]))
        if missing == 2 and comb(len(rest), 2) <= SAMPLES:
            return float(np.mean([
                _share_pairs(hands, hero_idx, np.array(b, dtype=np.int64), rest, self._R, self._T)
                for b in shown
            ]))
        if comb(len(rest), missing) <= SAMPLES:
            runouts = np.array(list(combinations(rest.tolist(), missing)), np.int64)
            runouts = runouts.reshape(comb(len(rest), missing), missing)
            return float(np.mean([
                _share(hands, hero_idx, np.array(b, dtype=np.int64), runouts, self._R, self._T)
                for b in shown
            ]))
        return float(np.mean([
            _share_mc(hands, hero_idx, np.array(b, dtype=np.int64), rest, missing,
                      np.uint64(self._rng.integers(1, 2**63)), SAMPLES, self._R, self._T)
            for b in shown
        ]))

    def jumps(self, steps: list[dict], hero: int = 0) -> list[tuple[str, float]]:
        """(kind, chips) for each deal of the hand: how much better than average it was."""
        first = steps[0]
        dealt = [p for p, x in enumerate(first["status"]) if x != "out"]
        if hero not in dealt:
            return []
        holes = first["holes"]
        eq_cache: dict[tuple, float] = {}

        def eq(boards: list[str], live: list[int]) -> float:
            norm = tuple(b for b in boards if b)
            key = (norm, tuple(live))
            if key not in eq_cache:
                eq_cache[key] = self.equity(holes, hero, boards, live)
            return eq_cache[key]

        before = eq([], dealt)
        out = [("hole", first["pot"] * (before - 1 / len(dealt)))]
        seen: list[str] = []
        for s in steps:
            if len(s["boards"][0]) == len(seen[0] if seen else ""):
                continue
            live = [p for p, x in enumerate(s["status"]) if x in ("live", "all-in")]
            if hero in live and len(live) > 1:
                # The boards so far: several runs share the cards dealt before the all-in.
                earlier = (seen + seen[:1] * len(s["boards"]))[: len(s["boards"])]
                jump = eq(s["boards"], live) - eq(earlier, live)
                pot = s["pot"] + (sum(s["rewards"]) if s["done"] else 0)  # rewards add up to -rake
                kind = "all-in" if s["done"] else "later" if seen and seen[0] else "flop"
                out.append((kind, pot * jump))
            seen = s["boards"]
        return out

    def adjust(self, steps: list[dict], hero: int = 0) -> float:
        """The hand's result for ``hero`` in chips, with the luck of the cards taken out."""
        luck = sum(WEIGHTS.get(kind, 1.0) * chips for kind, chips in self.jumps(steps, hero))
        return steps[-1]["rewards"][hero] - luck
