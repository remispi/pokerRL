"""Simple opponents to measure progress against. They only use what their seat may see."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from poker_env.engine import ALL_IN, BOARD, BOARD_LEN, HOLE, LIVE, STATUS
from poker_env.evaluator import _bit, _mask, evaluate_masks, high_value
from poker_env.rules import MAX_HOLE, R_BOARD_AFTER, R_DECK_LOW, R_HOLE, R_HOLE_USED, R_PLAYERS, R_STREETS


class RandomBot:
    """Any legal action, with equal chances."""

    def act(self, env, out, rng):
        return np.where(out.seat >= 0, (rng.random(out.mask.shape) * out.mask).argmax(1), 1)


class CallBot:
    """Never folds, never raises."""

    def act(self, env, out, rng):
        return np.ones(len(out.seat), dtype=np.int64)


class ShoveBot:
    """Always bets the maximum."""

    def act(self, env, out, rng):
        return np.where(out.mask[:, -1], out.mask.shape[1] - 1, 1)


@njit(cache=True, parallel=True)
def equity(S, R, T, seat, seeds, samples, out):
    """Chance that each acting seat's hand beats random hands, by simulation (first board only)."""
    n, h = R[R_PLAYERS], R[R_HOLE]
    width = R[R_BOARD_AFTER + R[R_STREETS] - 1]
    for i in prange(len(S)):
        me = seat[i]
        if me < 0:
            out[i] = 0
            continue
        s = S[i]
        x = seeds[i] | np.uint64(1)
        opponents = 0
        for p in range(n):
            opponents += p != me and (s[STATUS + p] == LIVE or s[STATUS + p] == ALL_IN)
        known = np.int64(0)
        fast = R[R_HOLE_USED] == 0
        hole_mask = np.int64(0)
        board_mask = np.int64(0)
        hole = s[HOLE + me * MAX_HOLE : HOLE + me * MAX_HOLE + h]
        board = np.zeros(width, np.int64)
        other = np.zeros(h, np.int64)
        shown = s[BOARD_LEN]
        for c in hole:
            known |= np.int64(1) << c
            hole_mask |= _bit(c)
        for k in range(shown):
            board[k] = s[BOARD + k]
            known |= np.int64(1) << board[k]
            board_mask |= _bit(board[k])
        total = 0.0
        for _ in range(samples):
            used = known
            bmask = board_mask
            omask = np.int64(0)
            mine = 0
            best = -1
            ties = 0
            for k in range(shown - width, opponents * h):  # the board first, then the hands
                while True:
                    x ^= x << np.uint64(13)
                    x ^= x >> np.uint64(7)
                    x ^= x << np.uint64(17)
                    c = R[R_DECK_LOW] + np.int64(x >> np.uint64(33)) % (52 - R[R_DECK_LOW])
                    if not used >> c & 1:
                        break
                used |= np.int64(1) << c
                if k < 0:
                    if fast:
                        bmask |= _bit(c)
                    else:
                        board[width + k] = c
                    continue
                if fast:
                    omask |= _bit(c)
                else:
                    other[k % h] = c
                if k % h == h - 1:
                    if fast:
                        m = bmask | omask
                        v = evaluate_masks(_mask(m, 0), _mask(m, 1), _mask(m, 2), _mask(m, 3), R, T)
                        omask = np.int64(0)
                    else:
                        v = high_value(other, board, R, T)
                    if v > best:
                        best, ties = v, 1
                    elif v == best:
                        ties += 1
            if fast:
                m = bmask | hole_mask
                mine = evaluate_masks(_mask(m, 0), _mask(m, 1), _mask(m, 2), _mask(m, 3), R, T)
            else:
                mine = high_value(hole, board, R, T)
            if mine > best:
                total += 1
            elif mine == best:
                total += 1 / (ties + 1)
        out[i] = total / samples


class EquityBot:
    """Sensible but readable: bets good hands, calls at the right price, bluffs now and then."""

    samples = 60

    def act(self, env, out, rng):
        n = len(out.seat)
        seeds = rng.integers(1, 2**63, n).astype(np.uint64)
        win = np.zeros(n)
        equity(env._S, env._R, env._T, out.seat, seeds, self.samples, win)
        scalars = out.obs[:, env.layout["scalars"]]
        price, free = scalars[:, 4], scalars[:, 1] == 0
        rivals = np.maximum(scalars[:, 5] - 1, 1)
        fair = 1 / (rivals + 1)  # the average hand's share
        edge = (win - fair) / (1 - fair)
        # Big bets mean stronger hands than random ones: ask for more than the bare price.
        action = np.where(free, 1, np.where(win > price + 0.04 + 0.2 * price, 1, 0))
        bet = (edge > 0.5) | (free & ((edge > 0.15) | (rng.random(n) < 0.1)))
        sizes = out.mask[:, 2:]
        biggest = sizes.shape[1] - 1
        # Second smallest legal raise normally, the largest with a near-certain winner.
        order = np.cumsum(sizes, 1)
        usual = (order == np.minimum(2, order[:, -1:])).argmax(1)
        size = np.where(edge > 0.85, biggest, usual)
        action = np.where(bet & sizes.any(1), 2 + size, action)
        return np.where(out.seat >= 0, action, 1)


BOTS = {"random": RandomBot(), "caller": CallBot(), "shover": ShoveBot(), "equity": EquityBot()}
TITLES = {"random": "random", "caller": "calling", "shover": "all-in", "equity": "equity"}
