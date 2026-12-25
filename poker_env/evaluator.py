"""Hand evaluation with suit bitmasks. Higher value = better hand; equal value = exact tie.

value = strength of the category << 20 | up to five 4-bit kicker ranks
"""

from functools import lru_cache

import numpy as np
from numba import njit

from .rules import R_CAT_RANK, R_HOLE, R_HOLE_USED, R_STD_ORDER

NO_LOW = 999


def _build():
    high = np.zeros(8192, np.int64)  # highest set rank
    top5 = np.zeros(8192, np.int64)  # five highest ranks packed into 20 bits
    count = np.zeros(8192, np.int64)
    for mask in range(1, 8192):
        ranks = [r for r in range(12, -1, -1) if mask >> r & 1]
        high[mask], count[mask] = ranks[0], len(ranks)
        for i, r in enumerate(ranks[:5]):
            top5[mask] |= r << (16 - 4 * i)
    low = np.full(256, NO_LOW, np.int64)  # five lowest of A-2-..-8 (ace = bit 0); smaller wins
    for mask in range(256):
        ranks = [r for r in range(8) if mask >> r & 1]
        if len(ranks) >= 5:
            low[mask] = sum(1 << r for r in ranks[:5])
    return high, top5, count, low


HIGH, TOP5, COUNT, LOW = _build()


def straight_table(rules) -> np.ndarray:
    """Top rank of the best straight in each rank mask, -1 for none."""
    # Building it takes milliseconds and every Table needs one, so build each kind only once.
    return _straight_table(rules.deck_size, rules.ace_plays_low).copy()


@lru_cache
def _straight_table(deck_size: int, ace_plays_low: bool) -> np.ndarray:
    table = np.full(8192, -1, np.int64)
    lowest = 13 - deck_size // 4
    wheel = 1 << 12 | 0b1111 << lowest
    masks = [(0b11111 << r, r + 4) for r in range(8, lowest - 1, -1)]
    if ace_plays_low:
        masks.append((wheel, lowest + 3))
    for mask in range(8192):
        for need, top in masks:
            if mask & need == need:
                table[mask] = top
                break
    return table


@njit(cache=True, inline="always")
def evaluate_masks(a, b, c, d, R, straights):
    """Best five-card hand from any number of cards, given one 13-bit rank mask per suit."""
    ranks = a | b | c | d
    pairs = (a & b) | (c & d) | ((a | b) & (c | d))
    std = R[R_STD_ORDER]
    best = -1

    suit = 0
    if COUNT[a] >= 5:
        suit = a
    elif COUNT[b] >= 5:
        suit = b
    elif COUNT[c] >= 5:
        suit = c
    elif COUNT[d] >= 5:
        suit = d
    flush = -1
    if suit:
        flush = TOP5[suit]
        sf = straights[suit]
        if COUNT[ranks] + COUNT[pairs] >= 10:  # two suits can only flush with 10+ cards
            for other in (a, b, c, d):
                if COUNT[other] >= 5:
                    flush = max(flush, TOP5[other])
                    sf = max(sf, straights[other])
        if sf >= 0:
            best = R[R_CAT_RANK + 8] << 20 | sf << 16
            if std:
                return best

    if pairs:
        trips = (a & b & (c | d)) | (c & d & (a | b))
        if trips:
            quads = a & b & c & d
            if quads:
                q = HIGH[quads]
                v = R[R_CAT_RANK + 7] << 20 | q << 16 | HIGH[ranks & ~(1 << q)] << 12
                if std:
                    return v
                best = max(best, v)
            t = HIGH[trips]
            rest = pairs & ~(1 << t)
            if rest:
                v = R[R_CAT_RANK + 6] << 20 | t << 16 | HIGH[rest] << 12
                if std:
                    return v
                best = max(best, v)
            kickers = TOP5[ranks & ~(1 << t)] >> 12
            best = max(best, R[R_CAT_RANK + 3] << 20 | t << 16 | kickers << 8)
            if std and flush < 0:
                if straights[ranks] >= 0:
                    return R[R_CAT_RANK + 4] << 20 | straights[ranks] << 16
                return best
        if std and flush >= 0:
            return R[R_CAT_RANK + 5] << 20 | flush
        p = HIGH[pairs]
        rest = pairs & ~(1 << p)
        if rest:
            q = HIGH[rest]
            kicker = HIGH[ranks & ~(1 << p) & ~(1 << q)]
            best = max(best, R[R_CAT_RANK + 2] << 20 | p << 16 | q << 12 | kicker << 8)
        kickers = TOP5[ranks & ~(1 << p)] >> 8
        best = max(best, R[R_CAT_RANK + 1] << 20 | p << 16 | kickers << 4)
    elif std and flush >= 0:
        return R[R_CAT_RANK + 5] << 20 | flush

    if flush >= 0:
        best = max(best, R[R_CAT_RANK + 5] << 20 | flush)
    top = straights[ranks]
    if top >= 0:
        best = max(best, R[R_CAT_RANK + 4] << 20 | top << 16)
    return max(best, R[R_CAT_RANK] << 20 | TOP5[ranks])


@njit(cache=True, inline="always")
def _mask(packed, suit):
    return (packed >> (13 * suit)) & 8191


@njit(cache=True, inline="always")
def _bit(card):
    return 1 << (13 * (card & 3) + (card >> 2))


@njit(cache=True)
def high_value(hole, board, R, straights):
    """``hole`` and ``board`` are card arrays; respects the exactly-two (Omaha) rule."""
    if R[R_HOLE_USED] == 0:
        m = 0
        for c in hole:
            m |= _bit(c)
        for c in board:
            m |= _bit(c)
        return evaluate_masks(_mask(m, 0), _mask(m, 1), _mask(m, 2), _mask(m, 3), R, straights)
    best = -1
    nh, nb = len(hole), len(board)
    for x in range(nb - 2):
        for y in range(x + 1, nb - 1):
            for z in range(y + 1, nb):
                b = _bit(board[x]) | _bit(board[y]) | _bit(board[z])
                for i in range(nh - 1):
                    for j in range(i + 1, nh):
                        m = b | _bit(hole[i]) | _bit(hole[j])
                        best = max(best, evaluate_masks(
                            _mask(m, 0), _mask(m, 1), _mask(m, 2), _mask(m, 3), R, straights))
    return best


@njit(cache=True, inline="always")
def _low_bit(card):
    r = card >> 2
    if r == 12:
        return 1
    return 1 << (r + 1) if r <= 6 else 0


@njit(cache=True)
def low_value(hole, board, R):
    """Eight-or-better low: smaller is better, ``NO_LOW`` if none."""
    if R[R_HOLE_USED] == 0:
        m = 0
        for c in hole:
            m |= _low_bit(c)
        for c in board:
            m |= _low_bit(c)
        return LOW[m]
    best = NO_LOW
    nh, nb = len(hole), len(board)
    for x in range(nb - 2):
        for y in range(x + 1, nb - 1):
            for z in range(y + 1, nb):
                b = _low_bit(board[x]) | _low_bit(board[y]) | _low_bit(board[z])
                if COUNT[b] < 3:
                    continue
                for i in range(nh - 1):
                    for j in range(i + 1, nh):
                        best = min(best, LOW[b | _low_bit(hole[i]) | _low_bit(hole[j])])
    return best
