"""The evaluator is checked exhaustively against known combinatorics, and against a naive version."""

import random
from collections import Counter
from itertools import combinations
from math import comb

import numpy as np
import pytest
from numba import njit, prange

from poker_env import CATEGORIES, cards, holdem, omaha, short_deck
from poker_env.evaluator import NO_LOW, evaluate_masks, high_value, low_value, straight_table

# high card, pair, two pair, trips, straight, flush, full house, quads, straight flush
FIVE = [1302540, 1098240, 123552, 54912, 10200, 5108, 3744, 624, 40]
SEVEN = [23294460, 58627800, 31433400, 6461620, 6180020, 4047644, 3473184, 224848, 41584]


@njit(parallel=True)
def count_categories(R, T, low, size):
    """Enumerate every 5- or 7-card hand; returns counts per strength."""
    out = np.zeros((52, 9), np.int64)
    for a in prange(low, 52):
        m = np.zeros(8, np.int64)
        m[1] = 1 << (13 * (a & 3) + (a >> 2))
        idx = np.zeros(8, np.int64)
        idx[1], depth = a, 2
        idx[2] = a
        while depth >= 2:
            idx[depth] += 1
            c = idx[depth]
            if c >= 52:
                depth -= 1
                continue
            m[depth] = m[depth - 1] | 1 << (13 * (c & 3) + (c >> 2))
            if depth == size:
                x = m[depth]
                v = evaluate_masks(x & 8191, x >> 13 & 8191, x >> 26 & 8191, x >> 39, R, T)
                out[a, v >> 20] += 1
            else:
                depth += 1
                idx[depth] = c
    return out


def counts(rules, size):
    low = 52 - rules.deck_size
    return count_categories(rules.compile(), straight_table(rules), low, size).sum(0).tolist()


def test_every_five_card_hand():
    assert counts(holdem(), 5) == FIVE


def test_every_seven_card_hand():
    assert sum(SEVEN) == comb(52, 7)
    assert counts(holdem(), 7) == SEVEN


def test_every_short_deck_five_card_hand():
    # Ranks of five distinct from nine: C(9,5) = 126, of which 6 are straights.
    flush = (126 - 6) * 4
    expected = {
        "high_card": 120 * (4**5 - 4), "pair": 9 * 6 * comb(8, 3) * 64,
        "two_pair": comb(9, 2) * 36 * 7 * 4, "trips": 9 * 4 * comb(8, 2) * 16,
        "straight": 6 * (4**5 - 4), "flush": flush, "full_house": 9 * 4 * 8 * 6,
        "quads": 9 * 8 * 4, "straight_flush": 24,
    }
    rules = short_deck()
    assert counts(rules, 5) == [expected[name] for name in rules.hand_order]


def test_number_of_distinct_strengths():
    rules = holdem()
    R, T = rules.compile(), straight_table(rules)
    seen = set()
    for ranks in combinations(range(13), 5):
        for suits in ((0, 0, 0, 0, 0), (0, 0, 0, 0, 1)):
            hand = np.array([r * 4 + s for r, s in zip(ranks, suits)])
            seen.add(high_value(hand[:2], hand[2:], R, T))
    for a in range(13):
        for b in range(13):
            if a != b:
                for hand in ([a] * 4 + [b], [a] * 3 + [b] * 2):
                    seen.add(value_of(hand, R, T))
                for c, d in combinations(set(range(13)) - {a, b}, 2):
                    seen.add(value_of([a, a, b, c, d], R, T))
                    seen.add(value_of([a, a, a, c, d], R, T))
                    seen.add(value_of([a, a, c, c, d], R, T))
                    seen.add(value_of([a, a, d, d, c], R, T))
    assert len(seen) == 7462


def value_of(ranks, R, T):
    used, hand = Counter(), []
    for i, r in enumerate(ranks):
        suit = used[r]
        used[r] += 1
        hand.append(r * 4 + suit)
    hand[-1] = hand[-1] // 4 * 4 + (3 if ranks[-1] not in ranks[:-1] else hand[-1] % 4)
    hand = np.array(hand)
    return high_value(hand[:2], hand[2:], R, T)


def naive_five(hand, rules):
    ranks = sorted((c // 4 for c in hand), reverse=True)
    groups = sorted(Counter(ranks).items(), key=lambda x: (-x[1], -x[0]))
    shape = tuple(n for _, n in groups)
    key = tuple(r for r, _ in groups)
    flush = len({c % 4 for c in hand}) == 1
    lowest = "23456789".index(rules.lowest_rank)
    straight = None
    if len(key) == 5:
        if ranks[0] - ranks[4] == 4:
            straight = ranks[0]
        elif rules.ace_plays_low and ranks == [12, lowest + 3, lowest + 2, lowest + 1, lowest]:
            straight = lowest + 3
    names = {(4, 1): "quads", (3, 2): "full_house", (3, 1, 1): "trips", (2, 2, 1): "two_pair",
             (2, 1, 1, 1): "pair", (1,) * 5: "high_card"}
    name = names[shape]
    if straight is not None:
        name, key = ("straight_flush" if flush else "straight"), (straight,)
    elif flush:
        name = "flush"
    return rules.hand_order.index(name), key


def naive_high(hole, board, rules):
    if rules.hole_cards_used:
        hands = (h + b for h in combinations(hole, 2) for b in combinations(board, 3))
    else:
        hands = combinations(hole + board, 5)
    return max(naive_five(h, rules) for h in hands)


def naive_low(hole, board, rules):
    if rules.hole_cards_used:
        hands = [h + b for h in combinations(hole, 2) for b in combinations(board, 3)]
    else:
        hands = list(combinations(hole + board, 5))
    best = None
    for h in hands:
        ranks = sorted(((c // 4 + 2) if c // 4 < 12 else 1 for c in h), reverse=True)
        if len(set(ranks)) == 5 and ranks[0] <= 8 and (best is None or ranks < best):
            best = ranks
    return best


def shuffled_order(seed):
    order = list(CATEGORIES)
    place = order.index
    rng = random.Random(seed)
    while True:
        rng.shuffle(order)
        weak, strong = sorted((place("straight"), place("flush")))
        if place("high_card") < weak and strong < place("straight_flush"):
            return tuple(order)


@pytest.mark.parametrize("rules", [
    holdem(), holdem(ace_plays_low=False), short_deck(),
    holdem(num_players=2, hole_cards=6), holdem(num_players=2, hole_cards=4, hi_lo=True),
    holdem(hand_order=shuffled_order(1)), holdem(hand_order=shuffled_order(2), hole_cards=6),
    omaha(hi_lo=True), omaha(hole_cards=5), omaha(hole_cards=6, hand_order=shuffled_order(3)),
])
def test_matches_naive_evaluator(rules):
    R, T = rules.compile(), straight_table(rules)
    rng = random.Random(0)
    previous = None
    for trial in range(400):
        # Few ranks or suits in most trials, so that rare hands come up often.
        deck = list(range(52 - rules.deck_size, 52))
        if trial % 3 == 1:
            deck = [c for c in deck if c % 4 < 2]
        elif trial % 3 == 2:
            keep = rng.sample(sorted({c // 4 for c in deck}), 6)
            deck = [c for c in deck if c // 4 in keep]
        drawn = tuple(rng.sample(deck, rules.hole_cards + 5))
        hole, board = drawn[: rules.hole_cards], drawn[rules.hole_cards :]
        fast = high_value(np.array(hole), np.array(board), R, T)
        slow = naive_high(hole, board, rules)
        if previous:
            assert (fast > previous[0]) == (slow > previous[1])
            assert (fast == previous[0]) == (slow == previous[1])
        previous = fast, slow
        if rules.hi_lo:
            low, expected = low_value(np.array(hole), np.array(board), R), naive_low(hole, board, rules)
            assert (low == NO_LOW) == (expected is None)
            if expected:
                assert low == sum(1 << (r - 1) for r in expected)


def test_wheel_is_the_lowest_straight():
    rules = holdem()
    R, T = rules.compile(), straight_table(rules)
    value = lambda text: high_value(np.array(cards(text)[:2]), np.array(cards(text)[2:]), R, T)
    assert value("KsKhKd2c3c") < value("As2h3d4c5c") < value("2h3d4c5c6s")
