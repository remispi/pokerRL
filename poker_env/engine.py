"""Compiled game logic for one table.

A table is a flat int32 row, so copying a row clones the whole game. Every function takes the row
``s``, the compiled rules ``R`` and the straight lookup table ``T``. The row contains hidden cards:
agents must only ever see what ``observe.py`` produces.
"""

import numpy as np
from numba import njit

from .evaluator import NO_LOW, high_value, low_value
from .rules import *  # noqa: F403  (R_* slots and limits)
from .rules import MAX_BOARDS, MAX_HOLE, MAX_PLAYERS

P = MAX_PLAYERS

# Scalars
(
    DONE, STREET, BUTTON, TO_ACT, CUR_BET, MIN_INC, FULL_BET, NUM_BETS, POT, DEAD, NUM_IN,
    NUM_BOARDS, BOARD_LEN, AGGRESSOR, HIST_LEN, HAND_ID, RAKE, PREFLOP_ANTES,
) = range(18)
# Per seat
(
    STACK, START, BET, TOTAL, STATUS, ACTED, LEVEL, REWARD, WON,
) = (20 + P * i for i in range(9))
HOLE = 20 + P * 9
BOARD = HOLE + P * MAX_HOLE
DECK = BOARD + MAX_BOARDS * 5
HIST = DECK + 52  # ring buffer of (seat, street, kind, amount)

LIVE, FOLDED, ALL_IN, OUT = range(4)
FOLD, CALL, RAISE = range(3)  # CALL is a check when there is nothing to call


def row_size(rules) -> int:
    return HIST + 4 * rules.history_size


# ---- random numbers: splitmix64, one independent state per table ----

@njit(cache=True, error_model="numpy", inline="always")
def rand64(rng, i):
    rng[i] += np.uint64(0x9E3779B97F4A7C15)
    z = rng[i]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit(cache=True, error_model="numpy", inline="always")
def rand_below(rng, i, n):
    """Exactly uniform in [0, n): Lemire's method, rejecting the biased sliver."""
    reject = (4294967296 - n) % n
    while True:
        m = np.int64(rand64(rng, i) >> np.uint64(32)) * n
        if (m & 4294967295) >= reject:
            return m >> 32


@njit(cache=True, error_model="numpy")
def shuffle(s, R, rng, i):
    """Partial Fisher-Yates: only the cards that can be dealt this hand."""
    size = 52 - R[R_DECK_LOW]
    runs = max(R[R_BOARDS], R[R_RUNS])
    need = R[R_PLAYERS] * R[R_HOLE] + runs * R[R_BOARD_AFTER + R[R_STREETS] - 1]
    for k in range(min(need, size - 1)):
        j = k + rand_below(rng, i, size - k)
        s[DECK + k], s[DECK + j] = s[DECK + j], s[DECK + k]


@njit(cache=True, error_model="numpy")
def init_deck(s, R):
    for k in range(52 - R[R_DECK_LOW]):
        s[DECK + k] = R[R_DECK_LOW] + k


# ---- helpers ----

@njit(cache=True, error_model="numpy", inline="always")
def next_in(s, R, p):
    """Next seat after p that was dealt in."""
    while True:
        p += 1
        if p >= R[R_PLAYERS]:
            p = 0
        if s[STATUS + p] != OUT:
            return p


@njit(cache=True, error_model="numpy", inline="always")
def pay(s, p, amount, live):
    a = min(amount, s[STACK + p])
    s[STACK + p] -= a
    s[TOTAL + p] += a
    s[POT] += a
    if live:
        s[BET + p] += a
    if s[STACK + p] == 0 and s[STATUS + p] == LIVE:
        s[STATUS + p] = ALL_IN


@njit(cache=True, error_model="numpy", inline="always")
def pay_dead(s, p, amount):
    """Single-payer ante: belongs to the main pot and need not be matched by anyone."""
    a = min(amount, s[STACK + p])
    s[STACK + p] -= a
    s[DEAD] += a
    s[POT] += a
    if s[STACK + p] == 0:
        s[STATUS + p] = ALL_IN


@njit(cache=True, error_model="numpy")
def count_live(s, R):
    n = 0
    for p in range(R[R_PLAYERS]):
        n += s[STATUS + p] == LIVE
    return n


@njit(cache=True, error_model="numpy")
def call_target(s, R, p, live):
    """Street total p must reach. The last player with chips only has to match the others' bets."""
    if live > 1:
        return s[CUR_BET]
    top = 0
    for q in range(R[R_PLAYERS]):
        if q != p and (s[STATUS + q] == LIVE or s[STATUS + q] == ALL_IN):
            top = max(top, s[BET + q])
    return min(top, s[CUR_BET])


@njit(cache=True, error_model="numpy")
def find_next(s, R, p):
    """First seat from p onwards that still has a decision on this street, or -1."""
    live = count_live(s, R)
    if live == 0:
        return -1
    for _ in range(R[R_PLAYERS]):
        if p >= R[R_PLAYERS]:
            p = 0
        if s[STATUS + p] == LIVE:
            if live == 1:
                return p if s[BET + p] < call_target(s, R, p, 1) else -1
            if not s[ACTED + p] or s[BET + p] < s[CUR_BET]:
                return p
        p += 1
    return -1


@njit(cache=True, error_model="numpy")
def deal_board(s, R, upto):
    base = R[R_PLAYERS] * R[R_HOLE]
    width = R[R_BOARD_AFTER + R[R_STREETS] - 1]
    for b in range(s[NUM_BOARDS]):
        for k in range(s[BOARD_LEN], upto):
            s[BOARD + 5 * b + k] = s[DECK + base + width * b + k]
    s[BOARD_LEN] = upto


# ---- hand flow ----

@njit(cache=True, error_model="numpy")
def start_hand(s, R, T):
    """Start a hand from the current stacks, button and deck. False if fewer than two can play."""
    n = R[R_PLAYERS]
    in_hand = 0
    for p in range(n):
        in_hand += s[STACK + p] > 0
    if in_hand < 2:
        return False
    for k in range(DONE, HAND_ID):
        if k != BUTTON:
            s[k] = 0
    s[HAND_ID] += 1
    s[RAKE] = 0
    s[AGGRESSOR] = -1
    s[NUM_IN] = in_hand
    s[NUM_BOARDS] = R[R_BOARDS]
    for p in range(P):
        s[STATUS + p] = LIVE if p < n and s[STACK + p] > 0 else OUT
        s[START + p] = s[STACK + p]
        s[BET + p] = s[TOTAL + p] = s[ACTED + p] = s[LEVEL + p] = 0
        s[REWARD + p] = s[WON + p] = 0
    for k in range(HOLE, DECK):
        s[k] = -1
    button = s[BUTTON]
    if s[STATUS + button] == OUT:
        button = s[BUTTON] = next_in(s, R, button)

    h = R[R_HOLE]
    p = button
    for k in range(in_hand):
        p = next_in(s, R, p)
        for c in range(h):
            s[HOLE + p * MAX_HOLE + c] = s[DECK + k * h + c]

    ante = R[R_ANTE]
    if ante and R[R_ANTE_TYPE] == 0:
        for p in range(n):
            if s[STATUS + p] != OUT:
                pay(s, p, ante, False)
    if ante and R[R_ANTE_TYPE] == 2 and R[R_ANTE_FIRST]:
        pay_dead(s, button, ante)

    first = button
    if R[R_START_STREET] == 0:
        if R[R_BB]:
            sb = button if in_hand == 2 else next_in(s, R, button)
            bb = next_in(s, R, sb)
            if ante and R[R_ANTE_TYPE] == 1 and R[R_ANTE_FIRST]:
                pay_dead(s, bb, ante)
            pay(s, sb, R[R_SB], True)
            pay(s, bb, R[R_BB], True)
            if ante and R[R_ANTE_TYPE] == 1 and not R[R_ANTE_FIRST]:
                pay_dead(s, bb, ante)
            s[CUR_BET] = R[R_BB]
            first = bb
            for k in range(min(R[R_NUM_STRADDLES], in_hand - 2)):
                q = next_in(s, R, first)
                amount = R[R_STRADDLES + k]
                if s[STACK + q] < amount:  # straddles are optional: too short means no straddle
                    break
                pay(s, q, amount, True)
                s[CUR_BET] = amount
                first = q
        if R[R_BUTTON_BLIND] and (in_hand > 2 or R[R_BB] == 0):
            blind = R[R_BUTTON_BLIND]
            if R[R_BB] == 0 or s[STACK + button] >= blind:
                pay(s, button, blind, True)
                s[CUR_BET] = blind
                first = button
    if ante and R[R_ANTE_TYPE] == 2 and not R[R_ANTE_FIRST]:
        pay_dead(s, button, ante)

    street = R[R_START_STREET]
    s[STREET] = street
    s[MIN_INC] = max(s[CUR_BET], R[R_MIN_BET])
    s[FULL_BET] = s[CUR_BET]
    s[NUM_BETS] = s[CUR_BET] > 0
    for p in range(n):
        if s[STATUS + p] != OUT:
            s[PREFLOP_ANTES] += s[START + p] - s[STACK + p] - s[BET + p]
    deal_board(s, R, R[R_BOARD_AFTER + street])
    q = find_next(s, R, first + 1)
    s[TO_ACT] = q
    if q < 0 or count_live(s, R) == 0:
        close_street(s, R, T)
    return True


@njit(cache=True, error_model="numpy")
def close_street(s, R, T):
    last = R[R_STREETS] - 1
    live = count_live(s, R)
    if live <= 1 or s[STREET] >= last:
        full = R[R_BOARD_AFTER + last]
        if s[BOARD_LEN] < full and R[R_RUNS] > 1:  # betting closed early: run it N times
            s[NUM_BOARDS] = R[R_RUNS]
            for b in range(1, R[R_RUNS]):
                for k in range(s[BOARD_LEN]):
                    s[BOARD + 5 * b + k] = s[BOARD + k]
        deal_board(s, R, full)
        finish(s, R, T)
        return
    s[STREET] += 1
    s[CUR_BET] = s[NUM_BETS] = s[FULL_BET] = 0
    s[MIN_INC] = R[R_MIN_BET]
    s[AGGRESSOR] = -1
    for p in range(R[R_PLAYERS]):
        s[BET + p] = s[ACTED + p] = s[LEVEL + p] = 0
    deal_board(s, R, R[R_BOARD_AFTER + s[STREET]])
    s[TO_ACT] = find_next(s, R, s[BUTTON] + 1)


@njit(cache=True, error_model="numpy")
def legal(s, R):
    """(to_call, min_raise_to, max_raise_to); the raise bounds are 0 when raising is not allowed.

    Folding is legal when to_call > 0. Raise amounts are street totals ("raise to"). The only legal
    raise below the normal minimum is all-in, in which case both bounds equal the all-in amount.
    """
    p = s[TO_ACT]
    live = count_live(s, R)
    bet, stack, cur = np.int64(s[BET + p]), np.int64(s[STACK + p]), np.int64(s[CUR_BET])
    to_call = min(call_target(s, R, p, live) - bet, stack)
    if to_call < 0:
        to_call = 0
    allin = bet + stack
    if live < 2 or allin <= cur:
        return to_call, 0, 0
    callable_ = False  # raising is pointless unless an opponent has chips left to call it with
    for q in range(R[R_PLAYERS]):
        if q != p and s[STATUS + q] == LIVE and s[BET + q] + s[STACK + q] > cur:
            callable_ = True
    if not callable_:
        return to_call, 0, 0
    if R[R_MAX_BETS] and s[NUM_BETS] >= R[R_MAX_BETS]:
        remaining = 0
        for q in range(R[R_PLAYERS]):
            remaining += s[STATUS + q] == LIVE or s[STATUS + q] == ALL_IN
        if not (R[R_UNCAP_HU] and remaining == 2):
            return to_call, 0, 0
    fixed = R[R_BETTING] == 2
    inc = R[R_LIMITS + s[STREET]] if fixed else np.int64(s[MIN_INC])
    if s[ACTED + p] and (cur - s[LEVEL + p]) * 100 < R[R_REOPEN] * inc:
        return to_call, 0, 0
    if fixed:
        to = min(s[FULL_BET] + inc, allin)
        return to_call, to, to
    lo = min(cur + inc, allin)
    hi = allin
    if R[R_BETTING] == 1:
        pot = np.int64(s[POT])
        if s[STREET] == 0 and not R[R_PL_ANTES]:
            pot -= s[PREFLOP_ANTES]
        hi = min(allin, max(lo, 2 * cur - bet + pot))
    return to_call, lo, hi


@njit(cache=True, error_model="numpy")
def apply(s, R, T, kind, amount):
    """Play one action. Returns False, leaving the table untouched, if it is illegal."""
    if s[DONE]:
        return False
    to_call, lo, hi = legal(s, R)
    if kind == CALL:
        amount = to_call
    elif kind == FOLD:
        if to_call == 0:
            return False
        amount = 0
    elif kind != RAISE or hi == 0 or amount < lo or amount > hi:
        return False
    play(s, R, T, kind, amount)
    return True


@njit(cache=True, error_model="numpy")
def play(s, R, T, kind, amount):
    """Play an action already known to be legal; a call's amount is the chips it adds."""
    p = s[TO_ACT]
    if kind == FOLD:
        s[STATUS + p] = FOLDED
    elif kind == CALL:
        pay(s, p, amount, True)
    else:
        inc = amount - s[CUR_BET]
        pay(s, p, amount - s[BET + p], True)
        if R[R_BETTING] == 2:
            # An all-in below a full bet only counts as a bet if it is big enough to reopen.
            over = amount - s[FULL_BET]
            if over * 100 >= R[R_REOPEN] * R[R_LIMITS + s[STREET]]:
                s[FULL_BET] = amount
                s[NUM_BETS] += 1
        elif inc >= s[MIN_INC]:
            s[MIN_INC] = inc
            s[NUM_BETS] += 1
        s[CUR_BET] = amount
        s[AGGRESSOR] = p
    s[ACTED + p] = 1
    s[LEVEL + p] = s[CUR_BET]
    h = HIST + 4 * (s[HIST_LEN] % R[R_HISTORY])
    s[h], s[h + 1], s[h + 2], s[h + 3] = p, s[STREET], kind, amount
    s[HIST_LEN] += 1

    if kind == FOLD:
        remaining = 0
        for q in range(R[R_PLAYERS]):
            remaining += s[STATUS + q] == LIVE or s[STATUS + q] == ALL_IN
        if remaining == 1:
            finish(s, R, T)
            return
    q = find_next(s, R, p + 1)
    if q >= 0:
        s[TO_ACT] = q
    else:
        close_street(s, R, T)


# ---- settlement ----

@njit(cache=True, error_model="numpy")
def split(s, R, amount, winners, count):
    """Share amount between winners; odd chips go one at a time in house order."""
    if amount == 0:
        return
    unit = R[R_UNIT]
    share = amount // count // unit * unit
    left = amount - share * count
    p = s[BUTTON] if R[R_ODD_CHIP] == 0 else s[BUTTON] - 1
    for _ in range(R[R_PLAYERS]):
        p += 1
        if p >= R[R_PLAYERS]:
            p -= R[R_PLAYERS]
        if winners[p]:
            extra = min(unit, left)
            left -= extra
            s[WON + p] += share + extra


@njit(cache=True, error_model="numpy")
def finish(s, R, T):
    n = R[R_PLAYERS]
    s[DONE] = 1
    s[TO_ACT] = -1
    contesting = 0
    top = 0
    for p in range(n):
        if s[STATUS + p] == LIVE or s[STATUS + p] == ALL_IN:
            contesting += 1
            if contesting == 1 or s[TOTAL + p] > s[TOTAL + top]:
                top = p
    # Return the uncalled part of the last bet.
    second = 0
    for p in range(n):
        if p != top:
            second = max(second, s[TOTAL + p])
    if s[TOTAL + top] > second:
        back = s[TOTAL + top] - second
        s[TOTAL + top] -= back
        s[STACK + top] += back
        s[POT] -= back
        s[BET + top] = max(0, s[BET + top] - back)

    pot = np.int64(s[POT])
    rake = np.int64(0)
    if R[R_RAKE_BP] and not (R[R_NO_FLOP_NO_DROP] and s[BOARD_LEN] == 0):
        rake = pot * R[R_RAKE_BP] // 10000
        if R[R_RAKE_CAP]:
            rake = min(rake, R[R_RAKE_CAP])
        rake = rake // R[R_UNIT] * R[R_UNIT]
    s[RAKE] = rake

    if contesting == 1:
        s[WON + top] = pot - rake
    else:
        showdown(s, R, T, contesting, pot, rake)

    for p in range(n):
        s[STACK + p] += s[WON + p]
    if R[R_BOUNTY]:
        bounty(s, R)
    for p in range(n):
        s[REWARD + p] = s[STACK + p] - s[START + p]


@njit(cache=True, error_model="numpy")
def showdown(s, R, T, contesting, pot, rake):
    n = R[R_PLAYERS]
    boards = s[NUM_BOARDS]
    length = s[BOARD_LEN]
    if contesting == 2 and boards == 1 and not R[R_HILO]:
        p0 = -1
        p1 = -1
        for p in range(n):
            if s[STATUS + p] == LIVE or s[STATUS + p] == ALL_IN:
                if p0 < 0:
                    p0 = p
                else:
                    p1 = p
                    break
        if s[TOTAL + p0] > s[TOTAL + p1]:
            p0, p1 = p1, p0
        board = s[BOARD : BOARD + length]
        h0 = high_value(s[HOLE + p0 * MAX_HOLE : HOLE + p0 * MAX_HOLE + R[R_HOLE]], board, R, T)
        h1 = high_value(s[HOLE + p1 * MAX_HOLE : HOLE + p1 * MAX_HOLE + R[R_HOLE]], board, R, T)
        t0 = np.int64(s[TOTAL + p0])
        t1 = np.int64(s[TOTAL + p1])
        if t0 == t1:
            main_net = pot - rake
        else:
            gross0 = np.int64(s[DEAD])
            for q in range(n):
                tq = np.int64(s[TOTAL + q])
                if tq > 0:
                    gross0 += min(tq, t0)
            cut0 = rake * gross0 // pot
            main_net = gross0 - cut0
            s[WON + p1] += (pot - rake) - main_net
        if h0 > h1:
            s[WON + p0] += main_net
        elif h1 > h0:
            s[WON + p1] += main_net
        elif main_net > 0:
            unit = R[R_UNIT]
            share = main_net // 2 // unit * unit
            left = main_net - 2 * share
            start = (s[BUTTON] + 1) % n if R[R_ODD_CHIP] == 0 else s[BUTTON]
            d0 = (p0 - start) % n
            d1 = (p1 - start) % n
            first, second = (p0, p1) if d0 < d1 else (p1, p0)
            extra = min(unit, left)
            s[WON + first] += share + extra
            s[WON + second] += share + (left - extra)
        return
    high = np.full((MAX_BOARDS, P), -1, np.int64)
    low = np.full((MAX_BOARDS, P), NO_LOW, np.int64)
    for p in range(n):
        if s[STATUS + p] == LIVE or s[STATUS + p] == ALL_IN:
            hole = s[HOLE + p * MAX_HOLE : HOLE + p * MAX_HOLE + R[R_HOLE]]
            for b in range(boards):
                board = s[BOARD + 5 * b : BOARD + 5 * b + length]
                high[b, p] = high_value(hole, board, R, T)
                if R[R_HILO]:
                    low[b, p] = low_value(hole, board, R)

    eligible = np.zeros(P, np.bool_)
    winners = np.zeros(P, np.bool_)
    level = np.int64(-1)
    seen = np.int64(0)  # gross chips allotted so far
    raked = np.int64(0)
    while seen < pot:
        # Next side pot: everyone who put in more than the previous level.
        nxt = np.int64(-1)
        count = 0
        for p in range(n):
            eligible[p] = (s[STATUS + p] == LIVE or s[STATUS + p] == ALL_IN) and s[TOTAL + p] > level
            if eligible[p]:
                count += 1
                if nxt < 0 or s[TOTAL + p] < nxt:
                    nxt = np.int64(s[TOTAL + p])
        is_last = True
        gross = np.int64(s[DEAD]) if level < 0 else np.int64(0)
        for p in range(n):
            if eligible[p] and s[TOTAL + p] > nxt:
                is_last = False
            gross += max(0, min(s[TOTAL + p], nxt) - max(level, 0))
        if is_last:
            gross = pot - seen  # includes folded chips above the last contested level
        seen += gross
        cut = rake * seen // pot  # rake each pot in proportion, exact in total
        net = gross - (cut - raked)
        raked = cut
        level = nxt

        unit = R[R_UNIT]
        per_board = net // boards // unit * unit
        left = net - per_board * boards
        for b in range(boards):
            extra = left if b == boards - 1 else min(unit, left)
            left -= extra
            amount = per_board + extra
            best_low = NO_LOW
            best = np.int64(-1)
            for p in range(n):
                if eligible[p]:
                    best = max(best, high[b, p])
                    best_low = min(best_low, low[b, p])
            if best_low < NO_LOW:
                half = amount // 2 // unit * unit  # the high hand gets the odd chip
                count = 0
                for p in range(n):
                    winners[p] = eligible[p] and low[b, p] == best_low
                    count += winners[p]
                split(s, R, half, winners, count)
                amount -= half
            count = 0
            for p in range(n):
                winners[p] = eligible[p] and high[b, p] == best
                count += winners[p]
            split(s, R, amount, winners, count)


@njit(cache=True, error_model="numpy")
def bounty(s, R):
    """Seven-deuce game: a player who wins the whole pot with 7-2 collects from everyone dealt in."""
    winner = -1
    for p in range(R[R_PLAYERS]):
        if s[WON + p] > 0:
            if winner >= 0:
                return
            winner = p
    if winner < 0 or R[R_HOLE] != 2:
        return
    a = s[HOLE + winner * MAX_HOLE] >> 2
    b = s[HOLE + winner * MAX_HOLE + 1] >> 2
    if min(a, b) != 0 or max(a, b) != 5:
        return
    for p in range(R[R_PLAYERS]):
        if p != winner and s[STATUS + p] != OUT:
            x = min(R[R_BOUNTY], s[STACK + p])
            s[STACK + p] -= x
            s[STACK + winner] += x


@njit(cache=True, error_model="numpy")
def next_hand(s, R, T, rng, i, start_stacks):
    """Apply the stack mode, move the button, shuffle and start the next hand."""
    n = R[R_PLAYERS]
    mode = R[R_STACK_MODE]
    alive = 0
    for p in range(n):
        if mode == 0 or (mode == 1 and s[STACK + p] == 0):
            s[STACK + p] = start_stacks[p]
        alive += s[STACK + p] > 0
    if alive < 2:
        for p in range(n):
            s[STACK + p] = start_stacks[p]
    for _ in range(n):
        s[BUTTON] = (s[BUTTON] + 1) % n
        if s[STACK + s[BUTTON]] > 0:
            break
    shuffle(s, R, rng, i)
    return start_hand(s, R, T)
