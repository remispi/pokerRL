"""Random hands played in lockstep with PokerKit, an independent engine.

Amounts are multiples of 480, which every split divides exactly: PokerKit hands all odd chips to one
player, we hand them out one by one. Other deliberate differences are kept out of the way here and
tested in test_rules.py. We: make players call a short-posted big blind in full; count the big blind
as the first bet towards the raise cap; double a straddle for the first minimum raise; and, in fixed
limit, complete a short all-in to the full bet instead of adding a full bet to it; and never count
a first all-in below the minimum bet or raise as a full one.
"""

import os
import random
import warnings
from concurrent.futures import ProcessPoolExecutor

import pytest

pytest.importorskip("pokerkit")
from pokerkit import (  # noqa: E402
    Automation,
    FixedLimitOmahaHoldemHighLowSplitEightOrBetter,
    FixedLimitTexasHoldem,
    Mode,
    NoLimitShortDeckHoldem,
    NoLimitTexasHoldem,
    PotLimitOmahaHoldem,
)

from poker_env import Table, holdem, limit_holdem, omaha, short_deck, to_str  # noqa: E402
from poker_env.engine import DECK, FULL_BET  # noqa: E402

U = 480


class LimitHoldem(FixedLimitTexasHoldem):
    max_completion_betting_or_raising_count = None


class LimitOmaha8(FixedLimitOmahaHoldemHighLowSplitEightOrBetter):
    max_completion_betting_or_raising_count = None


AUTOMATIONS = tuple(a for a in Automation if a not in (
    Automation.HOLE_DEALING, Automation.BOARD_DEALING, Automation.RUNOUT_COUNT_SELECTION))


def random_case(variant, rng):
    n = rng.randint(2, 7)
    deep = rng.choice((3, 12, 60, 200))
    stacks = [rng.randint(1, deep) * 5 * U for _ in range(n)]
    sb, bb = 5 * U, 10 * U
    blinds, rules = [sb, bb], dict(num_players=n, small_blind=sb, big_blind=bb, starting_stack=10**6)
    ante = rng.choice((0, 0, U, 10 * U))
    trimmed, antes = True, ante
    if ante:
        rules["ante"] = ante
        if variant in ("nl", "plo") and n > 2 and rng.random() < 0.5:
            rules["ante_type"] = "big_blind"
            rules["ante_first"] = True
            trimmed, antes = False, {1: ante}
    for p in (0, 1, n - 1):  # whoever may post a blind can afford it
        stacks[p] = max(stacks[p], 25 * U)
    if variant in ("nl", "plo") and n > 3 and rng.random() < 0.3:
        stacks[2] = max(stacks[2], 40 * U)  # PokerKit lets short stacks post; here they decline
        rules["straddles"] = (20 * U,)
        blinds.append(20 * U)

    if variant == "nl":
        rules = holdem(**rules)
        make = lambda: NoLimitTexasHoldem.create_state(
            AUTOMATIONS, trimmed, antes, blinds, bb, stacks, n, mode=Mode.TOURNAMENT)
    elif variant == "limit":
        rules = limit_holdem(**rules, reopen_percent=50, max_bets_per_street=0)
        make = lambda: LimitHoldem.create_state(
            AUTOMATIONS, trimmed, antes, blinds, bb, 2 * bb, stacks, n, mode=Mode.TOURNAMENT)
    elif variant == "plo":
        rules = omaha(**rules)
        make = lambda: PotLimitOmahaHoldem.create_state(
            AUTOMATIONS, trimmed, antes, blinds, bb, stacks, n, mode=Mode.TOURNAMENT)
    elif variant == "o8":
        rules = omaha(**rules, hi_lo=True, betting="fixed_limit", reopen_percent=50, max_bets_per_street=0)
        make = lambda: LimitOmaha8.create_state(
            AUTOMATIONS, trimmed, antes, blinds, bb, 2 * bb, stacks, n, mode=Mode.TOURNAMENT)
    else:
        rules = short_deck(num_players=n, ante=10 * U, button_blind=10 * U, min_bet=10 * U,
                           starting_stack=10**6)
        blinds = {-1: 10 * U} if n > 2 else {0: 10 * U}
        make = lambda: NoLimitShortDeckHoldem.create_state(
            AUTOMATIONS, True, 10 * U, blinds, 10 * U, stacks, n, mode=Mode.TOURNAMENT)
    return rules, stacks, make


def differs_by_convention(table):
    rules, top = table.rules, max(table.bets)
    if rules.betting == "fixed_limit":
        return table._s[FULL_BET] != top
    if table.street == 0:
        forced = 20 * U if rules.straddles else 10 * U
        return forced < top < 2 * forced
    return 0 < top < rules.effective_min_bet


def play(variant, seed):
    rng = random.Random(seed)
    rules, stacks, make = random_case(variant, rng)
    n = rules.num_players
    ref = make()
    # PokerKit seat 0 is the first seat left of the button; heads-up that is the big blind.
    table = Table(rules, seed=seed).start_hand(stacks=stacks, button=n - 1)
    for p in range(n):
        ref.deal_hole(table.hole(p))
    log = [rules, stacks]
    while True:
        while ref.can_deal_board():
            need = len(list(ref.get_board_cards(0)))
            ref.deal_board(table_board(table)[2 * need : 2 * need + (6 if need == 0 else 2)])
        if table.done and ref.status:  # PokerKit may ask for a check with everyone else all-in
            assert ref.checking_or_calling_amount == 0, log
            ref.check_or_call()
            continue
        if table.done:
            break
        legal = table.legal
        log.append((table.seat, legal))
        assert ref.actor_index == table.seat, log
        lo = ref.min_completion_betting_or_raising_to_amount or 0
        hi = ref.max_completion_betting_or_raising_to_amount or 0
        if differs_by_convention(table):
            return False
        if rules.straddles and table.street == 0 and lo and max(table.bets) == 20 * U:
            lo = min(40 * U, table.bets[table.seat] + table.stacks[table.seat])
        assert (legal.to_call, legal.min_raise_to, legal.max_raise_to) == (
            ref.checking_or_calling_amount, lo, hi), log
        roll = rng.random()
        if legal.max_raise_to and roll < 0.4:
            a, b = legal.min_raise_to // U, legal.max_raise_to // U
            amount = rng.choice((a, b, rng.randint(a, b), rng.randint(a, min(b, 2 * a)))) * U
            log.append(amount)
            table.raise_to(amount)
            ref.complete_bet_or_raise_to(amount)
        elif legal.can_fold and roll < 0.55:
            log.append("fold")
            table.fold()
            ref.fold()
        else:
            log.append("call")
            table.call()
            ref.check_or_call()
    assert table.done and not ref.status, log
    assert table.rewards == list(ref.payoffs), (log, table)
    assert table.stacks == list(ref.stacks), log
    return True


def table_board(table):
    """The full board to come, read from the hidden deck."""
    base = DECK + table.rules.num_players * table.rules.hole_cards
    return to_str(table._s[base : base + 5])


def play_many(variant, seeds):
    """Hands played to the end, and the seeds that failed."""
    warnings.filterwarnings("ignore", "A card being dealt")
    finished, failed = 0, []
    for seed in seeds:
        try:
            finished += play(variant, seed)
        except Exception:
            failed.append(seed)
    return finished, failed


@pytest.fixture(scope="module")
def pool():
    """PokerKit is slow pure Python, so the hands are shared out between processes."""
    play("nl", 0)  # compiles the engine once; the workers then load it from Numba's cache
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as executor:
        yield executor


@pytest.mark.filterwarnings("ignore:A card being dealt")
@pytest.mark.parametrize("variant", ["nl", "limit", "plo", "o8", "short"])
def test_lockstep(variant, pool):
    jobs = [pool.submit(play_many, variant, range(at, at + 50)) for at in range(0, 1500, 50)]
    results = [job.result() for job in jobs]
    for _, failed in results:
        for seed in failed:
            play(variant, seed)  # again in this process, where pytest explains the failure
            pytest.fail(f"{variant} hand {seed} failed in a worker but not here")
    assert sum(finished for finished, _ in results) > 900  # the rest stop where conventions differ
