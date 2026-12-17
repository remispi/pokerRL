"""House rules, each checked on a hand worked out by hand."""

import json

import pytest

from poker_env import Rules, Table, bomb_pot, holdem, limit_holdem, omaha, short_deck

NEUTRAL = "2c2d7h8sJc"  # board that rarely helps


def deal(rules, stacks=None, button=0, **kw):
    return Table(rules, seed=0).start_hand(stacks=stacks, button=button, **kw)


# ---- blinds, antes, straddles ----

def test_blinds_and_order():
    t = deal(holdem(num_players=4))
    assert (t.bets, t.seat) == ([0, 5, 10, 0], 3)
    t.call().call().call().check()
    assert (t.street, t.seat) == (1, 1)


def test_big_blind_has_the_option():
    t = deal(holdem(num_players=3)).call().call()
    assert t.seat == 2 and not t.legal.can_fold and t.legal.min_raise_to == 20


def test_heads_up_button_is_small_blind():
    t = deal(holdem(num_players=2))
    assert (t.bets, t.seat) == ([5, 10], 0)
    assert t.call().check().seat == 1


def test_empty_seats_are_skipped():
    t = deal(holdem(num_players=5), stacks=[0, 100, 0, 100, 100], button=0)
    assert (t.button, t.bets) == (1, [0, 0, 0, 5, 10]) and t.hole(0) == ""


def test_short_big_blind_is_called_in_full():
    t = deal(holdem(num_players=4), stacks=[100, 100, 4, 100])
    assert t.legal == (True, 10, 20, 100)


def test_short_big_blind_heads_up_ends_the_hand():
    t = deal(holdem(num_players=2), stacks=[100, 3], holes={0: "AsAh", 1: "KsKh"}, board=NEUTRAL)
    assert t.done and t.pot == 6 and t.rewards == [3, -3]


def test_last_caller_only_matches_what_is_contested():
    t = deal(holdem(num_players=3), stacks=[100, 4, 3])
    assert t.legal.to_call == 4 and t.legal.max_raise_to == 0


def test_ante_each():
    t = deal(holdem(num_players=3, ante=2))
    assert t.pot == 21 and t.bets == [0, 5, 10]


@pytest.mark.parametrize("first, bet", [(False, 10), (True, 2)])
def test_big_blind_ante_priority(first, bet):
    t = deal(holdem(num_players=3, ante=10, ante_type="big_blind", ante_first=first),
             stacks=[100, 100, 12])
    assert t.bets[2] == bet and t.pot == 17


def test_big_blind_ante_is_not_returned_or_matched():
    t = deal(holdem(num_players=3, ante=10, ante_type="big_blind")).fold().fold()
    assert t.rewards == [0, -5, 5]
    # A short stack can win the whole ante.
    t = deal(holdem(num_players=3, ante=10, ante_type="big_blind"), stacks=[10, 100, 100],
             holes={0: "AsAh", 1: "KsKh", 2: "QsQh"}, board=NEUTRAL)
    t.call().call().check()
    while not t.done:
        t.check()
    assert t.rewards == [30, -10, -20]


def test_button_ante():
    t = deal(holdem(num_players=3, ante=10, ante_type="button"))
    assert t.stacks == [990, 995, 990] and t.bets == [0, 5, 10]


def test_straddles():
    t = deal(holdem(num_players=6, straddles=(20, 40)))
    assert (t.bets, t.seat) == ([0, 5, 10, 20, 40, 0], 5)
    assert t.legal.min_raise_to == 80
    t.call().call().call().call().call()
    assert t.seat == 4 and not t.legal.can_fold and t.legal.min_raise_to == 80
    assert t.check().legal.min_raise_to == 10


def test_short_stack_does_not_straddle_and_heads_up_has_none():
    assert deal(holdem(num_players=4, straddles=(20,)), stacks=[100, 100, 100, 19]).bets[3] == 0
    assert deal(holdem(num_players=2, straddles=(20,))).bets == [5, 10]


def test_button_straddle_gives_small_blind_first_action():
    t = deal(holdem(num_players=4, button_blind=20))
    assert (t.bets, t.seat) == ([20, 5, 10, 0], 1)


def test_bomb_pot():
    t = deal(bomb_pot(num_players=3), holes={0: "AsAh", 1: "KsKh", 2: "QsQh"},
             board=["2c2d7h8sJc", "Kc3d4h9sTd"])
    assert (t.street, t.seat, t.pot) == (1, 1, 60) and [len(b) for b in t.boards] == [6, 6]
    while not t.done:
        t.check()
    assert t.rewards == [10, 10, -20]  # one board each


# ---- betting ----

def test_minimum_raise_follows_the_last_raise():
    t = deal(holdem(num_players=3)).raise_to(35)
    assert t.legal.min_raise_to == 60
    with pytest.raises(ValueError):
        t.raise_to(59)
    assert t.raise_to(100).legal.min_raise_to == 165


def test_short_all_in_does_not_reopen():
    # Seat 3 bets 100, seat 0 moves in for 150: seat 3 may only call or fold.
    t = deal(holdem(num_players=4), stacks=[150, 1000, 1000, 1000])
    t.raise_to(100).raise_to(150)
    assert t.legal.min_raise_to == 240  # seat 1 has not acted: raise by the last full raise, 90
    t.call().call()
    assert t.seat == 3 and t.legal == (True, 50, 0, 0)


def test_short_all_ins_add_up_to_reopen():
    t = deal(holdem(num_players=4), stacks=[150, 190, 1000, 1000])
    t.raise_to(100).raise_to(150).raise_to(190).call()
    assert t.seat == 3 and t.legal.min_raise_to == 280


@pytest.mark.parametrize("percent, reopened", [(100, False), (50, True), (0, True)])
def test_reopen_percent(percent, reopened):
    t = deal(holdem(num_players=4, reopen_percent=percent), stacks=[150, 1000, 1000, 1000])
    t.raise_to(100).raise_to(150).call().call()
    assert bool(t.legal.max_raise_to) == reopened


def test_no_raise_that_nobody_can_call():
    t = deal(holdem(num_players=2), stacks=[1000, 100]).call().raise_to(100)
    assert t.legal == (True, 90, 0, 0)


def test_pot_limit():
    t = deal(omaha(num_players=3))
    assert t.legal.max_raise_to == 35  # call 10, then raise by the pot of 25
    assert t.raise_to(35).legal.max_raise_to == 115  # 35 + (50 + 30)


def test_pot_limit_antes():
    assert deal(omaha(num_players=3, ante=5)).legal.max_raise_to == 50
    assert deal(omaha(num_players=3, ante=5, pot_limit_antes=False)).legal.max_raise_to == 35


def test_fixed_limit_sizes_and_cap():
    t = deal(limit_holdem(num_players=3))
    for to in (20, 30, 40):
        assert t.legal[2:] == (to, to)
        t.raise_to(to)
    assert t.legal[2:] == (0, 0)  # blind + three raises
    t.call().call()
    assert t.street == 1 and t.legal[2:] == (10, 10)
    t.check().check().check()
    assert t.street == 2 and t.legal[2:] == (20, 20)


def test_cap_lifted_heads_up():
    t = deal(limit_holdem(num_players=2, uncap_heads_up=True))
    for to in (20, 30, 40, 50, 60):
        t.raise_to(to)


def test_fixed_limit_short_all_in():
    small = deal(limit_holdem(num_players=4), stacks=[14, 1000, 1000, 1000]).call().raise_to(14)
    assert small.legal[2:] == (20, 20)  # completes the bet
    half = deal(limit_holdem(num_players=4), stacks=[15, 1000, 1000, 1000]).call().raise_to(15)
    assert half.legal[2:] == (25, 25)  # counts as a raise


# ---- pots ----

def run_down(t):
    while not t.done:
        t.call()
    return t


def test_side_pots():
    t = deal(holdem(num_players=4), stacks=[50, 100, 200, 400], board=NEUTRAL,
             holes={0: "AsAh", 1: "KsKh", 2: "QsQh", 3: "ThTd"})
    t.raise_to(400).call().call().call()
    assert t.stacks == [200, 150, 200, 200]  # 200, 150, 200 and the 200 nobody could match


def test_odd_chips_go_left_of_the_button():
    holes = {0: "AsKs", 1: "AhKh", 2: "AdKd", 3: "3s4s"}
    rules = holdem(num_players=4, small_blind=5, big_blind=10)
    play = lambda r: run_down(deal(r, holes=holes, board="QcJcTd2h2s", button=3,
                                   stacks=[100, 100, 100, 100]).call().call().call().check())
    assert play(rules).rewards == [4, 3, 3, -10]
    last = play(rules.replace(odd_chip="button_first"))
    assert last.rewards == [4, 3, 3, -10]  # the button lost: next in line
    assert play(rules.replace(chip_unit=5)).rewards == [5, 5, 0, -10]


def test_button_first_odd_chip():
    t = deal(holdem(num_players=3, small_blind=5, big_blind=5, ante=1, ante_type="big_blind",
                    odd_chip="button_first"),
             holes={0: "AsKs", 1: "3s4s", 2: "AhKh"}, board="QcJcTd2h2s")
    assert run_down(t).rewards == [3, -5, 2]


def test_rake():
    rules = holdem(num_players=2, rake_percent=5, rake_cap=8, small_blind=10, big_blind=20)
    assert deal(rules).fold().rake == 0  # no flop, no drop
    t = run_down(deal(rules, holes={0: "AsAh", 1: "KsKh"}, board=NEUTRAL))
    assert (t.rake, t.rewards) == (2, [18, -20])
    t = deal(rules, holes={0: "AsAh", 1: "KsKh"}, board=NEUTRAL).raise_to(1000).call()
    assert (t.rake, t.rewards) == (8, [992, -1000])
    t = deal(rules.replace(no_flop_no_drop=False)).raise_to(500).fold()
    assert t.rake == 2  # on the 40 that was called, not on the 480 returned


def test_run_it_twice():
    t = deal(holdem(num_players=2, run_it=2), holes={0: "AsAh", 1: "KsKh"},
             board=["2c3d7h8sJc", "2c3d7hKd9c"])
    t.call().check().check().raise_to(990).call()  # all-in on the flop
    assert t.boards == ["2c3d7h8sJc", "2c3d7hKd9c"] and t.rewards == [0, 0]
    t = run_down(deal(holdem(num_players=2, run_it=2)))
    assert len(t.boards) == 1  # nobody was all-in


def test_hi_lo():
    rules = omaha(num_players=3, hi_lo=True)
    holes = {0: "KsKhQsJh", 1: "Ac2d9sTd", 2: "Ad2h9cTs"}
    t = run_down(deal(rules, holes=holes, board="3c4d8hKcKd"))
    assert t.rewards == [5, -3, -2] or t.rewards == [5, -2, -3]  # quartered low: 7 and 8 of 15
    t = run_down(deal(rules, holes=holes, board="3c9hJdKcKd"))
    assert t.rewards == [20, -10, -10]  # no low: high scoops


def test_omaha_needs_exactly_two_hole_cards():
    t = deal(omaha(num_players=2), holes={0: "As2c3c4d", 1: "KhKd5c6d"}, board="KsQsJsTs9h")
    assert run_down(t).rewards == [-10, 10]  # one ace of spades is no flush


def test_short_deck():
    t = deal(short_deck(num_players=2), holes={0: "AsKs", 1: "7h7d"}, board="7s8s9sThTd")
    assert run_down(t).rewards == [20, -20]  # flush beats full house
    t = deal(short_deck(num_players=2), holes={0: "AsKd", 1: "QhQd"}, board="6s7h8c9dJc")
    assert run_down(t).rewards == [20, -20]  # A-6-7-8-9 is a straight


def test_seven_deuce_bounty():
    rules = holdem(num_players=3, seven_deuce_bounty=50)
    t = deal(rules, holes={0: "7s2h"}).raise_to(30).fold().fold()
    assert t.rewards == [115, -55, -60]
    assert deal(rules, holes={0: "7s3h", 1: "AsAh", 2: "KdKh"}).raise_to(30).fold().fold().rewards == [15, -5, -10]


# ---- configuration ----

@pytest.mark.parametrize("bad", [
    dict(num_players=1), dict(num_players=11), dict(small_blind=20), dict(starting_stack=0),
    dict(starting_stack=(100, 100)), dict(betting="spread"), dict(straddles=(10,)),
    dict(straddles=(20,), button_blind=20), dict(start_street=1), dict(hole_cards_used=1),
    dict(num_players=10, hole_cards=5), dict(boards=2, run_it=2), dict(ante=-1),
    dict(hand_order=("pair",)), dict(limit_bets=(1, 1, 1, 1)), dict(rake_percent=101),
    dict(small_blind=0, big_blind=0), dict(board_cards=(0, 3, 3)), dict(ante=1.5),
])
def test_bad_rules_are_rejected(bad):
    with pytest.raises(ValueError):
        Rules(**bad)


def test_json_round_trip():
    for rules in (holdem(), omaha(hi_lo=True), short_deck(), bomb_pot(), holdem(straddles=(20,))):
        assert Rules.from_json(rules.to_json()) == rules
        json.loads(rules.to_json())


def test_dealing_rejects_impossible_cards():
    with pytest.raises(ValueError):
        deal(holdem(), holes={0: "AsAs"})
    with pytest.raises(ValueError):
        deal(short_deck(), holes={0: "2s3s"})


def test_clone_is_independent():
    t = deal(holdem(num_players=2))
    u = t.clone().raise_to(50)
    assert t.bets == [5, 10] and u.bets == [50, 10]
