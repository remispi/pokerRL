import numpy as np
import pytest

from poker_env import RAISE, VecPoker, bomb_pot, holdem, limit_holdem, omaha, short_deck
from poker_env import engine as E

VARIANTS = {
    "nl6": holdem(),
    "hu": holdem(num_players=2, ante=1, starting_stack=150),
    "short stacks": holdem(num_players=5, starting_stack=(3, 11, 47, 200, 90), ante=3, straddles=(20,)),
    "freezeout": holdem(num_players=4, starting_stack=60, stack_mode="freezeout"),
    "rebuy": holdem(num_players=10, starting_stack=100, stack_mode="rebuy", run_it=3,
                    ante=10, ante_type="big_blind"),
    "raked": holdem(rake_percent=4.5, rake_cap=30, chip_unit=5, seven_deuce_bounty=20),
    "limit": limit_holdem(num_players=9, starting_stack=100),
    "plo8": omaha(hi_lo=True, starting_stack=300, boards=2),
    "short deck": short_deck(stack_mode="rebuy"),
    "bomb": bomb_pot(starting_stack=200),
}


def choose(mask, rng):
    return (rng.random(mask.shape) * mask).argmax(1)


@pytest.mark.parametrize("name", VARIANTS)
def test_chips_and_cards_are_conserved(name):
    rules = VARIANTS[name]
    env = VecPoker(rules, 512, seed=1, auto_reset=False)
    rng = np.random.default_rng(0)
    out = env.reset()
    n, players = rules.num_players, slice(0, rules.num_players)
    hands = 0
    for _ in range(300):
        S = env._S
        total = S[:, E.STACK:][:, players].sum(1)
        start = S[:, E.START:][:, players].sum(1)
        over = S[:, E.DONE] == 1
        assert (total + np.where(over, S[:, E.RAKE], S[:, E.POT]) == start).all()
        assert (S[:, E.STACK:][:, players] >= 0).all()
        dealt = np.concatenate([S[:, E.HOLE : E.BOARD]], axis=1)
        deck = np.sort(S[:, E.DECK : E.DECK + rules.deck_size], axis=1)
        assert (deck == np.arange(52 - rules.deck_size, 52)).all()
        for row in dealt[:20]:
            held = row[row >= 0]
            assert len(set(held.tolist())) == len(held)
        assert (out.mask.any(1) == ~over).all()
        if over.any():
            hands += over.sum()
            assert (out.rewards.sum(1)[out.done] == -S[out.done, E.RAKE]).all()
            out = env.reset(which=over)
        out = env.step(choose(out.mask, rng))
    assert hands > 512


def test_same_seed_same_game_whatever_the_thread_count():
    results = []
    for threads in (1, 4):
        env = VecPoker(holdem(), 300, seed=7, threads=threads)
        rng = np.random.default_rng(0)
        out = env.reset()
        trace = []
        for _ in range(100):
            out = env.step(choose(out.mask, rng))
            trace.append(out)
        results.append(trace)
    for a, b in zip(*results):
        assert all((x == y).all() for x, y in zip(a, b))


def test_reset_with_seed_replays():
    env = VecPoker(holdem(), 50, seed=3)
    first = env.reset(seed=5)
    env.step(first.mask[:, 1].astype(int))
    again = env.reset(seed=5)
    assert (first.obs == again.obs).all()


@pytest.mark.parametrize("name", ["nl6", "plo8", "rebuy", "bomb"])
def test_observations_do_not_leak_hidden_cards(name):
    """Reshuffle everything the acting player cannot see: the observation must not change."""
    rules = VARIANTS[name]
    env = VecPoker(rules, 200, seed=2)
    rng = np.random.default_rng(1)
    out = env.reset()
    for _ in range(12):
        out = env.step(choose(out.mask, rng))
        saved = env._S.copy()
        for i, me in enumerate(out.seat):
            s = env._S[i]
            mine = slice(E.HOLE + me * 6, E.HOLE + me * 6 + rules.hole_cards)
            hidden = s[E.HOLE : E.BOARD].copy()
            s[E.HOLE : E.BOARD] = np.where(hidden >= 0, rng.permutation(60) % 52, -1)
            s[mine] = saved[i, mine]
            s[E.DECK : E.DECK + 52] = rng.permutation(52)
        assert (env._output().obs == out.obs).all()
        env._S[:] = saved


def test_observation_contents():
    env = VecPoker(holdem(num_players=3), 64, seed=0, history=4)
    out = env.reset()
    L = env.layout
    for i in range(64):
        table, obs = env.table(i), out.obs[i]
        from poker_env import cards

        assert np.flatnonzero(obs[L["hole"]]).tolist() == sorted(cards(table.hole(table.seat)))
        seats = obs[L["seats"]].reshape(3, 8)
        assert seats[0, 7] == 1 and seats[:, 1].tolist() == [0, 0.5, 1]
        assert obs[L["scalars"]].tolist()[:4] == [1.5, 1, 2, 100]
    out = env.step(np.full(64, 4))  # button moves all-in
    last = out.obs[0][L["history"]].reshape(4, -1)[0]
    assert last.tolist() == [0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 100]


def test_illegal_actions_change_nothing():
    env = VecPoker(holdem(), 8, seed=0)
    env.reset()
    before = env._S.copy()
    for actions in (np.full(8, 99), np.full(8, -1)):
        with pytest.raises(ValueError):
            env.step(actions)
    with pytest.raises(ValueError):
        env.step(np.zeros(8))  # floats
    amounts = np.full(8, 25)
    amounts[5] = 11
    with pytest.raises(ValueError, match="table 5"):
        env.step_raw(np.full(8, RAISE), amounts)
    assert (env._S == before).all()


def test_menu_amounts():
    env = VecPoker(holdem(num_players=3), 4, seed=0, raise_sizes=(0, 0.5, 1, 1000))
    out = env.reset()
    # fold, call 10, min raise 20, half of the 25 pot (rounded), pot, too big, all-in
    assert env.raise_amounts[0].tolist() == [0, 10, 20, 23, 35, -1, 1000]
    assert out.mask[0].tolist() == [True, True, True, True, True, False, True]


def test_cards_are_dealt_uniformly():
    env = VecPoker(holdem(num_players=2), 20_000, seed=0)
    counts = np.zeros(52)
    for _ in range(20):
        counts += env.reset().obs[:, :52].sum(0)
    expected = 20_000 * 20 * 2 / 52
    chi2 = ((counts - expected) ** 2 / expected).sum()
    assert chi2 < 100  # 51 degrees of freedom: p is about 0.0001


def test_custom_stacks():
    env = VecPoker(holdem(num_players=3), 10, seed=0)
    env.reset(stacks=[50, 0, 70])
    assert set(env.table(0).stacks) & {0}
    with pytest.raises(ValueError):
        env.reset(stacks=[50, 0, 0])


def test_stacks_too_short_to_play():
    env = VecPoker(holdem(num_players=2, starting_stack=1), 4, seed=0)
    with pytest.raises(RuntimeError, match="too short"):
        env.reset()


def test_observe_matches_reference_and_fast_showdown_side_pot():
    from poker_env import Table, holdem as make_holdem
    from poker_env.vec_env import write_obs

    rules = make_holdem(num_players=4, rake_percent=5, rake_cap=25, chip_unit=5,
                        ante=10, ante_type="big_blind", ante_first=True, odd_chip="button_first")
    env = VecPoker(rules, 32, seed=4)
    rng = np.random.default_rng(7)
    out = env.reset()
    for _ in range(5):
        out = env.step(choose(out.mask, rng))
    for seat in range(4):
        got = env.observe(seat)
        ref = np.zeros_like(got)
        for i, s in enumerate(env._S):
            bounds = E.legal(s, env._R) if s[E.TO_ACT] == seat else (0, 0, 0)
            write_obs(s, env._R, seat, env.history, bounds, ref[i])
        np.testing.assert_array_equal(got, ref)

    # Exact fast-path vs general showdown: 2 contesting players, unequal totals, folded dead money, rake, split.
    r_split = make_holdem(num_players=3, small_blind=5, big_blind=10, rake_percent=5,
                          chip_unit=1, odd_chip="button_first")
    t5 = Table(r_split, seed=0).start_hand(
        stacks=[30, 100, 100], button=0,
        holes={0: "AsKs", 1: "AhKh", 2: "3c4d"}, board="QcJcTd2d2s",
    )
    # Preflop: BTN (0) calls 10, SB (1) raises to 60, BB (2) calls 60, BTN (0) calls all-in 30.
    t5.call().raise_to(60).call().call()
    # Flop: SB (1) bets 10, BB (2) folds -> 2 contesting (BTN all-in 30, SB live 60, folded BB 60).
    t5.raise_to(10).fold()
    assert t5.done
    # Pot = 30 + 60 + 60 = 150, rake = 7 (150*5//100).
    # Main pot = 90, cut0 = 7*90//150 = 4, net0 = 86 split equally (43 each).
    # Side pot = 60, cut1 = 7-4 = 3, net1 = 57 won by seat 1.
    assert t5.rake == 7
    assert t5.rewards == [43 - 30, 43 + 57 - 60, -60]
    assert sum(t5.rewards) == -t5.rake

    # Odd chip goes left of button vs button first in 2-player equal-total split.
    r_odd = make_holdem(num_players=2, small_blind=5, big_blind=10, rake_percent=5,
                        odd_chip="left_of_button")
    t_odd = Table(r_odd, seed=0).start_hand(
        stacks=[100, 100], button=0, holes={0: "AsKs", 1: "AhKh"}, board="QcJcTd2d2s",
    ).raise_to(50).call()
    while not t_odd.done:
        t_odd.check()
    # Pot = 100, rake = 5, net = 95 -> 48 left of button (seat 1), 47 button (seat 0).
    assert t_odd.rewards == [-3, -2]

    t_btn = Table(r_odd.replace(odd_chip="button_first"), seed=0).start_hand(
        stacks=[100, 100], button=0, holes={0: "AsKs", 1: "AhKh"}, board="QcJcTd2d2s",
    ).raise_to(50).call()
    while not t_btn.done:
        t_btn.check()
    assert t_btn.rewards == [-2, -3]


def test_validate_and_decode_leaves_state_untouched():
    env = VecPoker(holdem(), 8, seed=0)
    env.reset()
    before = env._S.copy()
    bad = np.ones(8, dtype=np.int64)
    bad[5] = 99
    with pytest.raises(ValueError, match="table 5"):
        env.step(bad)
    assert (env._S == before).all()
