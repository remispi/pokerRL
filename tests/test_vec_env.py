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
