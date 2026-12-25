import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from poker_agent import train as training  # noqa: E402
from poker_agent.bots import BOTS, equity  # noqa: E402
from poker_agent.evaluate import evaluate  # noqa: E402
from poker_agent.model import Agent  # noqa: E402
from poker_agent.snapshots import opening_chart, record_hands  # noqa: E402
from poker_env import Table, VecPoker, bomb_pot, cards, holdem, omaha  # noqa: E402

HU = holdem(num_players=2)


def test_advantages_match_a_direct_calculation():
    rng = np.random.default_rng(0)
    steps, tables, players, gae = 40, 30, 3, 0.9
    values = rng.normal(size=(steps, tables)).astype(np.float32)
    seat = rng.integers(players, size=(steps, tables))
    done = rng.random((steps, tables)) < 0.15
    rewards = (rng.normal(size=(steps, tables, players)) * done[..., None]).astype(np.float32)
    adv, complete = training.advantages(*(torch.tensor(x) for x in (values, rewards, done, seat)), gae)
    for i in range(tables):
        ends = np.flatnonzero(done[:, i])
        for t in range(steps):
            later = ends[ends >= t]
            assert complete[t, i] == (len(later) > 0)
            if not len(later):
                continue
            end, p = later[0], seat[t, i]
            turns = [u for u in range(t, end + 1) if seat[u, i] == p]
            v = [values[u, i] for u in turns] + [rewards[end, i, p]]
            expected = sum(gae**k * (v[k + 1] - v[k]) for k in range(len(turns)))
            assert adv[t, i].item() == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize("rules", [HU, holdem(num_players=4), bomb_pot(num_players=3)])
def test_critic_sees_the_true_hidden_cards(rules):
    env = VecPoker(rules, 50, seed=0, auto_reset=False)
    out, rng, n = env.reset(), np.random.default_rng(0), rules.num_players
    for _ in range(6):
        hidden = env.privileged().reshape(50, n - 1 + rules.boards, 52)
        for i in np.flatnonzero(out.seat >= 0):
            table = env.table(i)
            for k in range(1, n):
                p = (out.seat[i] + k) % n
                held = cards(table.hole(p)) if table.statuses[p] in (0, 2) else []
                assert np.flatnonzero(hidden[i, k - 1]).tolist() == sorted(held)
            end = table.clone()
            while not end.done:
                end.call()
            for b, board in enumerate(end.boards):
                assert np.flatnonzero(hidden[i, n - 1 + b]).tolist() == sorted(cards(board))
        out = env.step(BOTS["random"].act(env, out, rng))


def test_training_leaves_cores_free(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "RUNS", tmp_path)
    assert [training.env_threads(n) for n in (1, 1024, 4096, 16384)] == [1, 1, 4, 16]
    trainer = training.Trainer(HU, training.Config(name="threads", tables=2048, steps=4, carry=2,
                                                   width=32, device="cpu"))
    assert trainer.env.threads <= 2


def test_suits_are_interchangeable():
    agent = Agent(HU, device="cpu")
    env = VecPoker(HU, 64, seed=0, auto_reset=False, **agent.env_options)
    out = env.reset()
    for _ in range(3):
        out = env.step(BOTS["caller"].act(env, out, None))
    swapped = out.obs.copy()
    planes = out.obs[:, :104].reshape(64, 2, 13, 4)
    swapped[:, :104] = planes[..., [2, 0, 3, 1]].reshape(64, 104)
    assert not np.array_equal(swapped, out.obs)
    np.testing.assert_allclose(agent.probs(out.obs, out.mask), agent.probs(swapped, out.mask), atol=1e-5)


def test_duplicate_deals_share_cards_hand_after_hand():
    env = VecPoker(holdem(num_players=3), 30, seed=0, duplicate=3, auto_reset=False)
    rng, out = np.random.default_rng(0), env.reset()
    for _ in range(3):
        groups = [env.table(i) for i in range(30)]
        for i in range(0, 30, 3):
            assert len({(t.button, *(t.hole(p) for p in range(3))) for t in groups[i : i + 3]}) == 1
        assert groups[0].hole(0) != groups[3].hole(0)
        while (out.seat >= 0).any():
            out = env.step(BOTS["random"].act(env, out, rng))
        out = env.reset()


def test_evaluation_is_fair():
    # A player against itself breaks even exactly, because every deal is played from both seats.
    assert evaluate(BOTS["caller"], BOTS["caller"], HU, {}, deals=500) == (0, 0)
    won, margin = evaluate(BOTS["equity"], BOTS["caller"], HU, {}, deals=3000)
    assert won > margin
    back, _ = evaluate(BOTS["caller"], BOTS["equity"], HU, {}, deals=3000)
    assert back < 0


def test_equity_estimate():
    env = VecPoker(HU, 3, auto_reset=False)
    hands = ({0: "AsAh"}, {0: "7s2h"}, {0: "AsKs"})
    boards = ("", "", "QsJsTs2c3d")
    tables = [Table(HU, seed=0).start_hand(button=0, holes=h, board=b) for h, b in zip(hands, boards)]
    for _ in range(6):
        tables[2].call()
    tables[2] = tables[2].check() if tables[2].seat == 1 else tables[2]
    out = env.load(tables)
    assert out.seat.tolist() == [0, 0, 0]
    win = np.zeros(3)
    equity(env._S, env._R, env._T, out.seat, np.arange(1, 4).astype(np.uint64), 40_000, win)
    assert win == pytest.approx([0.852, 0.346, 1.0], abs=0.01)  # published values


@pytest.mark.parametrize("rules", [HU, holdem(num_players=6, starting_stack=200), omaha(num_players=3)])
def test_recordings(rules):
    agent = Agent(rules, device="cpu", width=32)
    for opponent in (None, BOTS["equity"]):
        hands = record_hands(agent, opponent, count=4)
        assert json.loads(json.dumps(hands)) == hands
        again = record_hands(agent, opponent, count=4)
        assert hands == again
        for hand in hands:
            assert hand["steps"][-1]["done"] and sum(hand["steps"][-1]["rewards"]) == 0
            for step in hand["steps"][:-1]:
                if step["options"]:
                    assert step["action"] in [o["label"] for o in step["options"]]
                    assert sum(o["prob"] for o in step["options"]) == pytest.approx(1, abs=1e-3)
    chart = opening_chart(agent)
    if rules.hole_cards == 2:
        assert len({c[0] for c in chart["cells"]}) == 169
        assert chart["cells"][0][0] == "AA" and chart["cells"][1][0] == "AKs" and chart["cells"][13][0] == "AKo"
    else:
        assert chart is None


def config(**kw):
    return training.Config(**{"name": "test", "hands": 600, "tables": 64, "steps": 16, "carry": 8,
                              "batch": 256, "width": 32, "past_every": 200, "device": "cpu",
                              "report_every": 1, **kw})


def test_run_saves_milestones_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "RUNS", tmp_path)
    monkeypatch.setattr(training, "MILESTONES", [0, 300])
    training.Trainer(HU, config()).run()
    folder = tmp_path / "test"
    files = sorted((folder / "milestones").glob("*.json"))
    data = [json.loads(f.read_text("utf-8")) for f in files]
    assert data[0]["title"] == "Untrained" and "300 hands" in data[1]["title"]
    assert data[-1]["title"].startswith("Finished")
    # Every milestone replays the same cards.
    holes = [[h["steps"][0]["holes"] for h in d["games"]["against itself"]] for d in data]
    assert all(h == holes[0] for h in holes)
    assert all(json.loads(x) for x in (folder / "metrics.jsonl").read_text("utf-8").splitlines())

    with pytest.raises(FileExistsError):
        training.Trainer(HU, config())
    again = training.Trainer(HU, config(hands=1000), resume=True)
    assert again.hands >= 600 and again.past
    saved = Agent.load(folder / "latest.pt", "cpu")
    for a, b in zip(saved.net.parameters(), again.agent.net.parameters()):
        assert torch.equal(a, b)
    again.run()
    assert again.hands >= 1000


def test_stop_file_ends_training(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "RUNS", tmp_path)
    trainer = training.Trainer(HU, config(hands=10**9))
    (tmp_path / "test" / training.STOP).touch()
    trainer.run()
    assert trainer.hands == 0 and not (tmp_path / "test" / training.STOP).exists()


@pytest.mark.parametrize("name", ["../x", "a/b", "", ".hidden", "trailing.", "trailing "])
def test_run_names_stay_in_the_runs_folder(name):
    with pytest.raises(ValueError):
        training.Trainer(HU, config(name=name))


def test_trainer_resume_cli_rejects_traversal_and_past_pool_collects(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        training.main(["--resume", "--name", "../bad"])

    monkeypatch.setattr(training, "RUNS", tmp_path)
    trainer = training.Trainer(HU, config(past_tables=0.5, tables=32, steps=16, carry=8, batch=128))
    trainer.past.append({k: v.clone() for k, v in trainer.agent.net.state_dict().items()})
    hands = trainer.collect()
    stats = trainer.learn()
    assert hands >= 0 and stats.get("decisions", 0) > 0 and all(np.isfinite(list(stats.values())))


def test_decisions_are_learned_from_once():
    """Hands cut by an update are finished in the next one, and nothing is used twice."""
    trainer = training.Trainer.__new__(training.Trainer)
    trainer.rules, trainer.c = HU, config(past_tables=0, carry=16)
    trainer.agent = Agent(HU, width=32, device="cpu")
    trainer.device = trainer.agent.device
    trainer.critic = trainer.agent.make_critic()
    trainer.optimizer = torch.optim.Adam(
        [*trainer.agent.net.parameters(), *trainer.critic.parameters()])
    trainer.past, trainer.updates, trainer.hands, trainer.elapsed = [], 0, 0, 0.0
    trainer.rng = np.random.default_rng(0)
    trainer.env = VecPoker(HU, 64, seed=0, copy=False, **trainer.agent.env_options)
    trainer._allocate()
    learned = 0
    for _ in range(6):
        trainer.collect()
        learned += trainer.learn()["decisions"]
    waiting = int(trainer.todo.sum())
    assert learned + waiting == 6 * 16 * 64


def test_privileged_bool_matches_float_and_trainer_handles_tiny_batches():
    env = VecPoker(HU, 16, seed=1, copy=False)
    env.reset()
    f32 = env.privileged()
    b = env.privileged(dtype=np.bool_)
    assert f32.dtype == np.float32 and b.dtype == np.bool_
    assert np.array_equal(f32.astype(bool), b)

    trainer = training.Trainer.__new__(training.Trainer)
    trainer.rules, trainer.c = HU, config(past_tables=0, tables=8, steps=4, carry=2, batch=16)
    trainer.agent = Agent(HU, width=32, device="cpu")
    trainer.device = trainer.agent.device
    trainer.critic = trainer.agent.make_critic()
    trainer.optimizer = torch.optim.Adam([*trainer.agent.net.parameters(), *trainer.critic.parameters()])
    trainer.past, trainer.updates, trainer.hands, trainer.elapsed = [], 0, 0, 0.0
    trainer.rng = np.random.default_rng(0)
    trainer.env = VecPoker(HU, 8, seed=0, copy=False, **trainer.agent.env_options)
    trainer._allocate()
    # Empty index returns {} without error.
    trainer.todo.zero_()
    assert trainer.learn() == {}
    # Single completed decision produces finite metrics (no NaN from unbiased std/var).
    trainer.collect()
    trainer.todo.zero_()
    trainer.done.zero_()
    trainer.todo[trainer.c.carry, 0] = True
    trainer.done[trainer.c.carry, 0] = True
    res = trainer.learn()
    assert res["decisions"] == 1 and all(np.isfinite(list(res.values())))


def test_critic_skips_only_decisions_that_do_not_matter(tmp_path, monkeypatch):
    """Judging fewer decisions must leave every advantage that is learned from unchanged."""
    monkeypatch.setattr(training, "RUNS", tmp_path)
    c = training.Config(name="skip", tables=64, steps=24, carry=12, width=32, batch=256, device="cpu")
    trainer = training.Trainer(HU, c)
    judged = []
    trainer.critic.register_forward_hook(
        lambda net, args, out: None if torch.is_grad_enabled() else judged.append(len(out)))
    found = []
    real = training.advantages

    def compare(values, rewards, done, seat, gae):
        with torch.no_grad():
            every = trainer.critic.forward(trainer.obs.flatten(0, 1), trainer.hidden.flatten(0, 1).float())
        full, complete = real(every.view(done.shape), rewards, done, seat, gae)
        adv, _ = real(values, rewards, done, seat, gae)
        used = complete & trainer.todo
        assert torch.allclose(adv[used], full[used], atol=1e-5)
        found.append(int(used.sum()))
        return adv, complete

    monkeypatch.setattr(training, "advantages", compare)
    for update in range(5):
        if update == 2:  # an earlier version takes over a seat, also in hands already under way
            trainer.past.append({k: v.clone() for k, v in trainer.agent.net.state_dict().items()})
        trainer.collect()
        trainer.learn()
    assert min(found) > 0
    assert judged[-1] == found[-1] < trainer.done.numel()
