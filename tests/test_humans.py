"""Luck-adjusted scores, tests against people, and advice on entered hands."""

import numpy as np
import pytest

pytest.importorskip("torch")

from poker_agent import humans  # noqa: E402
from poker_agent.advice import advise  # noqa: E402
from poker_agent.luck import Luck  # noqa: E402
from poker_agent.model import Agent  # noqa: E402
from poker_agent.snapshots import record_hands, state  # noqa: E402
from poker_env import Table, holdem  # noqa: E402
from poker_env.cards import to_str  # noqa: E402

from test_server import call, runs  # noqa: E402, F401


def play(rules, moves, **deal):
    """Steps of one hand; a move is "call", "fold" or a raise-to amount."""
    table, steps = Table(rules, seed=0).start_hand(button=0, **deal), []
    for move in moves:
        steps.append(state(table))
        table.raise_to(move) if isinstance(move, int) else getattr(table, move)()
    assert table.done
    return steps + [state(table)]


# ---- scoring ----

def test_equity():
    luck = Luck(holdem(), seed=0)
    assert luck.equity(["AsAh", "KsKh"], 0, [""], [0, 1]) == pytest.approx(0.826, abs=0.01)
    # 44 rivers, of which two kings beat the aces
    assert luck.equity(["AsAh", "KsKh"], 0, ["2c7d9hJs"], [0, 1]) == pytest.approx(42 / 44)
    assert luck.equity(["AsAh", "KsKh"], 1, ["2c7d9hJs"], [0, 1]) == pytest.approx(2 / 44)
    assert luck.equity(["2c3c", "2d3d"], 0, ["AsKsQsJsTs"], [0, 1]) == pytest.approx(0.5)
    assert luck.equity(["AsAh", "KsKh", "KcKd"], 0, ["2c7d9hJs"], [0, 1]) == pytest.approx(1)  # folded kings are gone
    assert luck.equity(["AsAh", "KsKh"], 0, [""], [1]) == 0


def test_all_in_result_does_not_depend_on_the_river():
    """The adjusted result is the same for every river, and is the average of the real ones."""
    rules = holdem(num_players=2)
    luck = Luck(rules, seed=0)
    used = {"As", "Ah", "Ks", "Kh", "2c", "7d", "9h", "Js"}
    rivers = [c for c in (to_str([i]) for i in range(52)) if c not in used]
    real, adjusted = [], []
    for river in rivers:
        steps = play(rules, ["call", "call", "call", "call", "call", 990, "call"],
                     holes={0: "AsAh", 1: "KsKh"}, board="2c7d9hJs" + river)
        real.append(steps[-1]["rewards"][0])
        jumps = luck.jumps(steps)
        assert [k for k, _ in jumps] == ["hole", "flop", "later", "all-in"]
        adjusted.append(steps[-1]["rewards"][0] - jumps[-1][1])
    assert set(real) == {1000, -1000}
    assert np.ptp(adjusted) < 1e-6 and np.mean(adjusted) == pytest.approx(np.mean(real))


def test_every_street_averages_to_zero():
    """Over all turn cards the jump is exactly zero, so no weight can favour anyone."""
    luck, used = Luck(holdem(), seed=0), {"As", "Ah", "Ks", "Kh", "2c", "7d", "9h"}
    turns = [c for c in (to_str([i]) for i in range(52)) if c not in used]
    before = luck.equity(["AsAh", "KsKh"], 0, ["2c7d9h"], [0, 1])
    after = [luck.equity(["AsAh", "KsKh"], 0, ["2c7d9h" + c], [0, 1]) for c in turns]
    assert np.mean(after) == pytest.approx(before)


@pytest.mark.parametrize("rules", [
    holdem(num_players=2), holdem(num_players=5, starting_stack=200), holdem(run_it=2, starting_stack=100),
    holdem(rake_percent=5, starting_stack=100), holdem(boards=2, starting_stack=100)])
def test_adjusting_keeps_the_average(rules):
    class Wild:
        def act(self, env, out, rng):
            return np.where(out.seat >= 0, (rng.random(out.mask.shape) * out.mask).argmax(1), 1)

    agent = Agent(rules, width=32, device="cpu")
    luck = Luck(rules, seed=0)
    removed = []
    for hand in record_hands(agent, Wild(), 250, seed=3):
        removed.append(hand["steps"][-1]["rewards"][1] - luck.adjust(hand["steps"], hero=1))
    assert abs(np.mean(removed)) < 4 * np.std(removed) / len(removed) ** 0.5


# ---- tests against people ----

@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(humans, "FOLDER", tmp_path / "people")
    return tmp_path / "people"


def new_test(call, run="duel", target=20):  # noqa: F811
    assert call("/api/tests", {"name": "club", "run": run, "milestone": "000", "target": target})[0] == 200
    key = call("/api/tests/club/players", {"name": "Ann", "level": "strong", "note": "1/2"})[1]["id"]
    return key


@pytest.mark.parametrize("run", ["duel", "ring"])
def test_hands_are_saved_and_scored(call, folder, run):  # noqa: F811
    player, rng, net = new_test(call, run), np.random.default_rng(0), 0
    for hand in range(25):
        reply = call("/api/tests/club/sit", {"player": player})[1]
        key = reply["game"]
        while not reply["now"]["done"]:
            for s in (*reply["steps"], reply["now"]):
                assert "options" not in s and all(set(x) == {"?"} for x in s["holes"][1:])
            kind = "fold" if reply["legal"]["can_fold"] and rng.random() < 0.3 else "call"
            status, reply = call(f"/api/games/{key}/act", {"kind": kind})
            assert status == 200
        assert "adjusted" not in reply and call(f"/api/games/{key}/review")[0] == 400
        net += reply["now"]["rewards"][0]
        assert reply["hands"] == hand + 1 and reply["net"] == pytest.approx(net / 10)
    report = call("/api/tests/club")[1]
    level = {x["id"]: x for x in report["levels"]}
    assert level["strong"]["hands"] == 25 and level["strong"]["verdict"] and not level["beginner"]["verdict"]
    assert level["strong"]["raw"][0] == pytest.approx(net / 25 * 10)
    saved = call(f"/api/tests/club/hands/{report['hands'][3]['id']}")[1]
    assert saved["won"] == report["hands"][3]["won"] == saved["steps"][-1]["rewards"][0]
    assert not any("?" in x for x in saved["steps"][0]["holes"])
    again = humans.HumanTest(folder / "club")  # as after a restart
    assert again.hands == call("/api/tests/club")[1]["hands"][::-1]


def test_no_escape_from_a_hand(call, folder, runs):  # noqa: F811
    from poker_agent.server import App

    player = new_test(call)
    reply = call("/api/tests/club/sit", {"player": player})[1]
    while reply["now"]["done"]:
        reply = call("/api/tests/club/sit", {"player": player})[1]
    again = call("/api/tests/club/sit", {"player": player})[1]
    assert again["game"] == reply["game"] and again["now"] == reply["now"]
    before = (folder / "club" / "hands.jsonl").read_bytes() if reply["hands"] else b""
    restarted = App()
    back = restarted.sit("club", {"player": player})
    assert (back["now"], back["legal"], back["hands"]) == (reply["now"], reply["legal"], reply["hands"])
    game = restarted.games[back["game"]]
    cards = game.env.table(0).hole(1)
    while not back["now"]["done"]:
        back = restarted.post(["games", next(iter(restarted.games)), "act"], {"kind": "call"})
    assert game.steps[-1]["holes"][1] == cards
    assert (folder / "club" / "hands.jsonl").read_bytes().startswith(before)
    assert humans.HumanTest(folder / "club").progress(player) is None


def test_a_damaged_last_line_is_survived(call, folder):  # noqa: F811
    player = new_test(call)
    test = humans.HumanTest(folder / "club")
    steps = play(test.agent.rules, ["fold"])
    test.finish(player, "one", steps)
    with open(folder / "club" / "hands.jsonl", "ab") as file:
        file.write(b'{"id": "tw')
    test = humans.HumanTest(folder / "club")
    test.finish(player, "two", steps)
    test = humans.HumanTest(folder / "club")
    assert [h["id"] for h in test.hands] == ["one", "two"] and test.hand("two")["steps"] == steps
    test.save_progress(player, {"id": "two"})
    assert test.progress(player) is None  # already counted


def test_verdicts_wait_for_the_planned_hands():
    hands = [{"won": w, "adjusted": w} for w in (10, 30) * 50]
    row = humans.summarise(hands, 10)
    assert row["adjusted"][0] == 200 and row["adjusted"][1] == pytest.approx(1.96 * 100.5 / 10, rel=0.01)
    assert humans.summarise(hands[:1], 10)["raw"] is None


def test_bad_requests(call, folder):  # noqa: F811
    good = {"name": "club", "run": "duel", "milestone": "000", "target": 10}
    for bad in ({"name": "../x"}, {"name": "x."}, {"target": 0}, {"target": "5"}, {"milestone": "../000"}):
        assert call("/api/tests", {**good, **bad})[0] in (400, 404)
    assert not folder.exists()
    new_test(call)
    assert call("/api/tests", good)[0] == 400  # never overwrite a test
    players = "/api/tests/club/players"
    for bad in ({"name": "", "level": "strong"}, {"name": "Bo"}, {"name": "Bo", "level": "god"},
                {"name": "ANN", "level": "strong"}, {"name": "x" * 41, "level": "strong"}):
        assert call(players, bad)[0] == 400
    assert call("/api/tests/club/sit", {"player": "p9"})[0] == 404
    assert call("/api/tests/club/sit", {"player": ["p1"]})[0] == 404
    for path in ("/api/tests/..", "/api/tests/nope", "/api/tests/club/hands/nope"):
        assert call(path)[0] == 404


# ---- advice ----

def test_advice_is_what_the_agent_does_in_real_hands():
    """Re-enter hands from one player's point of view: same probabilities, whatever the others hold."""
    agent = Agent(holdem(num_players=3), width=32, device="cpu")
    agent.net.out[-1].weight.data.normal_(0, 0.3)
    checked = 0
    for hand in record_hands(agent, None, 60, seed=1):
        steps, moves = hand["steps"], []
        for s, after in zip(steps, steps[1:]):
            if s["seat"] == 0:
                reply = advise(agent, s["holes"][0], s["boards"][0], s["button"], [1000] * 3, moves)
                assert [(o["label"], o["prob"]) for o in reply["options"]] == [
                    (o["label"], pytest.approx(o["prob"], abs=2e-3)) for o in s["options"]]
                assert all(set(x) == {"?"} for x in reply["now"]["holes"][1:])
                checked += 1
            word = s["action"].split()
            kind = {"fold": "fold", "call": "call", "check": "call"}.get(word[0], "raise")
            moves.append({"kind": kind, "amount": int(word[-1]) if kind == "raise" else 0})
    assert checked > 50


def test_advice_asks_for_what_is_missing():
    agent = Agent(holdem(num_players=2), width=32, device="cpu")
    call = {"kind": "call", "amount": 0}
    ask = lambda board, *moves, hole="AsKd": advise(agent, hole, board, 0, [1000, 1000], list(moves))  # noqa: E731
    assert ask("")["options"] and ask("")["now"]["seat"] == 0
    assert ask("", call)["options"] is None and ask("", call)["now"]["seat"] == 1
    flop = ask("", call, call)
    assert flop["need"] == 3 and flop["now"]["boards"] == [""] and flop["legal"] is None
    assert ask("2c3c", call, call)["need"] == 1
    assert ask("2c3c4c", call, call)["now"]["boards"] == ["2c3c4c"]
    over = ask("", {"kind": "raise", "amount": 1000}, call)
    assert over["now"]["done"] and over["need"] == 0 and over["now"]["boards"] == [""] and not over["now"]["rewards"]
    for bad in (lambda: ask("", hole="As"), lambda: ask("", hole="AsAs"), lambda: ask("As2c3c", call, call),
                lambda: ask("", {"kind": "raise", "amount": 11}), lambda: ask("", call, call, call),
                lambda: ask("", {"kind": "fold"}, call), lambda: advise(agent, "AsKd", "", 0, [0, 5], [])):
        with pytest.raises(ValueError):
            bad()


def test_advice_over_http(call):  # noqa: F811
    hand = {"run": "duel", "milestone": "000", "hole": "AsKd", "board": "", "button": 0,
            "stacks": [1000, 1000], "actions": []}
    status, reply = call("/api/advice", hand)
    assert status == 200 and sum(o["prob"] for o in reply["options"]) == pytest.approx(1, abs=1e-3)
    for bad in ({"hole": 5}, {"hole": "ZZZZ"}, {"stacks": [1000]}, {"stacks": "x"}, {"button": 7},
                {"actions": [1]}, {"actions": [{"kind": []}]}, {"run": "nope"}, {"stacks": [10**9, 5]}):
        assert call("/api/advice", {**hand, **bad})[0] in (400, 404)
