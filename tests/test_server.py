"""The web server, spoken to over HTTP like the page does."""

import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

pytest.importorskip("torch")

from poker_agent import server as web  # noqa: E402
from poker_agent import train as training  # noqa: E402
from poker_agent.model import Agent  # noqa: E402
from poker_env import holdem  # noqa: E402


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    folder = tmp_path_factory.mktemp("runs")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(training, "RUNS", folder)
        patch.setattr(training, "MILESTONES", [0])
        for name, players in (("duel", 2), ("ring", 5)):
            training.Trainer(holdem(num_players=players), training.Config(
                name=name, hands=200, tables=64, steps=16, carry=8, batch=256, width=32,
                device="cpu")).run()
        yield folder


@pytest.fixture
def call(runs):
    server = web.make_server(0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def request(path, body=None, headers=None, raw=False):
        data = None if body is None else json.dumps(body).encode()
        head = {"Content-Type": "application/json"} if body is not None else {}
        try:
            with urllib.request.urlopen(urllib.request.Request(
                    base + path, data, {**head, **(headers or {})})) as reply:
                content = reply.read()
                return reply.status, content if raw else json.loads(content)
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    yield request
    server.shutdown()
    server.server_close()


def test_pages_and_runs(call):
    for path in ("/", "/app.js", "/style.css"):
        assert call(path, raw=True)[0] == 200
    status, listed = call("/api/runs")
    assert {r["name"] for r in listed} == {"duel", "ring"} and not any(r["running"] for r in listed)
    run = call("/api/runs/duel")[1]
    assert run["milestones"][0]["title"] == "Untrained" and run["metrics"][0]["results"]
    data = call("/api/runs/duel/milestones/000")[1]
    assert len(data["games"]["against itself"]) == 8


@pytest.mark.parametrize("run", ["duel", "ring"])
def test_playing_hides_the_agents_cards(call, run):
    status, reply = call("/api/games", {"run": run, "milestone": "000"})
    key, rng, net = reply["game"], np.random.default_rng(0), 0
    for hand in range(25):
        while not reply["now"]["done"]:
            for s in (*reply["steps"], reply["now"]):
                assert "options" not in s and "?" not in s["holes"][0]
                assert all(set(x) == {"?"} for x in s["holes"][1:])
            assert call(f"/api/games/{key}/review")[0] == 400  # not before the hand is over
            legal, roll = reply["legal"], rng.random()
            if legal["max_raise_to"] and roll < 0.3:
                move = {"kind": "raise", "amount": int(rng.integers(
                    legal["min_raise_to"], legal["max_raise_to"] + 1))}
            else:
                move = {"kind": "fold" if legal["can_fold"] and roll < 0.4 else "call"}
            status, reply = call(f"/api/games/{key}/act", move)
            assert status == 200, reply
        now = reply["now"]
        net += now["rewards"][0]
        contesting = [p for p, x in enumerate(now["status"]) if x in ("live", "all-in")]
        for p in range(1, len(now["holes"])):
            assert ("?" in now["holes"][p]) == (p not in contesting or len(contesting) == 1)
        assert reply["hands"] == hand + 1 and reply["net"] == pytest.approx(net / 10)
        steps = call(f"/api/games/{key}/review")[1]["steps"]
        assert not any("?" in x for s in steps for x in s["holes"])
        assert all(s["options"] for s in steps[:-1] if s["seat"] != 0)
        status, reply = call(f"/api/games/{key}/deal", {})


def test_bad_moves_are_refused(call):
    reply = call("/api/games", {"run": "duel", "milestone": "000"})[1]
    key = reply["game"]
    for _ in range(20):
        if not reply["now"]["done"]:
            break
        status, reply = call(f"/api/games/{key}/deal", {})
        assert status == 200
    assert not reply["now"]["done"]
    act = f"/api/games/{key}/act"
    for move in ({"kind": "raise", "amount": 1}, {"kind": "raise", "amount": 10**12},
                 {"kind": "raise", "amount": "50"}, {"kind": "shove"}, {}):
        assert call(act, move)[0] == 400
    assert call(f"/api/games/{key}/deal", {})[0] == 400
    assert call("/api/games/nope/act", {"kind": "call"})[0] == 404


def test_paths_stay_inside_the_runs_folder(call, runs):
    for path in ("/api/runs/..%2f..", "/api/runs/duel/milestones/..%2f..%2fconfig", "/api/runs/%2e%2e",
                 "/api/nothing"):
        assert call(path)[0] == 404


def test_other_websites_are_refused(call):
    assert call("/api/runs", headers={"Origin": "http://evil.example"})[0] == 403
    assert call("/api/runs", headers={"Host": "evil.example"})[0] == 403
    assert call("/api/train", {"name": "x", "minutes": 1}, {"Content-Type": "text/plain"})[0] == 400


def test_training_controls(call, runs, monkeypatch):
    started = []

    class Process:
        def __init__(self, command, **_):
            started.append(command)

        def poll(self):
            return None if len(started) == 1 else 0

    monkeypatch.setattr(web.subprocess, "Popen", Process)
    for bad in ({"name": "../x", "minutes": 1}, {"name": "x", "minutes": 0}, {"name": "x"},
                {"name": "x", "minutes": 1, "players": 11}, {"name": "duel", "minutes": 1}):
        assert call("/api/train", bad)[0] == 400
    assert call("/api/train/stop", {"name": "duel"})[0] == 400
    assert call("/api/train", {"name": "duel", "minutes": 5, "resume": True})[0] == 200
    parsed = []
    monkeypatch.setattr(training, "Trainer", lambda *a: parsed.append(a) or type("T", (), {"run": int}))
    training.main(started[0][3:])  # the trainer understands the command
    assert parsed[0][1].name == "duel" and parsed[0][1].minutes >= 5 and parsed[0][2]
    assert call("/api/train/duel")[1] == {"ready": True}
    assert "still training" in call("/api/train", {"name": "new", "minutes": 5})[1]["error"]
    assert call("/api/train/stop", {"name": "duel"})[0] == 200
    assert (runs / "duel" / training.STOP).exists()
    (runs / "duel" / training.STOP).unlink()


def test_a_run_that_fails_to_start_says_why(call, runs, monkeypatch):
    real = web.subprocess.Popen
    monkeypatch.setattr(web.subprocess, "Popen", lambda command, **kw: real(
        [command[0], "-c", "print('out of memory'); raise SystemExit(1)"], **kw))
    assert call("/api/train", {"name": "broken", "minutes": 1.5})[0] == 200
    for _ in range(100):
        status, reply = call("/api/train/broken")
        if status != 200:
            break
        time.sleep(0.1)
    assert status == 400 and "out of memory" in reply["error"]


def test_agents_play_at_their_probabilities():
    """What the page reports as the agent's chances is what it actually does."""
    rules = holdem(num_players=2)
    agent = Agent(rules, width=32, device="cpu")
    bias = agent.net.out[-1].bias.data
    bias[:] = bias.new_tensor([0, 1, 0, 0, 0, -1])
    game = web.Game(agent, "test", seed=0)
    seen, expected = {}, {}
    for _ in range(600):
        reply = game.deal()
        while not reply["now"]["done"]:
            reply = game.act("call")
        for s in game.steps:
            if s["options"] and s["street"] == 0:
                seen[s["action"]] = seen.get(s["action"], 0) + 1
                for o in s["options"]:
                    expected[o["label"]] = expected.get(o["label"], 0) + o["prob"]
    for label, count in expected.items():
        if count > 30:
            assert seen.get(label, 0) == pytest.approx(count, abs=4 * count**0.5)


def test_http_header_query_and_input_validation(call, monkeypatch):
    # Accept Content-Type with charset parameter and query strings on static/API routes.
    assert call("/?v=1", raw=True)[0] == 200
    assert call("/api/advice", {"hole": "AsKd"}, {"Content-Type": "application/json; charset=utf-8"})[0] in (400, 404)
    # Malformed Content-Length returns 400 (not 500).
    assert call("/api/train", {"name": "x", "minutes": 1}, {"Content-Length": "abc"})[0] == 400
    # Boolean numbers are rejected.
    assert call("/api/train", {"name": "boolrun", "minutes": True})[0] == 400
    assert call("/api/train", {"name": "boolrun", "minutes": 1, "players": True})[0] == 400
    assert call("/api/exploits", {"run": "duel", "milestone": "000", "minutes": True})[0] == 400
    assert call("/api/screen/analyze", {"big_blind": True})[0] == 400
    # Remote OLLAMA_HOST degrades screen status cleanly instead of raising 500.
    monkeypatch.setenv("OLLAMA_HOST", "https://remote.example")
    monkeypatch.setattr(web.screen, "list_monitors", lambda: [])
    monkeypatch.setattr(web.screen, "list_windows", lambda: [])
    status, payload = call("/api/screen/status")
    assert status == 200 and not payload["ollama_ok"] and "local" in payload["error"].lower()
