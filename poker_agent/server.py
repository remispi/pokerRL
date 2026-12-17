"""Local web UI: ``python -m poker_agent.server``, then open http://127.0.0.1:8000

Play against any saved agent, replay milestone gameplay, and follow, start or stop training.
Only this computer can reach it.
"""

from __future__ import annotations

import argparse
import json
import re
import secrets
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np

from poker_env import CALL, FOLD, RAISE, VecPoker

from . import train
from .model import Agent
from .snapshots import options, state

WEB = Path(__file__).parent / "web"
FILES = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
         "/style.css": ("style.css", "text/css")}
HUMAN = 0
MAX_GAMES = 50


class Problem(Exception):
    """An error worth showing to the user."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


# ---- playing ----

class Game:
    """One person in seat 0 against copies of an agent."""

    def __init__(self, agent: Agent, name: str, seed=None):
        self.agent, self.name = agent, name
        self.env = VecPoker(agent.rules, 1, seed=seed, auto_reset=False, threads=1, **agent.env_options)
        self.rng = np.random.default_rng(seed)
        self.lock = threading.Lock()
        self.hands = self.net = 0
        self.steps: list[dict] = []
        self.out = None

    def deal(self) -> dict:
        if self.out is not None and self.out.seat[0] >= 0:
            raise Problem("finish this hand first")
        self.steps = []
        self.out = self.env.reset()
        return self._continue(0)

    def act(self, kind: str, amount: int = 0) -> dict:
        if self.out is None or self.out.seat[0] != HUMAN:
            raise Problem("it is not your turn")
        kinds = {"fold": FOLD, "call": CALL, "raise": RAISE}
        if kind not in kinds or type(amount) is not int or abs(amount) > 10**9:
            raise Problem("unknown action")
        shown = len(self.steps)
        table = self.env.table(0)
        before, legal = state(table), table.legal
        try:
            self.out = self.env.step_raw(np.array([kinds[kind]]), np.array([amount]))
        except ValueError as error:
            raise Problem(str(error)) from None
        if kind == "fold":
            label = "fold"
        elif kind == "call":
            label = f"call {legal.to_call}" if legal.to_call else "check"
        elif amount == before["bets"][HUMAN] + before["stacks"][HUMAN]:
            label = f"all-in {amount}"
        else:
            label = f"raise to {amount}" if max(before["bets"]) else f"bet {amount}"
        self.steps.append({**before, "action": label, "options": None})
        return self._continue(shown)

    def _continue(self, shown: int) -> dict:
        """Let the agents act until it is the person's turn or the hand is over."""
        while self.out.seat[0] > HUMAN:
            table = self.env.table(0)
            probs = self.agent.probs(self.out.obs, self.out.mask)[0].astype(np.float64)
            amounts = self.env.raise_amounts[0]
            choice = int(self.rng.choice(len(probs), p=probs / probs.sum()))
            choices = options(table, amounts, probs)
            legal = [a for a in range(len(amounts)) if amounts[a] >= 0]
            self.steps.append({**state(table), "action": choices[legal.index(choice)]["label"],
                               "options": choices})
            self.out = self.env.step(np.array([choice]))
        table = self.env.table(0)
        now, legal, unit = state(table), table.legal, self.agent.rules.effective_min_bet
        if table.done:
            self.hands += 1
            self.net += table.rewards[HUMAN]
            self.steps.append({**now, "action": None, "options": None})
        return {
            "steps": [self._hide(s) for s in self.steps[shown:] if s["action"]],
            "now": self._hide(now),
            "legal": legal._asdict() if now["seat"] == HUMAN else None,
            "hands": self.hands, "net": self.net / unit, "agent": self.name,
        }

    @staticmethod
    def _hide(s: dict) -> dict:
        """Remove what a player at the table would not see: cards not shown down, and thoughts."""
        contesting = [p for p, x in enumerate(s["status"]) if x in ("live", "all-in")]
        shown = contesting if s["done"] and len(contesting) > 1 else []
        holes = [h if p == HUMAN or p in shown else "??" * (len(h) // 2)
                 for p, h in enumerate(s["holes"])]
        return {**{k: v for k, v in s.items() if k != "options"}, "holes": holes}

    def review(self) -> dict:
        if not self.steps or not self.steps[-1]["done"]:
            raise Problem("the hand is still running")
        return {"steps": self.steps}


# ---- runs ----

def run_folder(name: str) -> Path:
    folder = train.RUNS / name
    if not re.fullmatch(r"\w[\w .-]*", name) or not (folder / "config.json").exists():
        raise Problem("no such run", 404)
    return folder


def read_json(path: Path):
    return json.loads(path.read_text("utf-8"))


def read_metrics(folder: Path, limit: int = 400) -> list[dict]:
    path = folder / "metrics.jsonl"
    lines = []
    for text in path.read_text("utf-8").splitlines() if path.exists() else []:
        try:
            lines.append(json.loads(text))
        except ValueError:  # a line still being written
            pass
    every = max(1, len(lines) // limit)
    return [x for i, x in enumerate(lines) if "results" in x or i % every == 0 or i == len(lines) - 1]


class App:
    def __init__(self, device="cpu"):
        self.device = device
        self.games: dict[str, Game] = {}
        self.trainers: dict[str, subprocess.Popen] = {}
        self.summaries: dict[tuple, dict] = {}
        self.lock = threading.Lock()

    def running(self, folder: Path) -> bool:
        process = self.trainers.get(folder.name)
        if process is not None:
            return process.poll() is None
        return train.is_running(folder)

    def runs(self) -> list[dict]:
        folders = [f for f in train.RUNS.glob("*") if (f / "config.json").exists()]
        folders.sort(key=lambda f: (f / "config.json").stat().st_mtime, reverse=True)
        return [{"name": f.name, "running": self.running(f)} for f in folders]

    def milestones(self, folder: Path) -> list[dict]:
        out = []
        for path in sorted((folder / "milestones").glob("*.json")):
            key = (str(path), path.stat().st_mtime_ns)
            if key not in self.summaries:
                data = read_json(path)
                self.summaries[key] = {"id": path.stem, **{
                    k: data[k] for k in ("title", "hands", "seconds", "results")}}
            out.append(self.summaries[key])
        return out

    def run(self, name: str) -> dict:
        folder = run_folder(name)
        process = self.trainers.get(name)
        failed = self.last_words(name) if process is not None and process.poll() else None
        return {"name": name, "running": self.running(folder), "failed": failed,
                "stopping": (folder / train.STOP).exists(), "config": read_json(folder / "config.json"),
                "metrics": read_metrics(folder), "milestones": self.milestones(folder)}

    def milestone(self, name: str, number: str) -> dict:
        path = run_folder(name) / "milestones" / f"{number}.json"
        if not re.fullmatch(r"[0-9]+", number) or not path.exists():
            raise Problem("no such milestone", 404)
        return read_json(path)

    def new_game(self, body: dict) -> dict:
        name, number = str(body.get("run")), str(body.get("milestone"))
        data = self.milestone(name, number)
        agent = Agent.load(run_folder(name) / "milestones" / f"{number}.pt", self.device)
        game, key = Game(agent, data["title"]), secrets.token_hex(8)
        with self.lock:
            while len(self.games) >= MAX_GAMES:
                self.games.pop(next(iter(self.games)))
            self.games[key] = game
        with game.lock:
            return {"game": key, **game.deal()}

    def game(self, key: str) -> Game:
        if key not in self.games:
            raise Problem("this game has ended: start a new one", 404)
        return self.games[key]

    def start_training(self, body: dict) -> dict:
        name = str(body.get("name", "")).strip()
        if not re.fullmatch(r"\w[\w .-]{0,60}", name) or name.endswith("."):
            raise Problem("give the run a name made of letters, digits, spaces, dashes or dots")
        try:
            minutes = float(body.get("minutes"))
            players, stack = int(body.get("players", 2)), int(body.get("stack", 100))
        except (TypeError, ValueError):
            raise Problem("minutes, players and stack must be numbers") from None
        if not 0 < minutes <= 10_000 or not 2 <= players <= 10 or not 2 <= stack <= 10_000:
            raise Problem("use 2-10 players, 2-10,000 big blinds and a positive number of minutes")
        resume = bool(body.get("resume"))
        with self.lock:
            if any(run["running"] for run in self.runs()):
                raise Problem("another run is still training: stop it first")
            folder = train.RUNS / name
            command = [sys.executable, "-m", "poker_agent.train", "--name", name, "--hands", str(10**12)]
            if resume:
                metrics = read_metrics(run_folder(name))
                done = metrics[-1]["seconds"] / 60 if metrics else 0
                command += ["--resume", "--minutes", str(round(done + minutes, 2))]
            elif (folder / "config.json").exists():
                raise Problem("a run with this name already exists")
            else:
                command += ["--minutes", str(minutes), "--players", str(players), "--stack", str(stack)]
            folder.mkdir(parents=True, exist_ok=True)
            with open(folder / "log.txt", "a", encoding="utf-8") as log:
                self.trainers[name] = subprocess.Popen(  # keeps going if the UI is closed
                    command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        return {"name": name}

    def training_state(self, name: str) -> dict:
        """Whether a run started here is up yet, or why it failed."""
        process = self.trainers.get(name)
        if process is None:
            raise Problem("no such run", 404)
        if process.poll():
            raise Problem(f"training failed: {self.last_words(name)}")
        return {"ready": (train.RUNS / name / "config.json").exists()}

    @staticmethod
    def last_words(name: str) -> str:
        log = (train.RUNS / name / "log.txt").read_text("utf-8", errors="replace").strip().splitlines()
        return log[-1] if log else "no message"

    def stop_training(self, body: dict) -> dict:
        folder = run_folder(str(body.get("name")))
        if not self.running(folder):
            raise Problem("this run is not training")
        (folder / train.STOP).touch()
        return {"name": folder.name}

    def get(self, parts):
        match parts:
            case ["runs"]:
                return self.runs()
            case ["runs", name]:
                return self.run(name)
            case ["runs", name, "milestones", number]:
                return self.milestone(name, number)
            case ["train", name]:
                return self.training_state(name)
            case ["games", key, "review"]:
                game = self.game(key)
                with game.lock:
                    return game.review()
        raise Problem("not found", 404)

    def post(self, parts, body):
        match parts:
            case ["games"]:
                return self.new_game(body)
            case ["games", key, "deal"]:
                game = self.game(key)
                with game.lock:
                    return game.deal()
            case ["games", key, "act"]:
                game = self.game(key)
                with game.lock:
                    return game.act(str(body.get("kind")), body.get("amount", 0))
            case ["train"]:
                return self.start_training(body)
            case ["train", "stop"]:
                return self.stop_training(body)
        raise Problem("not found", 404)


class Handler(BaseHTTPRequestHandler):
    app: App

    def _send(self, status, content, kind):
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def _check_origin(self):
        """Refuse other websites: they could reach this server through the user's browser."""
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        if self.headers.get("Host") not in hosts or (
                origin is not None and origin not in {f"http://{h}" for h in hosts}):
            raise Problem("only available from this computer", 403)

    def _answer(self, make):
        try:
            self._check_origin()
            status, result = 200, make()
        except Problem as problem:
            status, result = problem.status, {"error": str(problem)}
        except Exception as error:  # report it in the page instead of dropping the connection
            print(f"{self.path}: {error!r}", file=sys.stderr, flush=True)
            status, result = 500, {"error": f"{type(error).__name__}: {error}"}
        self._send(status, json.dumps(result).encode(), "application/json")

    def _parts(self):
        return [unquote(x) for x in urlsplit(self.path).path.split("/")[2:]]

    def do_GET(self):
        if self.path in FILES:
            name, kind = FILES[self.path]
            self._send(200, (WEB / name).read_bytes(), kind)
        elif self.path.startswith("/api/"):
            self._answer(lambda: self.app.get(self._parts()))
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        def make():
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 <= length <= 10_000 or self.headers.get("Content-Type") != "application/json":
                raise Problem("expected a small JSON body")
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                raise Problem("invalid JSON") from None
            if not self.path.startswith("/api/") or not isinstance(body, dict):
                raise Problem("not found", 404)
            return self.app.post(self._parts(), body)

        self._answer(make)

    def log_message(self, format, *args):
        pass


def make_server(port: int = 8000, device: str = "cpu") -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"app": App(device)})
    return ThreadingHTTPServer(("127.0.0.1", port), handler)


def main():
    parser = argparse.ArgumentParser(description="Web UI for playing, replays and training.")
    parser.add_argument("--port", type=int, default=8000)
    server = make_server(parser.parse_args().port)
    print(f"Open http://127.0.0.1:{server.server_address[1]}  (Ctrl+C to quit)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
