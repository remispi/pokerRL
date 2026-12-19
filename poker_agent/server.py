"""Local web UI: ``python -m poker_agent.server``, then open http://127.0.0.1:8000

Play against any saved agent, get its advice on a hand, test it against people, replay milestone
gameplay, and follow, start or stop training.
Only this computer can reach it.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import re
import secrets
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np

from poker_env import CALL, FOLD, RAISE, Table, VecPoker

from . import exploit, humans, screen, train
from .advice import advise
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
        self.lock = threading.RLock()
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
        now = state(table)
        if table.done:
            self.hands += 1
            self.net += table.rewards[HUMAN]
            self.steps.append({**now, "action": None, "options": None})
        self._save()
        return self.reply(shown)

    def _save(self):
        """Called whenever it is the person's turn or the hand is over."""

    def reply(self, shown: int = 0) -> dict:
        table = self.env.table(0)
        now, legal, unit = state(table), table.legal, self.agent.rules.effective_min_bet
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


class TestGame(Game):
    """A game that counts: every hand is saved, and can be continued after a restart."""

    def __init__(self, test: humans.HumanTest, player: str):
        super().__init__(test.agent, test.config["title"])
        self.test, self.player = test, player
        self.hands, self.net = test.total(player)
        self.id = None
        saved = test.progress(player)
        if saved:
            self.id, self.steps = saved["id"], saved["steps"]
            self.out = self.env.load([Table._from_row(
                self.agent.rules, np.array(saved["row"], dtype=np.int32),
                np.array([saved["rng"]], dtype=np.uint64))])

    @property
    def playing(self) -> bool:
        return self.out is not None and self.out.seat[0] >= 0

    def deal(self) -> dict:
        if not self.playing:
            self.id = humans.new_id()
        return super().deal()

    def _save(self):
        if self.steps and self.steps[-1]["done"]:
            self.test.finish(self.player, self.id, self.steps)
        else:
            self.test.save_progress(self.player, {
                "id": self.id, "steps": self.steps, "row": self.env._S[0].tolist(),
                "rng": int(self.env._rng[0])})

    def review(self) -> dict:
        raise Problem("hands of a test can only be reviewed in its results")


# ---- runs ----

def run_folder(name: str) -> Path:
    folder = train.RUNS / name
    if (not re.fullmatch(r"\w[\w .-]{0,60}", name) or name.endswith((".", " "))
            or not (folder / "config.json").exists()):
        raise Problem("no such run", 404)
    return folder


def exploit_folder(name: str) -> Path:
    folder = exploit.EXPLOITS / name
    if not exploit.valid_name(name) or not (folder / "config.json").exists():
        raise Problem("no such exploit run", 404)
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
    return [x for i, x in enumerate(lines)
            if "results" in x or "sampled" in x or i % every == 0 or i == len(lines) - 1]


class App:
    def __init__(self, device="cpu"):
        self.device = device
        self.games: dict[str, Game] = {}
        self.trainers: dict[str, subprocess.Popen] = {}
        self.exploiters: dict[str, subprocess.Popen] = {}
        self.summaries: dict[tuple, dict] = {}
        self.tests: dict[str, humans.HumanTest] = {}
        self.advisers: dict[tuple, Agent] = {}
        self.latest_screen: dict | None = None
        self.screen_seq = 0
        self.lock = threading.RLock()

    def running(self, folder: Path) -> bool:
        with self.lock:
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
            with self.lock:
                summary = self.summaries.get(key)
            if summary is None:
                data = read_json(path)
                summary = {"id": path.stem, **{
                    k: data[k] for k in ("title", "hands", "seconds", "results")}}
                with self.lock:
                    self.summaries[key] = summary
            out.append(summary)
        return out

    def run(self, name: str) -> dict:
        folder = run_folder(name)
        with self.lock:
            process = self.trainers.get(name)
        failed = self.last_words(name) if process is not None and process.poll() else None
        return {"name": name, "running": self.running(folder), "failed": failed,
                "stopping": (folder / train.STOP).exists(), "config": read_json(folder / "config.json"),
                "metrics": read_metrics(folder), "milestones": self.milestones(folder)}

    def milestone(self, name: str, number: str) -> dict:
        folder = run_folder(name)
        if not re.fullmatch(r"[0-9]+", number):
            raise Problem("no such milestone", 404)
        path = folder / "milestones" / f"{number}.json"
        if not path.exists():
            raise Problem("no such milestone", 404)
        return read_json(path)

    def new_game(self, body: dict) -> dict:
        name, number = str(body.get("run")), str(body.get("milestone"))
        data = self.milestone(name, number)
        agent = Agent.load(run_folder(name) / "milestones" / f"{number}.pt", self.device)
        game = Game(agent, data["title"])
        with self.lock:
            key = self._seat(game)
        with game.lock:
            return {"game": key, **game.deal()}

    def _seat(self, game: Game) -> str:
        key = secrets.token_hex(8)
        while len(self.games) >= MAX_GAMES:
            self.games.pop(next(iter(self.games)))
        self.games[key] = game
        return key

    # ---- advice ----

    def _load_adviser(self, name: str, number: str) -> Agent:
        self.milestone(name, number)  # checks the names
        path = run_folder(name) / "milestones" / f"{number}.pt"
        key = (str(path), path.stat().st_mtime_ns)
        with self.lock:
            agent = self.advisers.pop(key, None)
            if agent is not None:
                self.advisers[key] = agent
                return agent
        loaded = Agent.load(path, self.device)
        with self.lock:
            agent = self.advisers.pop(key, None)
            if agent is None:
                while len(self.advisers) >= 4:
                    self.advisers.pop(next(iter(self.advisers)))
                self.advisers[key] = loaded
                return loaded
            self.advisers[key] = agent
            return agent

    def advice(self, body: dict) -> dict:
        name, number = str(body.get("run")), str(body.get("milestone"))
        adviser = self._load_adviser(name, number)
        hole, board, button, stacks, actions = (
            body.get(k) for k in ("hole", "board", "button", "stacks", "actions"))
        whole = lambda x: type(x) is int and 0 <= x <= 10**8  # noqa: E731
        if not (isinstance(hole, str) and isinstance(board, str) and whole(button)
                and isinstance(stacks, list) and all(map(whole, stacks))
                and isinstance(actions, list) and len(actions) <= 200
                and all(isinstance(a, dict) and whole(a.get("amount", 0)) for a in actions)):
            raise Problem("describe the hand with your cards, the board, the stacks and the moves")
        moves = [{"kind": a.get("kind"), "amount": a.get("amount", 0)} for a in actions]
        try:
            return advise(adviser, hole, board, button, stacks, moves)
        except (ValueError, KeyError, IndexError) as error:
            raise Problem(str(error)) from None

    # ---- screen reading ----

    def screen_status(self) -> dict:
        try:
            host = screen.ollama_url()
        except ValueError as err:
            return {
                "ollama_ok": False,
                "host": None,
                "models": [],
                "selected_model": None,
                "error": str(err),
                "monitors": screen.list_monitors(),
                "windows": screen.list_windows(),
            }
        models, error = [], None
        try:
            models = screen.list_ollama_models(host)
        except RuntimeError as err:
            error = str(err)
        return {
            "ollama_ok": error is None,
            "host": host,
            "models": models,
            "selected_model": screen.pick_vision_model(models) if models else None,
            "error": error,
            "monitors": screen.list_monitors(),
            "windows": screen.list_windows(),
        }

    def analyze_screen(self, body: dict) -> dict:
        agent = None
        if body.get("run") and body.get("milestone"):
            agent = self._load_adviser(str(body["run"]), str(body["milestone"]))
        big_blind = body.get("big_blind")
        if big_blind is not None:
            if isinstance(big_blind, bool):
                raise Problem("big_blind must be a positive number")
            try:
                big_blind = float(big_blind)
            except (TypeError, ValueError):
                raise Problem("big_blind must be a positive number") from None
            if not 0 < big_blind <= 10**8:
                raise Problem("big_blind must be positive")
        model = str(body["model"]).strip() if body.get("model") else None
        host = str(body["host"]).strip() if body.get("host") else None

        image_b64 = body.get("image")
        if image_b64 is not None:
            if not isinstance(image_b64, str) or not image_b64.strip():
                raise Problem("image must be a base64 string or data URL")
            raw_b64 = image_b64.split(",", 1)[1] if image_b64.startswith("data:") and "," in image_b64 else image_b64
            try:
                raw_bytes = base64.b64decode(raw_b64, validate=True)
            except binascii.Error:
                raise Problem("invalid base64 image") from None
            try:
                png, _ = screen.prepare_image(raw_bytes)
            except ValueError as err:
                raise Problem(str(err)) from None
        else:
            monitor = body.get("monitor", 1)
            hwnd = body.get("hwnd")
            window_title = body.get("window_title")
            if type(monitor) is not int or monitor < 0:
                raise Problem("monitor must be a non-negative integer")
            if hwnd is not None and type(hwnd) is not int:
                raise Problem("hwnd must be an integer")
            if window_title is not None and not isinstance(window_title, str):
                raise Problem("window_title must be text")
            try:
                png, _ = screen.capture_image(monitor=monitor, hwnd=hwnd, window_title=window_title)
            except ValueError as err:
                raise Problem(str(err)) from None

        try:
            result = screen.analyze_image(png, model=model, host=host, agent=agent, big_blind=big_blind)
        except ValueError as err:
            raise Problem(str(err)) from None
        except RuntimeError as err:
            raise Problem(str(err), 503) from None

        with self.lock:
            self.screen_seq += 1
            entry = {
                **result,
                "seq": self.screen_seq,
                "time": time.time(),
                "image": "data:image/png;base64," + base64.b64encode(png).decode("ascii"),
            }
            self.latest_screen = entry
            return entry

    # ---- tests against people ----

    def test(self, name: str) -> humans.HumanTest:
        with self.lock:
            if name not in self.tests:
                folder = humans.FOLDER / name
                if not humans.valid_name(name) or not (folder / "test.json").exists():
                    raise Problem("no such test", 404)
                self.tests[name] = humans.HumanTest(folder)
            return self.tests[name]

    def list_tests(self) -> list[str]:
        files = sorted(humans.FOLDER.glob("*/test.json"), key=lambda f: f.stat().st_mtime, reverse=True)
        return [f.parent.name for f in files]

    def new_test(self, body: dict) -> dict:
        name, target = str(body.get("name", "")).strip(), body.get("target")
        if not humans.valid_name(name):
            raise Problem("give the test a name made of letters, digits, spaces, dashes or dots")
        if type(target) is not int or not 2 <= target <= 1_000_000:
            raise Problem("choose between 2 and 1,000,000 hands per level")
        run, number = str(body.get("run")), str(body.get("milestone"))
        data = self.milestone(run, number)
        with self.lock:
            if (humans.FOLDER / name).exists():
                raise Problem("a test with this name already exists")
            self.tests[name] = humans.HumanTest.create(
                name, run_folder(run) / "milestones" / f"{number}.pt",
                {"run": run, "milestone": number, "title": data["title"], "target": target})
        return {"name": name}

    def new_player(self, test: str, body: dict) -> dict:
        name, level = " ".join(str(body.get("name", "")).split()), body.get("level")
        note = " ".join(str(body.get("note") or "").split())
        if not 1 <= len(name) <= 40 or not name.isprintable() or len(note) > 200:
            raise Problem("the name must have 1 to 40 characters, the note at most 200")
        if level not in humans.LEVELS:
            raise Problem("choose a level")
        try:
            return {"id": self.test(test).add_player(name, level, note)}
        except ValueError as error:
            raise Problem(str(error)) from None

    def sit(self, name: str, body: dict) -> dict:
        """Take a seat in a test, back in the same hand if one was left unfinished."""
        test, player = self.test(name), body.get("player")
        if not isinstance(player, str) or player not in test.players:
            raise Problem("no such player", 404)
        with self.lock:
            key = next((k for k, g in self.games.items() if isinstance(g, TestGame)
                        and g.test is test and g.player == player), None)
            if key is None:  # one game per player, however many windows are open
                key = self._seat(TestGame(test, player))
            game = self.games[key]
        with game.lock:
            return {"game": key, **(game.reply() if game.playing else game.deal())}

    def test_hand(self, name: str, hand: str) -> dict:
        test = self.test(name)
        if hand not in test.offsets:
            raise Problem("no such hand", 404)
        return test.hand(hand)

    def game(self, key: str) -> Game:
        with self.lock:
            if key not in self.games:
                raise Problem("this game has ended: start a new one", 404)
            return self.games[key]

    def start_training(self, body: dict) -> dict:
        name = str(body.get("name", "")).strip()
        if not exploit.valid_name(name):
            raise Problem("give the run a name made of letters, digits, spaces, dashes or dots")
        raw_minutes = body.get("minutes")
        raw_players = body.get("players", 2)
        raw_stack = body.get("stack", 100)
        if any(isinstance(v, bool) for v in (raw_minutes, raw_players, raw_stack)):
            raise Problem("minutes, players and stack must be numbers")
        try:
            minutes = float(raw_minutes)
            players, stack = int(raw_players), int(raw_stack)
        except (TypeError, ValueError):
            raise Problem("minutes, players and stack must be numbers") from None
        if not 0 < minutes <= 10_000 or not 2 <= players <= 10 or not 2 <= stack <= 10_000:
            raise Problem("use 2-10 players, 2-10,000 big blinds and a positive number of minutes")
        resume = bool(body.get("resume"))
        with self.lock:
            if any(run["running"] for run in self.runs()):
                raise Problem("another run is still training: stop it first")
            if any(e["running"] for e in self.exploits()):
                raise Problem("an exploiter is still running: stop it first")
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
        with self.lock:
            process = self.trainers.get(name)
        if process is None:
            raise Problem("no such run", 404)
        if process.poll():
            raise Problem(f"training failed: {self.last_words(name)}")
        return {"ready": (train.RUNS / name / "config.json").exists()}

    @staticmethod
    def last_words(name: str) -> str:
        log_path = train.RUNS / name / "log.txt"
        log = log_path.read_text("utf-8", errors="replace").strip().splitlines() if log_path.exists() else []
        return log[-1] if log else "no message"

    def stop_training(self, body: dict) -> dict:
        folder = run_folder(str(body.get("name")))
        if not self.running(folder):
            raise Problem("this run is not training")
        (folder / train.STOP).touch()
        return {"name": folder.name}

    # ---- exploitability ----

    def exploit_running(self, folder: Path) -> bool:
        with self.lock:
            process = self.exploiters.get(folder.name)
        if process is not None:
            return process.poll() is None
        return exploit.is_running(folder)

    def exploits(self) -> list[dict]:
        folders = [f for f in exploit.EXPLOITS.glob("*") if (f / "config.json").exists()]
        folders.sort(key=lambda f: (f / "config.json").stat().st_mtime, reverse=True)
        out = []
        for f in folders:
            try:
                config = read_json(f / "config.json")
            except (FileNotFoundError, ValueError):
                continue
            rep_path = f / "report.json"
            summary = None
            if rep_path.exists():
                try:
                    rep = read_json(rep_path)
                    summary = {k: rep.get(k) for k in ("status", "hands", "seconds", "sampled", "greedy")}
                except (FileNotFoundError, ValueError):
                    pass
            out.append({
                "name": f.name,
                "running": self.exploit_running(f),
                "stopping": (f / train.STOP).exists(),
                "config": config,
                "summary": summary,
            })
        return out

    def exploit_detail(self, name: str) -> dict:
        folder = exploit_folder(name)
        with self.lock:
            process = self.exploiters.get(name)
        failed = None
        if process is not None and process.poll():
            log_path = folder / "log.txt"
            lines = log_path.read_text("utf-8", errors="replace").strip().splitlines() if log_path.exists() else []
            failed = lines[-1] if lines else "no message"
        rep_path = folder / "report.json"
        report = None
        if rep_path.exists():
            try:
                report = read_json(rep_path)
            except (FileNotFoundError, ValueError):
                report = None
        return {
            "name": name,
            "running": self.exploit_running(folder),
            "stopping": (folder / train.STOP).exists(),
            "failed": failed,
            "config": read_json(folder / "config.json"),
            "metrics": read_metrics(folder),
            "report": report,
        }

    def start_exploit(self, body: dict) -> dict:
        raw_minutes = body.get("minutes")
        if isinstance(raw_minutes, bool):
            raise Problem("minutes must be a number")
        try:
            minutes = float(raw_minutes)
        except (TypeError, ValueError):
            raise Problem("minutes must be a number") from None
        if not 0 < minutes <= 10_000:
            raise Problem("use a positive number of minutes up to 10,000")
        resume = bool(body.get("resume"))
        with self.lock:
            if any(run["running"] for run in self.runs()):
                raise Problem("another run is still training: stop it first")
            if any(e["running"] for e in self.exploits()):
                raise Problem("an exploiter is still running: stop it first")
            if resume:
                name = str(body.get("name", "")).strip()
                folder = exploit_folder(name)
                metrics = read_metrics(folder)
                done = metrics[-1]["seconds"] / 60 if metrics else 0
                command = [sys.executable, "-m", "poker_agent.exploit", "--name", name,
                           "--hands", str(10**12), "--resume", "--minutes", str(round(done + minutes, 2))]
            else:
                run, number = str(body.get("run") or "").strip(), str(body.get("milestone") or "").strip()
                if not run or not number:
                    raise Problem("choose a run and milestone to exploit")
                self.milestone(run, number)  # validates run & milestone
                name = str(body.get("name") or f"{run}-{number}").strip()
                if not exploit.valid_name(name):
                    raise Problem("give the exploit run a name made of letters, digits, spaces, dashes or dots")
                folder = exploit.EXPLOITS / name
                if (folder / "config.json").exists():
                    raise Problem("an exploit run with this name already exists")
                command = [sys.executable, "-m", "poker_agent.exploit", "--name", name,
                           "--run", run, "--milestone", number, "--hands", str(10**12),
                           "--minutes", str(minutes)]
            folder.mkdir(parents=True, exist_ok=True)
            with open(folder / "log.txt", "a", encoding="utf-8") as log:
                self.exploiters[name] = subprocess.Popen(
                    command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        return {"name": name}

    def stop_exploit(self, body: dict) -> dict:
        folder = exploit_folder(str(body.get("name", "")))
        if not self.exploit_running(folder):
            raise Problem("this exploit run is not running")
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
            case ["tests"]:
                return self.list_tests()
            case ["tests", name]:
                return self.test(name).report()
            case ["tests", name, "hands", hand]:
                return self.test_hand(name, hand)
            case ["games", key, "review"]:
                game = self.game(key)
                with game.lock:
                    return game.review()
            case ["screen", "status"]:
                return self.screen_status()
            case ["screen", "latest"]:
                with self.lock:
                    return {"result": self.latest_screen}
            case ["exploits"]:
                return self.exploits()
            case ["exploits", name]:
                return self.exploit_detail(name)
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
            case ["advice"]:
                return self.advice(body)
            case ["screen", "analyze"]:
                return self.analyze_screen(body)
            case ["tests"]:
                return self.new_test(body)
            case ["tests", name, "players"]:
                return self.new_player(name, body)
            case ["tests", name, "sit"]:
                return self.sit(name, body)
            case ["train"]:
                return self.start_training(body)
            case ["train", "stop"]:
                return self.stop_training(body)
            case ["exploits"]:
                return self.start_exploit(body)
            case ["exploits", "stop"]:
                return self.stop_exploit(body)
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
        route = urlsplit(self.path).path
        if route in FILES:
            name, kind = FILES[route]
            self._send(200, (WEB / name).read_bytes(), kind)
        elif route.startswith("/api/"):
            self._answer(lambda: self.app.get(self._parts()))
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        def make():
            route = urlsplit(self.path).path
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                raise Problem("invalid Content-Length") from None
            limit = 15_000_000 if route == "/api/screen/analyze" else 10_000
            media_type = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if not 0 <= length <= limit or media_type != "application/json":
                raise Problem("expected a small JSON body")
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                raise Problem("invalid JSON") from None
            if not route.startswith("/api/") or not isinstance(body, dict):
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
