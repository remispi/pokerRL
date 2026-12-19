"""Tests of one frozen agent against people of different strengths.

Each test is a folder in ``human_tests/``: the agent as it was when the test began, the players, and
every hand with all the cards. A hand in progress is saved after each move, so nobody can escape a
bad one by closing the page or restarting the server.
"""

from __future__ import annotations

import json
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from .luck import Luck
from .model import Agent

FOLDER = Path("human_tests")
LEVELS = {"beginner": "Beginner", "regular": "Regular", "strong": "Strong"}


def write_json(path: Path, data) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data), "utf-8")
    temporary.replace(path)


def summarise(hands: list[dict], unit: int) -> dict:
    """The players' winnings in big blinds per 100 hands, with 95% margins of error."""
    out = {"hands": len(hands), "raw": None, "adjusted": None}
    if len(hands) > 1:
        for key, field in (("raw", "won"), ("adjusted", "adjusted")):
            x = np.array([h[field] for h in hands]) * 100 / unit
            out[key] = [float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))]
    return out


class HumanTest:
    def __init__(self, folder: Path):
        self.folder = folder
        self.lock = threading.RLock()
        self._luck_lock = threading.Lock()
        self.config = json.loads((folder / "test.json").read_text("utf-8"))
        path = folder / "players.json"
        self.players: dict[str, dict] = json.loads(path.read_text("utf-8")) if path.exists() else {}
        self.agent = Agent.load(folder / "agent.pt", "cpu")
        self.luck = Luck(self.agent.rules)
        self.hands: list[dict] = []  # everything but the steps, which stay on disk
        self.offsets: dict[str, int] = {}
        path = folder / "hands.jsonl"
        if path.exists():
            at = 0
            for line in path.read_bytes().splitlines(keepends=True):
                try:
                    self._index(json.loads(line), at)
                except ValueError:  # cut short by a crash; that hand is still in unfinished/
                    pass
                at += len(line)

    @classmethod
    def create(cls, name: str, source: Path, about: dict) -> "HumanTest":
        folder = FOLDER / name
        folder.mkdir(parents=True)
        shutil.copyfile(source, folder / "agent.pt")  # later training cannot change it
        write_json(folder / "test.json", {"name": name, "created": time.time(), **about})
        return cls(folder)

    def _index(self, hand: dict, at: int):
        if hand["id"] not in self.offsets:
            self.offsets[hand["id"]] = at
            self.hands.append({k: v for k, v in hand.items() if k != "steps"})

    # ---- players ----

    def add_player(self, name: str, level: str, note: str) -> str:
        with self.lock:
            if any(p["name"].casefold() == name.casefold() for p in self.players.values()):
                raise ValueError("there is already a player with this name")
            key = f"p{len(self.players) + 1}"
            players = {**self.players, key: {"name": name, "level": level, "note": note}}
            write_json(self.folder / "players.json", players)
            self.players = players
            return key

    def total(self, player: str) -> tuple[int, int]:
        mine = [h["won"] for h in self.hands if h["player"] == player]
        return len(mine), sum(mine)

    # ---- hands ----

    def _unfinished(self, player: str) -> Path:
        return self.folder / "unfinished" / f"{player}.json"

    def save_progress(self, player: str, data: dict):
        with self.lock:
            path = self._unfinished(player)
            path.parent.mkdir(exist_ok=True)
            write_json(path, data)

    def progress(self, player: str) -> dict | None:
        with self.lock:
            path = self._unfinished(player)
            data = json.loads(path.read_text("utf-8")) if path.exists() else None
            return None if data and data["id"] in self.offsets else data

    def finish(self, player: str, hand_id: str, steps: list[dict]):
        with self._luck_lock:
            adjusted = self.luck.adjust(steps)
        hand = {"id": hand_id, "player": player, "time": time.time(), "won": steps[-1]["rewards"][0],
                "adjusted": adjusted, "steps": steps}
        with self.lock, open(self.folder / "hands.jsonl", "ab+") as file:
            at = file.seek(0, 2)
            if at:
                file.seek(at - 1)
                if file.read(1) != b"\n":  # the last write was cut short: start a new line
                    file.write(b"\n")
                    at += 1
            file.write(json.dumps(hand).encode() + b"\n")
            file.flush()
            self._index(hand, at)
            self._unfinished(player).unlink(missing_ok=True)

    def hand(self, hand_id: str) -> dict:
        with self.lock, open(self.folder / "hands.jsonl", "rb") as file:
            file.seek(self.offsets[hand_id])
            return json.loads(file.readline())

    # ---- results ----

    def report(self) -> dict:
        with self.lock:
            unit = self.agent.rules.effective_min_bet
            target = self.config["target"]
            levels = []
            for key, title in LEVELS.items():
                members = {k for k, p in self.players.items() if p["level"] == key}
                row = summarise([h for h in self.hands if h["player"] in members], unit)
                verdict = None
                if row["hands"] >= target and row["adjusted"]:  # not earlier: early leads are often luck
                    won, margin = row["adjusted"]
                    verdict = "players" if won > margin else "agent" if won < -margin else "close"
                levels.append({"id": key, "title": title, "players": len(members), "verdict": verdict, **row})
            players = [{"id": k, **p, **summarise([h for h in self.hands if h["player"] == k], unit)}
                       for k, p in self.players.items()]
            return {**self.config, "rules": json.loads(self.agent.rules.to_json()), "levels": levels,
                    "players": players, "unit": unit, "hands": self.hands[-300:][::-1]}


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def valid_name(name: str) -> bool:
    return bool(re.fullmatch(r"\w[\w .-]{0,60}", name)) and not name.endswith((".", " "))
