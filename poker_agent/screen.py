"""Read a poker table from the screen or an image and comprehend the situation.

Captures a monitor, desktop window, or uploaded screenshot, extracts structured table state via a
local Ollama vision-language model, and combines that reading with deterministic hand evaluation,
equity, pot odds, and optional agent advice.
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import functools
import io
import json
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import mss
import numpy as np
from numba import njit
from PIL import Image

from poker_env import Rules, Table
from poker_env import engine as E
from poker_env.cards import RANKS, SUITS, cards as parse_cards
from poker_env.evaluator import _bit, _mask, evaluate_masks, high_value, straight_table
from poker_env.rules import CATEGORIES, MAX_CHIPS, MAX_HOLE

from .advice import single_env
from .model import Agent
from .snapshots import options as format_options

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
PREFERRED_VISION_MODELS = (
    "qwen2.5vl",
    "qwen3-vl",
    "llama3.2-vision",
    "gemma4",
    "gemma3",
    "minicpm-v",
    "llava",
    "moondream",
    "bakllava",
)
VISION_HINTS = ("vl", "vision", "llava", "minicpm-v", "moondream", "bakllava", "gemma3", "gemma4")
STREETS = ("preflop", "flop", "turn", "river", "showdown", "unknown")
SEAT_STATUSES = ("live", "folded", "all-in", "out")
SUIT_MAP = {"♠": "s", "♣": "c", "♥": "h", "♦": "d", "s": "s", "c": "c", "h": "h", "d": "d"}
RANK_WORDS = {
    "ace": "A", "king": "K", "queen": "Q", "jack": "J", "ten": "T",
    "nine": "9", "eight": "8", "seven": "7", "six": "6", "five": "5",
    "four": "4", "three": "3", "two": "2", "deuce": "2",
}
SUIT_WORDS = {"spade": "s", "spades": "s", "club": "c", "clubs": "c",
              "heart": "h", "hearts": "h", "diamond": "d", "diamonds": "d"}

READING_SCHEMA = {
    "type": "object",
    "properties": {
        "is_poker_table": {"type": "boolean"},
        "source_hint": {"type": "string"},
        "num_players": {"type": "integer"},
        "hero_seat": {"type": "integer"},
        "button_seat": {"type": ["integer", "null"]},
        "to_act_seat": {"type": ["integer", "null"]},
        "street": {"type": "string", "enum": list(STREETS)},
        "hero_cards": {"type": "array", "items": {"type": "string"}},
        "board_cards": {"type": "array", "items": {"type": "string"}},
        "pot": {"type": ["number", "null"]},
        "small_blind": {"type": ["number", "null"]},
        "big_blind": {"type": ["number", "null"]},
        "ante": {"type": ["number", "null"]},
        "seats": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "seat": {"type": "integer"},
                    "name": {"type": "string"},
                    "stack": {"type": ["number", "null"]},
                    "bet": {"type": ["number", "null"]},
                    "status": {"type": "string", "enum": list(SEAT_STATUSES)},
                    "cards": {"type": "array", "items": {"type": "string"}},
                    "last_action": {"type": "string"},
                },
                "required": ["seat", "name", "stack", "bet", "status", "cards", "last_action"],
            },
        },
        "situation_summary": {"type": "string"},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "warnings": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "is_poker_table", "source_hint", "num_players", "hero_seat", "button_seat",
        "to_act_seat", "street", "hero_cards", "board_cards", "pot", "small_blind",
        "big_blind", "ante", "seats", "situation_summary", "confidence", "warnings",
    ],
}

READING_PROMPT = """You are reading a screenshot of a poker table (from any site, stream, replay, or the pokerRL UI).
Return ONLY a single JSON object with these exact keys:
{
  "is_poker_table": true,
  "source_hint": "short label e.g. online poker table or pokerRL UI",
  "num_players": 2,
  "hero_seat": 0,
  "button_seat": 0,
  "to_act_seat": 0,
  "street": "preflop|flop|turn|river|showdown|unknown",
  "hero_cards": ["As", "Kd"],
  "board_cards": ["Ks", "7s", "2d"],
  "pot": 60,
  "small_blind": 5,
  "big_blind": 10,
  "ante": 0,
  "seats": [
    {"seat": 0, "name": "Hero", "stack": 970, "bet": 0, "status": "live|folded|all-in|out", "cards": [], "last_action": ""}
  ],
  "situation_summary": "1-2 concise factual sentences describing street, positions, stacks/bets, and decision faced.",
  "confidence": "high|medium|low",
  "warnings": []
}

Rules:
- If the image is NOT a poker table, set "is_poker_table": false and explain briefly in "situation_summary".
- Use 2-character card codes: rank in [2,3,4,5,6,7,8,9,T,J,Q,K,A] and lowercase suit in [c,d,h,s] (example: "As", "Kd", "Th", "7c"). Convert "10" to "T".
- Number seats clockwise starting at 0 from the bottom/hero seat (or set "hero_seat" to the player whose hole cards are face up).
- "button_seat" is the 0-based seat index wearing the dealer button (D). Null if not visible.
- "to_act_seat" is the 0-based seat index whose turn it currently is (highlighted border, timer, or action buttons visible for hero). Null if hand is over or unclear.
- For each seat: "stack" is chips behind, "bet" is chips currently in front on this street (0 if none), "status" is "live", "folded", "all-in", or "out". Put face-up opponent cards in "cards" only if shown, otherwise [].
- Only include seats that are visibly present at the table (for a 2-player heads-up table, set "num_players": 2 and output 2 seats).
- Never invent cards or numbers that are hidden or unreadable; use null or [] and add a note in "warnings"."""


# ---- local Ollama client ----

def ollama_url(url: str | None = None) -> str:
    """Resolve and validate that the Ollama endpoint is strictly local (offline)."""
    raw = (url or os.environ.get("OLLAMA_HOST") or DEFAULT_OLLAMA_URL).strip().rstrip("/")
    if "://" not in raw:
        raw = f"http://{raw}"
    parsed = urlsplit(raw)
    if (parsed.scheme not in {"http", "https"} or parsed.hostname not in LOCAL_HOSTS
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("only local Ollama endpoints (127.0.0.1 / localhost) are supported")
    return raw


def is_vision_model_name(name: str) -> bool:
    low = name.lower()
    return any(hint in low for hint in VISION_HINTS)


def list_ollama_models(host: str | None = None, timeout: float = 3.0) -> list[dict]:
    """Return locally installed Ollama models from /api/tags."""
    base = ollama_url(host)
    try:
        response = httpx.get(f"{base}/api/tags", timeout=timeout)
        response.raise_for_status()
        models = response.json().get("models", [])
    except httpx.HTTPError as error:
        raise RuntimeError(
            f"Local Ollama is not reachable at {base}. Start Ollama locally and pull a vision "
            f"model such as qwen2.5vl or llama3.2-vision ({error})."
        ) from error
    out = []
    for item in models:
        name = str(item.get("name", ""))
        if name:
            out.append({
                "name": name,
                "size": int(item.get("size") or 0),
                "vision": is_vision_model_name(name),
            })
    return out


def pick_vision_model(models: list[dict] | list[str]) -> str | None:
    """Select the best available local vision model, or None if none looks vision-capable."""
    names = [m["name"] if isinstance(m, dict) else str(m) for m in models]
    for preferred in PREFERRED_VISION_MODELS:
        for name in names:
            base = name.lower().split(":", 1)[0]
            if base == preferred or base.startswith(preferred):
                return name
    for m in models:
        if isinstance(m, dict) and m.get("vision"):
            return m["name"]
        if isinstance(m, str) and is_vision_model_name(m):
            return m
    return None


# ---- screen and window capture ----

def list_monitors() -> list[dict]:
    """Return available displays from mss (0 = all monitors combined, 1+ = individual displays)."""
    with mss.mss() as sct:
        return [
            {"id": i, "left": int(m["left"]), "top": int(m["top"]),
             "width": int(m["width"]), "height": int(m["height"])}
            for i, m in enumerate(sct.monitors)
        ]


def list_windows() -> list[dict]:
    """List visible non-minimized desktop windows with their bounding rectangles."""
    if sys.platform != "win32":
        return []
    user32 = ctypes.windll.user32
    dwmapi = getattr(ctypes.windll, "dwmapi", None)

    class RECT(ctypes.Structure):
        _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                    ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

    windows: list[dict] = []
    enum_proc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    def callback(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        if dwmapi is not None:
            cloaked = ctypes.c_int(0)
            if dwmapi.DwmGetWindowAttribute(hwnd, 14, ctypes.byref(cloaked), ctypes.sizeof(cloaked)) == 0:
                if cloaked.value:
                    return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if not title or title == "Program Manager":
            return True
        rect = RECT()
        ok = False
        if dwmapi is not None:
            ok = dwmapi.DwmGetWindowAttribute(hwnd, 9, ctypes.byref(rect), ctypes.sizeof(rect)) == 0
        if not ok:
            ok = bool(user32.GetWindowRect(hwnd, ctypes.byref(rect)))
        w, h = rect.right - rect.left, rect.bottom - rect.top
        if ok and w >= 120 and h >= 120:
            windows.append({
                "hwnd": int(hwnd),
                "title": title,
                "rect": {"left": int(rect.left), "top": int(rect.top), "width": int(w), "height": int(h)},
            })
        return True

    user32.EnumWindows(enum_proc(callback), 0)
    return windows


def _encode_pil_image(img: Image.Image, max_edge: int = 1600) -> tuple[bytes, dict]:
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    if max(w, h) > max_edge:
        scale = max_edge / max(w, h)
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), {"width": img.width, "height": img.height}


def prepare_image(image_bytes: bytes, max_edge: int = 1600) -> tuple[bytes, dict]:
    """Decode image bytes, downscale if larger than ``max_edge``, and re-encode as PNG."""
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.load()
        if img.format == "PNG" and img.mode == "RGB" and max(img.size) <= max_edge:
            return image_bytes, {"width": img.width, "height": img.height}
    except Exception as error:
        raise ValueError(f"could not read image: {error}") from error
    return _encode_pil_image(img, max_edge=max_edge)


def _clamp_box(box: dict, desktop: dict) -> dict:
    left = max(desktop["left"], box["left"])
    top = max(desktop["top"], box["top"])
    right = min(desktop["left"] + desktop["width"], box["left"] + box["width"])
    bottom = min(desktop["top"] + desktop["height"], box["top"] + box["height"])
    w, h = right - left, bottom - top
    if w <= 0 or h <= 0:
        raise ValueError("capture region is outside the visible desktop")
    return {"left": left, "top": top, "width": w, "height": h}


def capture_image(*, monitor: int = 1, hwnd: int | None = None, window_title: str | None = None,
                  region: tuple[int, int, int, int] | None = None, max_edge: int = 1600) -> tuple[bytes, dict]:
    """Capture a desktop monitor, window, or explicit rectangle and return PNG bytes + metadata."""
    matched_title = None
    with mss.mss() as sct:
        desktop = sct.monitors[0]
        if hwnd is not None or window_title:
            wins = list_windows()
            win = None
            if hwnd is not None:
                win = next((w for w in wins if w["hwnd"] == hwnd), None)
            elif window_title:
                needle = window_title.casefold()
                win = next((w for w in wins if needle in w["title"].casefold()), None)
            if win is None:
                raise ValueError("matching visible window was not found")
            box = _clamp_box(win["rect"], desktop)
            matched_title = win["title"]
        elif region is not None:
            left, top, width, height = region
            if width <= 0 or height <= 0:
                raise ValueError("capture region width and height must be positive")
            box = _clamp_box({"left": left, "top": top, "width": width, "height": height}, desktop)
        else:
            if not 0 <= monitor < len(sct.monitors):
                raise ValueError(f"monitor {monitor} not found (available: 0..{len(sct.monitors) - 1})")
            m = sct.monitors[monitor]
            box = {"left": int(m["left"]), "top": int(m["top"]),
                   "width": int(m["width"]), "height": int(m["height"])}
        shot = sct.grab(box)
        img = Image.frombytes("RGB", shot.size, shot.rgb)
    png, meta = _encode_pil_image(img, max_edge=max_edge)
    return png, {**meta, "box": box, "title": matched_title}


# ---- card and reading normalization ----

def normalize_card(text: str) -> str | None:
    """Normalize a VLM card token (e.g. '10♥', 'as', 'Ace of Spades') to 'As' or None."""
    if not isinstance(text, str):
        return None
    s = text.strip()
    if not s:
        return None
    low = s.lower()
    if " of " in low:
        parts = [p.strip() for p in low.split(" of ", 1)]
        r = RANK_WORDS.get(parts[0], parts[0].upper())
        r = "T" if r == "10" else r
        suit = SUIT_WORDS.get(parts[1])
        if len(r) == 1 and r in RANKS and suit in SUITS:
            return r + suit
    for sym, letter in SUIT_MAP.items():
        s = s.replace(sym, letter)
    s = re.sub(r"\s+", "", s).replace("10", "T")
    if len(s) != 2:
        return None
    rank, suit = s[0].upper(), s[1].lower()
    if rank in RANKS and suit in SUITS:
        return rank + suit
    return None


def _clean_num(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) and x >= 0 else None


def _extract_json(text: str) -> dict:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.DOTALL).strip()
    try:
        data = json.loads(s)
    except ValueError:
        start, end = s.find("{"), s.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("vision model did not return valid JSON") from None
        data = json.loads(s[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("vision model reply was not a JSON object")
    return data


def normalize_reading(raw: dict) -> dict:
    """Validate and canonicalize a raw VLM table reading so seat 0 is always hero."""
    warnings = [str(w).strip() for w in (raw.get("warnings") or []) if str(w).strip()]
    is_poker = bool(raw.get("is_poker_table"))
    source = str(raw.get("source_hint") or "").strip()
    summary = str(raw.get("situation_summary") or "").strip()
    confidence = str(raw.get("confidence") or "medium").lower()
    if confidence not in ("high", "medium", "low"):
        confidence = "medium"

    raw_seats = list(raw.get("seats") or [])
    n_raw = raw.get("num_players")
    n = n_raw if type(n_raw) is int and 2 <= n_raw <= 10 else max(2, min(10, len(raw_seats) or 2))

    # Build seat list indexed 0..n-1 before hero rotation.
    by_idx = {i: {"seat": i, "name": f"Seat {i + 1}", "stack": None, "bet": 0.0,
                  "status": "live", "cards": [], "last_action": ""} for i in range(n)}
    for k, entry in enumerate(raw_seats):
        if not isinstance(entry, dict):
            continue
        idx = entry.get("seat") if type(entry.get("seat")) is int else k
        if not 0 <= idx < n:
            continue
        status = str(entry.get("status") or "live").lower()
        if status not in SEAT_STATUSES:
            status = "live"
        by_idx[idx] = {
            "seat": idx,
            "name": str(entry.get("name") or f"Seat {idx + 1}").strip() or f"Seat {idx + 1}",
            "stack": _clean_num(entry.get("stack")),
            "bet": _clean_num(entry.get("bet")) or 0.0,
            "status": status,
            "cards": [c for c in (normalize_card(x) for x in (entry.get("cards") or [])) if c],
            "last_action": str(entry.get("last_action") or "").strip(),
        }

    hero_raw = raw.get("hero_seat")
    hero_idx = hero_raw if type(hero_raw) is int and 0 <= hero_raw < n else 0
    rotate = lambda idx: (idx - hero_idx) % n if type(idx) is int and 0 <= idx < n else None  # noqa: E731

    seats = []
    for p in range(n):
        orig = by_idx[(hero_idx + p) % n]
        seats.append({**orig, "seat": p})
    button_seat = rotate(raw.get("button_seat"))
    to_act_seat = rotate(raw.get("to_act_seat"))

    seen_cards: set[str] = set()
    def dedupe(items):
        out = []
        for item in items:
            token = str(item).strip().lower() if item is not None else ""
            if token in ("", "?", "??", "x", "xx", "hidden", "unknown"):
                continue
            c = normalize_card(item)
            if c is None:
                warnings.append(f"Ignored unrecognized card {item!r}.")
            elif c in seen_cards:
                warnings.append(f"Ignored duplicate card {c}.")
            else:
                seen_cards.add(c)
                out.append(c)
        return out

    hero_cards = dedupe(raw.get("hero_cards") or []) or dedupe(seats[0]["cards"])
    board_cards = dedupe(raw.get("board_cards") or [])
    for seat in seats:
        if seat["seat"] == 0 and hero_cards:
            seat["cards"] = list(hero_cards)
        else:
            seat["cards"] = dedupe(seat["cards"])

    street = str(raw.get("street") or "unknown").lower()
    if street not in STREETS:
        street = "unknown"
    by_count = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}
    inferred_street = by_count.get(len(board_cards))
    if len(board_cards) in (1, 2) or len(board_cards) > 5:
        warnings.append(f"Board has {len(board_cards)} cards, which is not a complete street.")
    elif inferred_street and street == "unknown":
        street = inferred_street
    elif inferred_street and street not in ("showdown", inferred_street):
        warnings.append(f"Board has {len(board_cards)} cards ({inferred_street}), but reading said {street}.")

    return {
        "is_poker_table": is_poker,
        "source_hint": source,
        "num_players": n,
        "hero_seat": 0,
        "button_seat": button_seat,
        "to_act_seat": to_act_seat,
        "street": street,
        "hero_cards": hero_cards,
        "board_cards": board_cards,
        "pot": _clean_num(raw.get("pot")),
        "small_blind": _clean_num(raw.get("small_blind")),
        "big_blind": _clean_num(raw.get("big_blind")),
        "ante": _clean_num(raw.get("ante")),
        "seats": seats,
        "situation_summary": summary,
        "confidence": confidence,
        "warnings": list(dict.fromkeys(warnings)),
    }


def read_poker_image(image_bytes: bytes, *, model: str | None = None, host: str | None = None,
                     timeout: float = 180.0) -> dict:
    """Send a PNG/JPEG screenshot to the local Ollama VLM and return a normalized reading."""
    png, meta = prepare_image(image_bytes)
    base = ollama_url(host)
    chosen = model
    if not chosen:
        models = list_ollama_models(base, timeout=min(timeout, 5.0))
        chosen = pick_vision_model(models)
        if not chosen:
            names = ", ".join(m["name"] for m in models) or "none"
            raise RuntimeError(
                f"No local Ollama vision model found (installed: {names}). "
                "Pull one with `ollama pull qwen2.5vl` or `ollama pull llama3.2-vision`."
            )
    payload = {
        "model": chosen,
        "stream": False,
        "keep_alive": "10m",
        "format": "json",
        "options": {"temperature": 0, "num_predict": 1200},
        "messages": [
            {"role": "system", "content": "You accurately extract poker table state from images as JSON."},
            {"role": "user", "content": READING_PROMPT,
             "images": [base64.b64encode(png).decode("ascii")]},
        ],
    }
    try:
        response = httpx.post(f"{base}/api/chat", json=payload, timeout=timeout)
        response.raise_for_status()
        content = response.json()["message"]["content"]
    except httpx.HTTPError as error:
        raise RuntimeError(f"Ollama vision request failed ({chosen} at {base}): {error}") from error
    except (KeyError, TypeError) as error:
        raise RuntimeError(f"Unexpected Ollama response format: {error}") from error
    reading = normalize_reading(_extract_json(content))
    reading["model"] = chosen
    reading["image"] = meta
    return reading


# ---- deterministic poker situation comprehension ----

def seat_positions(num_players: int, button_seat: int | None) -> list[str]:
    """Readable table positions (seat 0..n-1) given ``button_seat``."""
    if button_seat is None or not 0 <= button_seat < num_players:
        return [f"Seat {p + 1}" for p in range(num_players)]
    if num_players == 2:
        names = ["BTN/SB", "BB"]
    elif num_players == 3:
        names = ["BTN", "SB", "BB"]
    elif num_players == 4:
        names = ["BTN", "SB", "BB", "CO"]
    elif num_players == 5:
        names = ["BTN", "SB", "BB", "UTG", "CO"]
    elif num_players == 6:
        names = ["BTN", "SB", "BB", "UTG", "HJ", "CO"]
    else:
        middle = [f"MP{i}" if i > 1 else "UTG+1" for i in range(1, num_players - 5)]
        names = ["BTN", "SB", "BB", "UTG", *middle, "HJ", "CO"]
    out = [""] * num_players
    for offset, label in enumerate(names):
        out[(button_seat + offset) % num_players] = label
    return out


def hand_class(hole: list[str]) -> str | None:
    """Canonical two-card preflop label like 'AKs', 'QJo', or '77'."""
    if len(hole) != 2:
        return None
    a, b = hole[0][0], hole[1][0]
    ia, ib = RANKS.index(a), RANKS.index(b)
    if ia < ib:
        a, b = b, a
    if a == b:
        return a + b
    return a + b + ("s" if hole[0][1] == hole[1][1] else "o")


def _straight_draws(rank_mask: int) -> list[str]:
    windows = [0b11111 << r for r in range(9)] + [(1 << 12) | 0b1111]
    outs = set()
    for w in windows:
        missing = w & ~rank_mask
        if missing.bit_count() == 1:
            outs.add(missing)
    if not outs:
        return []
    if len(outs) >= 2:
        has_oesd = any((rank_mask & (0b1111 << r)) == (0b1111 << r) for r in range(9))
        return ["open-ended straight draw" if has_oesd else "double gutshot straight draw"]
    return ["gutshot straight draw"]


@functools.lru_cache(maxsize=16)
def _compiled_holdem(num_players: int):
    rules = Rules(num_players=num_players)
    return rules, rules.compile(), straight_table(rules)


def describe_hand_and_board(hole: list[str], board: list[str]) -> dict:
    """Exact made hand category, board texture, and draw info using poker_env's evaluator."""
    out = {"hand_class": hand_class(hole), "made_hand": None, "board_texture": [], "draws": []}
    if len(board) >= 3:
        b_cards = parse_cards("".join(board))
        suits = [c & 3 for c in b_cards]
        ranks = [c >> 2 for c in b_cards]
        max_suit = max(suits.count(s) for s in set(suits))
        if max_suit >= 3:
            out["board_texture"].append("monotone" if max_suit == len(b_cards) else "3-flush")
        elif max_suit == 2:
            out["board_texture"].append("two-tone")
        else:
            out["board_texture"].append("rainbow")
        max_rank = max(ranks.count(r) for r in set(ranks))
        if max_rank >= 3:
            out["board_texture"].append("trips on board")
        elif sum(ranks.count(r) == 2 for r in set(ranks)) >= 2:
            out["board_texture"].append("double-paired")
        elif max_rank == 2:
            out["board_texture"].append("paired")
        if max(ranks) - min(ranks) <= 4 and len(set(ranks)) >= 3:
            out["board_texture"].append("connected")

    if len(hole) == 2 and len(board) in (3, 4, 5):
        _, compiled, straights = _compiled_holdem(2)
        h_arr = np.array(parse_cards("".join(hole)), dtype=np.int64)
        b_arr = np.array(parse_cards("".join(board)), dtype=np.int64)
        val = int(high_value(h_arr, b_arr, compiled, straights))
        cat = CATEGORIES[val >> 20]
        out["made_hand"] = cat.replace("_", " ")
        if len(board) in (3, 4):
            all_cards = parse_cards("".join(hole + board))
            suit_counts = [sum((c & 3) == s for c in all_cards) for s in range(4)]
            if max(suit_counts) == 4 and (val >> 20) < CATEGORIES.index("flush"):
                out["draws"].append("flush draw")
            elif len(board) == 3 and max(suit_counts) == 3 and (val >> 20) < CATEGORIES.index("flush"):
                out["draws"].append("backdoor flush draw")
            if (val >> 20) < CATEGORIES.index("straight"):
                mask = 0
                for c in all_cards:
                    mask |= 1 << (c >> 2)
                out["draws"].extend(_straight_draws(mask))
    return out


@njit(cache=True)
def _exact_hu_river_equity(hole, board, R, T):
    """Exact heads-up river equity over all 990 opponent combos."""
    known = np.int64(0)
    hmask = np.int64(0)
    for c in hole:
        known |= np.int64(1) << c
        hmask |= _bit(c)
    bmask = np.int64(0)
    for c in board:
        known |= np.int64(1) << c
        bmask |= _bit(c)
    avail = np.zeros(52, np.int64)
    m = 0
    for c in range(52):
        if not ((known >> c) & 1):
            avail[m] = c
            m += 1
    hm = hmask | bmask
    mine = evaluate_masks(_mask(hm, 0), _mask(hm, 1), _mask(hm, 2), _mask(hm, 3), R, T)
    total = 0.0
    for i in range(m - 1):
        bi = bmask | _bit(avail[i])
        for j in range(i + 1, m):
            om = bi | _bit(avail[j])
            v = evaluate_masks(_mask(om, 0), _mask(om, 1), _mask(om, 2), _mask(om, 3), R, T)
            if mine > v:
                total += 1.0
            elif mine == v:
                total += 0.5
    return total / (m * (m - 1) // 2)


@njit(cache=True)
def _mc_hand_equity(hole, board, opponents, samples, R, T):
    """Monte Carlo hold'em equity with partial Fisher-Yates draws."""
    known = np.int64(0)
    hmask = np.int64(0)
    for c in hole:
        known |= np.int64(1) << c
        hmask |= _bit(c)
    bmask0 = np.int64(0)
    for c in board:
        known |= np.int64(1) << c
        bmask0 |= _bit(c)
    rest = np.zeros(52, np.int64)
    m = 0
    for c in range(52):
        if not ((known >> c) & 1):
            rest[m] = c
            m += 1
    pool = rest[:m].copy()
    missing_board = 5 - len(board)
    need = missing_board + 2 * opponents
    x = np.uint64(20261217)
    total = 0.0
    for _ in range(samples):
        for j in range(need):
            x ^= x << np.uint64(13)
            x ^= x >> np.uint64(7)
            x ^= x << np.uint64(17)
            k = j + np.int64(x >> np.uint64(33)) % (m - j)
            tmp = pool[j]
            pool[j] = pool[k]
            pool[k] = tmp
        bmask = bmask0
        for j in range(missing_board):
            bmask |= _bit(pool[j])
        hm = hmask | bmask
        mine = evaluate_masks(_mask(hm, 0), _mask(hm, 1), _mask(hm, 2), _mask(hm, 3), R, T)
        best = -1
        ties = 0
        idx = missing_board
        for _ in range(opponents):
            om = bmask | _bit(pool[idx]) | _bit(pool[idx + 1])
            idx += 2
            v = evaluate_masks(_mask(om, 0), _mask(om, 1), _mask(om, 2), _mask(om, 3), R, T)
            if v > best:
                best, ties = v, 1
            elif v == best:
                ties += 1
        if mine > best:
            total += 1.0
        elif mine == best:
            total += 1.0 / (ties + 1)
    return total / samples


def _snapshot_equity(hole: list[str], board: list[str], opponents: int, samples: int = 20_000) -> float | None:
    if len(hole) != 2 or len(board) not in (0, 3, 4, 5) or opponents < 1:
        return None
    opponents = min(9, opponents)
    _, compiled, straights = _compiled_holdem(opponents + 1)
    h_arr = np.array(parse_cards("".join(hole)), dtype=np.int64)
    b_arr = np.array(parse_cards("".join(board)), dtype=np.int64)
    if len(board) == 5 and opponents == 1:
        return float(_exact_hu_river_equity(h_arr, b_arr, compiled, straights))
    return float(_mc_hand_equity(h_arr, b_arr, opponents, samples, compiled, straights))


def _infer_big_blind(reading: dict, agent: Agent | None) -> tuple[float, bool]:
    if reading.get("big_blind") and reading["big_blind"] > 0:
        return float(reading["big_blind"]), False
    bets = [s["bet"] or 0.0 for s in reading["seats"]]
    pot = reading.get("pot")
    if reading["street"] == "preflop" and any(b > 0 for b in bets):
        nonzero = sorted(b for b in bets if b > 0)
        if len(nonzero) >= 2 and pot and abs(sum(bets) - pot) <= 1e-6 * pot + 1e-3:
            return float(max(nonzero)), True
    if agent is not None:
        return float(agent.rules.big_blind), True
    return 0.0, True


def table_from_snapshot(rules: Rules, *, button: int, pot: int, board: str, hero_hole: str,
                        stacks: list[int], bets: list[int], statuses: list[str],
                        to_act: int = 0) -> Table:
    """Build a ``Table`` directly from a mid-hand visual snapshot for agent inference."""
    n = rules.num_players
    if not 0 <= to_act < n:
        raise ValueError(f"to_act seat {to_act} out of range 0..{n - 1}")
    if len(stacks) != n or len(bets) != n or len(statuses) != n:
        raise ValueError(f"expected {n} seats, got {len(stacks)}")
    board_cards = parse_cards(board)
    hole_cards = parse_cards(hero_hole)
    if len(hole_cards) != rules.hole_cards:
        raise ValueError(f"need {rules.hole_cards} hero hole cards")
    if len(set(hole_cards) | set(board_cards)) != len(hole_cards) + len(board_cards):
        raise ValueError("a card is repeated or not in this deck")
    cum_boards = np.cumsum(rules.board_cards).tolist()
    if len(board_cards) not in cum_boards:
        raise ValueError(f"board length {len(board_cards)} does not match rules {rules.board_cards}")
    street = cum_boards.index(len(board_cards))

    table = Table(rules, seed=0)
    s = table._s
    s[:] = 0
    E.init_deck(s, table._R)
    for k in range(E.HOLE, E.DECK):
        s[k] = -1
    s[E.BUTTON] = button % n
    s[E.STREET] = street
    s[E.TO_ACT] = to_act
    s[E.NUM_BOARDS] = 1
    s[E.BOARD_LEN] = len(board_cards)
    clean_bets = [max(0, int(b)) for b in bets]
    cur_bet = max(clean_bets) if clean_bets else 0
    s[E.CUR_BET] = cur_bet
    s[E.FULL_BET] = cur_bet
    s[E.MIN_INC] = max(rules.effective_min_bet,
                       cur_bet - rules.big_blind if street == 0 and cur_bet > rules.big_blind else cur_bet)
    s[E.NUM_BETS] = 1 if cur_bet > 0 else 0
    bet_sum = sum(clean_bets)
    s[E.POT] = max(max(0, int(pot)), bet_sum)
    s[E.AGGRESSOR] = clean_bets.index(cur_bet) if cur_bet > 0 else -1

    status_map = {"live": E.LIVE, "folded": E.FOLDED, "all-in": E.ALL_IN, "out": E.OUT}
    num_in = 0
    contesting = []
    for p in range(n):
        code = status_map.get(statuses[p], E.LIVE)
        if code == E.LIVE and stacks[p] <= 0:
            code = E.ALL_IN
        s[E.STATUS + p] = code
        s[E.STACK + p] = max(0, int(stacks[p]))
        s[E.BET + p] = max(0, int(bets[p]))
        if code != E.OUT:
            num_in += 1
        if code in (E.LIVE, E.ALL_IN):
            contesting.append(p)
        s[E.ACTED + p] = 0 if p == to_act else int(code == E.LIVE and bets[p] == cur_bet and cur_bet > 0)
    s[E.NUM_IN] = num_in
    if s[E.STATUS + to_act] != E.LIVE:
        s[E.DONE] = 1
        s[E.TO_ACT] = -1

    prior_pot = max(0, int(s[E.POT]) - sum(max(0, int(b)) for b in bets))
    share, rem = divmod(prior_pot, max(1, len(contesting)))
    cont_rank = {p: idx for idx, p in enumerate(contesting)}
    for p in range(n):
        extra = (share + (1 if cont_rank[p] < rem else 0)) if p in cont_rank else 0
        s[E.TOTAL + p] = s[E.BET + p] + extra
        s[E.START + p] = s[E.STACK + p] + s[E.TOTAL + p]

    # Put hero cards & board cards in engine deck positions and keep the remaining deck free of duplicates.
    deck = s[E.DECK : E.DECK + rules.deck_size]
    h = rules.hole_cards
    targets = []
    for c, val in enumerate(hole_cards):
        s[E.HOLE + to_act * MAX_HOLE + c] = val
        targets.append((to_act * h + c, val))
    for k, val in enumerate(board_cards):
        s[E.BOARD + k] = val
        targets.append((n * h + k, val))
    locked = set()
    for idx, val in targets:
        hits = np.flatnonzero(deck == val)
        if not len(hits) or int(hits[0]) in locked:
            raise ValueError("a card is repeated or not in this deck")
        other = int(hits[0])
        deck[idx], deck[other] = deck[other], deck[idx]
        locked.add(idx)
    return table


def _agent_advice_from_reading(reading: dict, agent: Agent, big_blind: float) -> dict:
    rules = agent.rules
    if not reading["is_poker_table"]:
        return {"available": False, "reason": "No poker table detected."}
    if reading["num_players"] != rules.num_players:
        return {
            "available": False,
            "reason": f"Selected agent plays {rules.num_players}-handed, but the screen shows {reading['num_players']} players.",
        }
    if len(reading["hero_cards"]) != rules.hole_cards:
        return {
            "available": False,
            "reason": f"Need {rules.hole_cards} hero hole cards on screen (saw {len(reading['hero_cards'])}).",
        }
    hero = reading["seats"][0]
    if hero["status"] != "live":
        return {"available": False, "reason": f"Hero is {hero['status']} and has no decision."}
    if reading["to_act_seat"] not in (None, 0):
        return {"available": False, "reason": f"Waiting on {reading['seats'][reading['to_act_seat']]['name']} to act."}

    screen_bb = big_blind if big_blind > 0 else float(rules.big_blind)
    to_agent = rules.big_blind / screen_bb
    unit = rules.chip_unit

    def snap_round(val: float | None, *, min_pos: bool = False) -> int:
        raw = val or 0.0
        scaled = min(MAX_CHIPS, max(0, round(raw * to_agent / unit) * unit))
        if min_pos and raw > 0:
            scaled = max(unit, scaled)
        return int(scaled)

    stacks = [snap_round(s["stack"] if s["stack"] is not None else rules.stacks[i] / to_agent,
                         min_pos=(s["status"] == "live"))
              for i, s in enumerate(reading["seats"])]
    bets = [snap_round(s["bet"]) for s in reading["seats"]]
    pot = snap_round(reading["pot"]) if reading["pot"] is not None else sum(bets)
    statuses = [s["status"] for s in reading["seats"]]
    button = reading["button_seat"] if reading["button_seat"] is not None else 0

    try:
        table = table_from_snapshot(
            rules, button=button, pot=pot, board="".join(reading["board_cards"]),
            hero_hole="".join(reading["hero_cards"]), stacks=stacks, bets=bets,
            statuses=statuses, to_act=0,
        )
        if table.done or table.seat != 0:
            return {"available": False, "reason": "No legal action for hero in this snapshot."}
        env = single_env(agent)
        out = env.load([table])
        probs = agent.probs(out.obs, out.mask)[0]
        amounts = env.raise_amounts[0]
        legal = [a for a in range(len(amounts)) if amounts[a] >= 0]
        choices = format_options(table, amounts, probs)
    except ValueError as error:
        return {"available": False, "reason": str(error)}

    facing = max(bets)
    from_agent = 1.0 / to_agent
    enriched = []
    for choice, a in zip(choices, legal):
        kind = ("fold", "call", "raise")[min(a, 2)]
        amt_agent = int(amounts[a]) if a > 1 else (table.legal.to_call if a else 0)
        amt_screen = round(amt_agent * from_agent, 2)
        if kind == "fold":
            label = "Fold"
        elif kind == "call":
            label = f"Call {amt_screen:g}" if amt_agent else "Check"
        elif amt_agent >= bets[0] + stacks[0]:
            label = f"All-in {amt_screen:g}"
        else:
            label = f"{'Raise to' if facing else 'Bet'} {amt_screen:g}"
        enriched.append({
            "kind": kind,
            "amount": amt_screen,
            "amount_bb": round(amt_agent / rules.big_blind, 2),
            "label": label,
            "prob": choice["prob"],
        })
    enriched.sort(key=lambda x: -x["prob"])
    notes = []
    if reading["street"] != "preflop":
        notes.append("Snapshot advice has no earlier-street betting history.")
    if reading["button_seat"] is None:
        notes.append("Dealer button was not detected; assumed hero is on the button.")
    trained = list(rules.stacks)
    if any(abs(st / trained[i] - 1) > 0.2
           for i, st in enumerate(stacks) if statuses[i] in ("live", "all-in")):
        notes.append(f"Stacks differ from the {trained[0] / rules.big_blind:g} BB stacks the agent trained on.")
    return {
        "available": True,
        "best": enriched[0],
        "options": enriched,
        "notes": notes,
    }


def comprehend_situation(reading: dict, agent: Agent | None = None,
                         big_blind_override: float | None = None) -> dict:
    """Turn a normalized screen reading into exact poker metrics, equity, summary, and advice."""
    if not reading["is_poker_table"]:
        return {
            "is_poker_table": False,
            "headline": "No poker table detected on screen",
            "summary": reading["situation_summary"] or "Capture a window or screen showing a poker table.",
            "warnings": reading["warnings"],
            "agent_advice": {"available": False, "reason": "No poker table detected."},
        }

    n = reading["num_players"]
    seats = reading["seats"]
    positions = seat_positions(n, reading["button_seat"])
    hero = seats[0]
    bb, bb_inferred = _infer_big_blind(reading, agent)
    if big_blind_override and big_blind_override > 0:
        bb, bb_inferred = float(big_blind_override), False

    live_opponents = [s for s in seats[1:] if s["status"] in ("live", "all-in")]
    pot = reading["pot"] if reading["pot"] is not None else sum(s["bet"] or 0.0 for s in seats)
    max_bet = max((s["bet"] or 0.0 for s in seats), default=0.0)
    hero_bet = hero["bet"] or 0.0
    hero_stack = hero["stack"]
    to_call = max(0.0, max_bet - hero_bet)
    if hero_stack is not None:
        to_call = min(to_call, hero_stack)
    pot_odds = (to_call / (pot + to_call)) if to_call > 0 and (pot + to_call) > 0 else 0.0

    opp_totals = [
        s["stack"] + (s["bet"] or 0.0)
        for s in live_opponents if s["stack"] is not None
    ]
    if hero_stack is not None and opp_totals:
        eff_stack = min(hero_stack + hero_bet, max(opp_totals))
    elif hero_stack is not None:
        eff_stack = hero_stack + hero_bet
    else:
        eff_stack = None
    spr = (hero_stack / pot) if (hero_stack is not None and pot > 0) else None

    cards_info = describe_hand_and_board(reading["hero_cards"], reading["board_cards"])
    eq = _snapshot_equity(reading["hero_cards"], reading["board_cards"], len(live_opponents))

    parts = [reading["street"].capitalize(), positions[0]]
    if reading["hero_cards"]:
        parts.append("".join(reading["hero_cards"]))
    if cards_info["made_hand"]:
        parts.append(cards_info["made_hand"])
    elif cards_info["hand_class"]:
        parts.append(cards_info["hand_class"])
    if cards_info["draws"]:
        parts.append(", ".join(cards_info["draws"]))
    headline = " · ".join(parts)

    metrics = {
        "street": reading["street"],
        "hero_position": positions[0],
        "positions": positions,
        "big_blind": bb if bb > 0 else None,
        "big_blind_inferred": bb_inferred,
        "pot": round(pot, 2),
        "pot_bb": round(pot / bb, 2) if bb > 0 else None,
        "to_call": round(to_call, 2),
        "to_call_bb": round(to_call / bb, 2) if bb > 0 else None,
        "pot_odds": round(pot_odds, 4) if to_call > 0 else 0.0,
        "effective_stack": round(eff_stack, 2) if eff_stack is not None else None,
        "effective_stack_bb": round(eff_stack / bb, 2) if eff_stack is not None and bb > 0 else None,
        "spr": round(spr, 2) if spr is not None else None,
        "live_players": 1 + len(live_opponents) if hero["status"] in ("live", "all-in") else len(live_opponents),
        "equity": round(eq, 4) if eq is not None else None,
        **cards_info,
    }

    bullets = []
    if reading["situation_summary"]:
        bullets.append(reading["situation_summary"])
    if reading["hero_cards"] and cards_info["made_hand"]:
        tex = f" on a {', '.join(cards_info['board_texture'])} board" if cards_info["board_texture"] else ""
        draw_txt = f" with {', '.join(cards_info['draws'])}" if cards_info["draws"] else ""
        bullets.append(f"Hero holds {''.join(reading['hero_cards'])} ({cards_info['made_hand']}{draw_txt}){tex}.")
    if to_call > 0:
        need = round(pot_odds * 100, 1)
        bb_note = f" ({to_call / bb:.1f} BB)" if bb > 0 else ""
        eq_note = ""
        if eq is not None:
            eq_pct = round(eq * 100, 1)
            cmp = "above" if eq_pct >= need else "below"
            eq_note = f" Raw equity vs {len(live_opponents)} random hand(s) is {eq_pct}% ({cmp} pot odds)."
        bullets.append(f"Facing {to_call:g}{bb_note} to call into {pot:g}; pot odds require {need}% equity.{eq_note}")
    elif hero["status"] == "live" and reading["to_act_seat"] in (None, 0):
        pot_note = f" ({pot / bb:.1f} BB)" if bb > 0 else ""
        eq_note = f" Raw equity vs {len(live_opponents)} random hand(s) is {round(eq * 100, 1)}%." if eq is not None else ""
        bullets.append(f"Action can check for free into a pot of {pot:g}{pot_note}.{eq_note}")
    elif eq is not None:
        bullets.append(f"Estimated raw equity vs {len(live_opponents)} random hand(s): {round(eq * 100, 1)}%.")
    if spr is not None:
        depth = "low SPR — close to pot-committed" if spr < 3 else "medium SPR" if spr < 8 else "deep SPR"
        bullets.append(f"Stack-to-pot ratio (SPR) is {spr:.1f} ({depth}).")

    advice = _agent_advice_from_reading(reading, agent, bb) if agent is not None else {
        "available": False, "reason": "No trained agent selected."}
    if advice.get("available"):
        best = advice["best"]
        bullets.append(f"Agent leans toward {best['label']} ({round(best['prob'] * 100)}%).")

    warnings = list(reading["warnings"])
    if bb_inferred and bb > 0:
        warnings.append(f"Big blind was inferred as {bb:g}; verify or adjust if needed.")

    return {
        "is_poker_table": True,
        "headline": headline,
        "summary": " ".join(bullets),
        "metrics": metrics,
        "warnings": list(dict.fromkeys(warnings)),
        "agent_advice": advice,
        "advice_prefill": {
            "hole": "".join(reading["hero_cards"]),
            "board": "".join(reading["board_cards"]),
            "button": reading["button_seat"] if reading["button_seat"] is not None else 0,
            "blind": bb if bb > 0 else 10,
            "stacks": [round((s["stack"] or 0.0) + (s["bet"] or 0.0), 2) for s in seats],
        },
    }


def analyze_image(image_bytes: bytes, *, model: str | None = None, host: str | None = None,
                  agent: Agent | None = None, big_blind: float | None = None,
                  timeout: float = 180.0) -> dict:
    """End-to-end image read + situation comprehension + optional agent advice."""
    reading = read_poker_image(image_bytes, model=model, host=host, timeout=timeout)
    comprehension = comprehend_situation(reading, agent=agent, big_blind_override=big_blind)
    return {"reading": reading, "comprehension": comprehension}


# ---- Windows global hotkey listener + CLI ----

MODIFIERS = {"alt": 0x0001, "ctrl": 0x0002, "control": 0x0002, "shift": 0x0004, "win": 0x0008}
SPECIAL_KEYS = {**{f"f{i}": 0x6F + i for i in range(1, 13)}, "space": 0x20, "enter": 0x0D}


def parse_hotkey(combo: str) -> tuple[int, int]:
    """Parse 'ctrl+alt+s' into Windows (modifiers, virtual_key)."""
    parts = [p.strip().lower() for p in combo.split("+") if p.strip()]
    if len(parts) < 2:
        raise ValueError("hotkey needs at least one modifier and a key, e.g. 'ctrl+alt+s'")
    mods = 0
    for m in parts[:-1]:
        if m not in MODIFIERS:
            raise ValueError(f"unknown hotkey modifier {m!r}")
        mods |= MODIFIERS[m]
    key = parts[-1]
    if key in SPECIAL_KEYS:
        vk = SPECIAL_KEYS[key]
    elif len(key) == 1 and key.isalnum():
        vk = ord(key.upper())
    else:
        raise ValueError(f"unsupported hotkey key {key!r}")
    return mods, vk


def _load_agent_from_args(run: str | None, milestone: str | None) -> Agent | None:
    if not run:
        return None
    if not re.fullmatch(r"\w[\w .-]{0,60}", run) or run.endswith((".", " ")):
        raise ValueError("invalid run name")
    if milestone and not re.fullmatch(r"[0-9A-Za-z_-]+", milestone):
        raise ValueError("invalid milestone id")
    folder = Path("runs") / run / "milestones"
    if not folder.exists():
        raise FileNotFoundError(f"no milestones found in {folder}")
    if milestone:
        path = folder / f"{milestone}.pt"
    else:
        pts = sorted(folder.glob("*.pt"))
        if not pts:
            raise FileNotFoundError(f"no .pt files in {folder}")
        path = pts[-1]
    return Agent.load(path, "cpu")


def _print_result(result: dict) -> None:
    c = result["comprehension"]
    print(f"\n=== {c['headline']} ===", flush=True)
    print(c["summary"], flush=True)
    for w in c.get("warnings") or []:
        print(f"  ! {w}", flush=True)
    adv = c.get("agent_advice") or {}
    if adv.get("available"):
        print("Agent options:", flush=True)
        for o in adv["options"]:
            print(f"  - {o['label']:16s} {round(o['prob'] * 100):3d}%", flush=True)
    elif adv.get("reason"):
        print(f"Agent advice: {adv['reason']}", flush=True)


def _listen_hotkey(combo: str, on_trigger) -> None:
    if sys.platform != "win32":
        raise RuntimeError("global hotkey listener is only supported on Windows")
    from ctypes import wintypes

    mods, vk = parse_hotkey(combo)
    user32 = ctypes.windll.user32
    hotkey_id = 1
    if not user32.RegisterHotKey(None, hotkey_id, mods | 0x4000, vk):
        raise RuntimeError(f"could not register global hotkey {combo!r} (already in use?)")
    print(f"Listening for {combo} (Ctrl+C to quit)...", flush=True)
    msg = wintypes.MSG()
    try:
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) != 0:
            if msg.message == 0x0312 and msg.wParam == hotkey_id:
                on_trigger()
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))
    except KeyboardInterrupt:
        pass
    finally:
        user32.UnregisterHotKey(None, hotkey_id)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Capture a poker table and comprehend the situation.")
    parser.add_argument("--image", help="Path to an existing screenshot image")
    parser.add_argument("--capture", action="store_true", help="Capture the screen or window once")
    parser.add_argument("--monitor", type=int, default=1, help="Monitor index (default 1, 0 = all)")
    parser.add_argument("--window", help="Substring of window title to capture")
    parser.add_argument("--hotkey", help="Global Windows hotkey to trigger capture, e.g. ctrl+alt+s")
    parser.add_argument("--model", help="Local Ollama vision model name")
    parser.add_argument("--host", help="Local Ollama URL (default http://127.0.0.1:11434)")
    parser.add_argument("--run", help="Optional run name in runs/ for agent advice")
    parser.add_argument("--milestone", help="Optional milestone id (defaults to latest)")
    parser.add_argument("--big-blind", type=float, default=None, help="Override big blind size")
    parser.add_argument("--server", help="Optional pokerRL server URL to also push the reading to")
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    args = parser.parse_args(argv)

    agent = _load_agent_from_args(args.run, args.milestone)

    def run_once():
        if args.image:
            raw = Path(args.image).read_bytes()
        else:
            raw, _ = capture_image(monitor=args.monitor, window_title=args.window)
        if args.server:
            server = args.server.rstrip("/")
            body = {
                "image": "data:image/png;base64," + base64.b64encode(raw).decode("ascii"),
                "model": args.model,
                "run": args.run,
                "milestone": args.milestone,
                "big_blind": args.big_blind,
            }
            resp = httpx.post(f"{server}/api/screen/analyze", json=body, timeout=120.0)
            resp.raise_for_status()
            result = resp.json()
        else:
            result = analyze_image(raw, model=args.model, host=args.host,
                                   agent=agent, big_blind=args.big_blind)
        if args.json:
            print(json.dumps(result, indent=2), flush=True)
        else:
            _print_result(result)

    if args.hotkey:
        _listen_hotkey(args.hotkey, lambda: _safe_run(run_once))
    elif args.image or args.capture:
        run_once()
    else:
        parser.print_help()


def _safe_run(fn):
    try:
        fn()
    except Exception as error:
        print(f"Error ({time.strftime('%H:%M:%S')}): {error}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
