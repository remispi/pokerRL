"""Screen capture, local Ollama reading, situation comprehension, and server endpoints."""

import base64
import io
import json
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from poker_agent import screen  # noqa: E402
from poker_agent.advice import advise  # noqa: E402
from poker_agent.model import Agent  # noqa: E402
from poker_env import holdem  # noqa: E402

from test_server import call, runs  # noqa: E402, F401


def _png_bytes(width=320, height=200, color=(47, 107, 85)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _sample_reading(**overrides):
    base = {
        "is_poker_table": True,
        "source_hint": "pokerRL UI",
        "num_players": 2,
        "hero_seat": 1,
        "button_seat": 1,
        "to_act_seat": 1,
        "street": "flop",
        "hero_cards": ["A♠", "10♥"],
        "board_cards": ["Ks", "7s", "2d"],
        "pot": 60,
        "small_blind": 5,
        "big_blind": 10,
        "ante": 0,
        "seats": [
            {"seat": 0, "name": "Villain", "stack": 940, "bet": 30, "status": "live",
             "cards": ["??", "??"], "last_action": "bet 30"},
            {"seat": 1, "name": "Hero", "stack": 970, "bet": 0, "status": "live",
             "cards": ["As", "Th"], "last_action": "check"},
        ],
        "situation_summary": "Heads-up on Ks7s2d; hero faces a half-pot continuation bet.",
        "confidence": "high",
        "warnings": [],
    }
    return {**base, **overrides}


def test_ollama_url_must_be_local(monkeypatch):
    assert screen.ollama_url("http://127.0.0.1:11434/") == "http://127.0.0.1:11434"
    assert screen.ollama_url("localhost:11434") == "http://localhost:11434"
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    assert screen.ollama_url() == "http://127.0.0.1:11434"
    for remote in ("https://api.openai.com/v1", "http://192.168.1.50:11434", "ftp://localhost:11434"):
        with pytest.raises(ValueError):
            screen.ollama_url(remote)


def test_vision_model_selection_and_unreachable_error(monkeypatch):
    assert screen.pick_vision_model(["llama3.1:8b", "gemma3:12b", "qwen2.5vl:7b"]) == "qwen2.5vl:7b"
    assert screen.pick_vision_model(["llama3.1:8b", "mistral:latest"]) is None

    def fail(*_a, **_kw):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(screen.httpx, "get", fail)
    with pytest.raises(RuntimeError, match="not reachable"):
        screen.list_ollama_models()


def test_card_and_reading_normalization_rotates_hero_to_seat_zero():
    assert screen.normalize_card("10♥") == "Th"
    assert screen.normalize_card("as") == "As"
    assert screen.normalize_card("Ace of Spades") == "As"
    assert screen.normalize_card("bad") is None

    reading = screen.normalize_reading(_sample_reading())
    assert reading["hero_seat"] == 0
    assert reading["button_seat"] == 0
    assert reading["to_act_seat"] == 0
    assert reading["hero_cards"] == ["As", "Th"]
    assert reading["board_cards"] == ["Ks", "7s", "2d"]
    assert [s["name"] for s in reading["seats"]] == ["Hero", "Villain"]
    assert reading["seats"][1]["cards"] == []
    assert reading["warnings"] == []

    dup = screen.normalize_reading(_sample_reading(board_cards=["As", "7s", "2d"], street="turn"))
    assert dup["board_cards"] == ["7s", "2d"]
    assert any("duplicate" in w.lower() for w in dup["warnings"])
    assert any("2 cards" in w for w in dup["warnings"])


def test_hand_board_and_situation_comprehension():
    assert screen.hand_class(["Ah", "Kd"]) == "AKo"
    assert screen.hand_class(["7c", "7d"]) == "77"

    info = screen.describe_hand_and_board(["As", "Qs"], ["Ks", "7s", "2c"])
    assert info["made_hand"] == "high card"
    assert "two-tone" in info["board_texture"]
    assert "flush draw" in info["draws"]

    straight_info = screen.describe_hand_and_board(["Jc", "Tc"], ["9d", "8h", "2s"])
    assert "open-ended straight draw" in straight_info["draws"]

    assert screen.seat_positions(2, 0) == ["BTN/SB", "BB"]
    assert screen.seat_positions(6, 2) == ["HJ", "CO", "BTN", "SB", "BB", "UTG"]

    reading = screen.normalize_reading(_sample_reading())
    agent = Agent(holdem(num_players=2), width=32, device="cpu")
    comp = screen.comprehend_situation(reading, agent=agent)
    assert comp["is_poker_table"]
    assert comp["metrics"]["hero_position"] == "BTN/SB"
    assert comp["metrics"]["pot"] == 60
    assert comp["metrics"]["to_call"] == 30
    assert comp["metrics"]["pot_odds"] == pytest.approx(30 / 90, abs=1e-3)
    assert comp["metrics"]["spr"] == pytest.approx(970 / 60, abs=0.05)
    assert 0.2 <= comp["metrics"]["equity"] <= 0.7
    assert "pot odds" in comp["summary"]
    assert "SPR" in comp["summary"]
    assert comp["agent_advice"]["available"]
    assert sum(o["prob"] for o in comp["agent_advice"]["options"]) == pytest.approx(1.0, abs=1e-3)


def test_prefill_snapshot_matches_advise_preflop():
    agent = Agent(holdem(num_players=2), width=32, device="cpu")
    reading = screen.normalize_reading(_sample_reading(
        hero_seat=0, button_seat=0, to_act_seat=0, street="preflop",
        hero_cards=["As", "Kd"], board_cards=[], pot=15,
        seats=[
            {"seat": 0, "name": "Hero", "stack": 995, "bet": 5, "status": "live", "cards": ["As", "Kd"], "last_action": ""},
            {"seat": 1, "name": "Villain", "stack": 990, "bet": 10, "status": "live", "cards": [], "last_action": ""},
        ],
    ))
    comp = screen.comprehend_situation(reading, agent=agent)
    direct = advise(agent, "AsKd", "", 0, [1000, 1000], [])
    snap_probs = {o["kind"]: o["prob"] for o in comp["agent_advice"]["options"] if o["kind"] != "raise"}
    dir_probs = {o["kind"]: o["prob"] for o in direct["options"] if o["kind"] != "raise"}
    assert snap_probs == pytest.approx(dir_probs, abs=1e-3)


def test_non_poker_table_and_prepare_image():
    raw = _png_bytes(2400, 1200)
    png, meta = screen.prepare_image(raw, max_edge=800)
    assert meta == {"width": 800, "height": 400}
    assert png.startswith(b"\x89PNG")
    with pytest.raises(ValueError):
        screen.prepare_image(b"not an image")

    non_poker = screen.normalize_reading({
        "is_poker_table": False, "source_hint": "desktop", "num_players": 2,
        "hero_seat": 0, "button_seat": None, "to_act_seat": None, "street": "unknown",
        "hero_cards": [], "board_cards": [], "pot": None, "small_blind": None,
        "big_blind": None, "ante": None, "seats": [], "situation_summary": "A code editor.",
        "confidence": "high", "warnings": [],
    })
    comp = screen.comprehend_situation(non_poker)
    assert not comp["is_poker_table"] and not comp["agent_advice"]["available"]


def test_read_poker_image_with_mock_ollama(monkeypatch):
    def fake_get(url, timeout=3.0):
        assert url.endswith("/api/tags")
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"models": [{"name": "llama3:8b", "size": 1}, {"name": "qwen2.5vl:7b", "size": 2}]},
        )

    def fake_post(url, json=None, timeout=90.0):
        assert url.endswith("/api/chat") and json["model"] == "qwen2.5vl:7b"
        assert len(json["messages"][1]["images"]) == 1
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"message": {"content": "```json\n" + _sample_json() + "\n```"}},
        )

    def _sample_json():
        return json.dumps(_sample_reading())

    monkeypatch.setattr(screen.httpx, "get", fake_get)
    monkeypatch.setattr(screen.httpx, "post", fake_post)
    result = screen.analyze_image(_png_bytes())
    assert result["reading"]["model"] == "qwen2.5vl:7b"
    assert result["reading"]["hero_cards"] == ["As", "Th"]
    assert result["comprehension"]["is_poker_table"]


def test_capture_and_hotkey_parsing(monkeypatch):
    assert screen.parse_hotkey("ctrl+alt+s") == (0x0002 | 0x0001, ord("S"))
    assert screen.parse_hotkey("shift+f8") == (0x0004, 0x77)
    for bad in ("s", "mega+s", "ctrl+unknown"):
        with pytest.raises(ValueError):
            screen.parse_hotkey(bad)

    class FakeMss:
        monitors = [
            {"left": 0, "top": 0, "width": 1920, "height": 1080},
            {"left": 0, "top": 0, "width": 1920, "height": 1080},
        ]

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def grab(self, box):
            img = Image.new("RGB", (box["width"], box["height"]), (20, 80, 50))
            return SimpleNamespace(size=img.size, rgb=img.tobytes())

    monkeypatch.setattr(screen.mss, "mss", FakeMss)
    monkeypatch.setattr(screen, "list_windows", lambda: [
        {"hwnd": 42, "title": "pokerRL - Chrome", "rect": {"left": 100, "top": 50, "width": 900, "height": 700}},
    ])
    png, meta = screen.capture_image(window_title="pokerRL")
    assert png.startswith(b"\x89PNG") and meta["title"] == "pokerRL - Chrome"
    assert (meta["width"], meta["height"]) == (900, 700)
    with pytest.raises(ValueError):
        screen.capture_image(monitor=9)


def test_server_screen_endpoints(call, monkeypatch):  # noqa: F811
    monkeypatch.setattr(screen, "list_ollama_models", lambda *_a, **_kw: [
        {"name": "qwen2.5vl:7b", "size": 1, "vision": True},
    ])
    monkeypatch.setattr(screen, "list_monitors", lambda: [{"id": 1, "left": 0, "top": 0, "width": 800, "height": 600}])
    monkeypatch.setattr(screen, "list_windows", lambda: [])
    monkeypatch.setattr(screen, "read_poker_image", lambda *_a, **_kw: {
        **screen.normalize_reading(_sample_reading()), "model": "qwen2.5vl:7b", "image": {"width": 320, "height": 200},
    })

    status, st = call("/api/screen/status")
    assert status == 200 and st["ollama_ok"] and st["selected_model"] == "qwen2.5vl:7b"

    assert call("/api/screen/latest") == (200, {"result": None})

    # Large base64 screenshot (>10 KB) is accepted on /api/screen/analyze while other routes keep 10 KB cap.
    big_png = _png_bytes(1200, 900)
    padded = base64.b64encode(big_png + b"\x00" * 12000).decode("ascii")
    status, reply = call("/api/screen/analyze", {
        "image": f"data:image/png;base64,{padded}",
        "run": "duel",
        "milestone": "000",
    })
    assert status == 200, reply
    assert reply["seq"] == 1
    assert reply["comprehension"]["agent_advice"]["available"]
    assert call("/api/screen/latest")[1]["result"]["seq"] == 1

    assert call("/api/screen/analyze", {"image": "%%%not-base64%%%"})[0] == 400
    assert call("/api/advice", {"pad": "x" * 12000})[0] == 400


def test_snapshot_edge_cases_and_straight_draws():
    from poker_env import engine as E

    rules = holdem(num_players=2)
    agent = Agent(rules, width=32, device="cpu")
    # Zero stack forces hero all-in -> table.done is True and snapshot advice is unavailable.
    t_allin = screen.table_from_snapshot(
        rules, button=0, pot=61, board="Ks7s2d", hero_hole="AsTh",
        stacks=[0, 970], bets=[10, 10], statuses=["live", "live"], to_act=0,
    )
    assert t_allin.done
    assert sum(t_allin._s[E.TOTAL : E.TOTAL + 2]) == t_allin._s[E.POT]
    deck = t_allin._s[E.DECK : E.DECK + rules.deck_size].tolist()
    assert deck[2 * rules.hole_cards : 2 * rules.hole_cards + 3] == t_allin._s[E.BOARD : E.BOARD + 3].tolist()

    zero_reading = screen.normalize_reading(_sample_reading(
        hero_seat=0, button_seat=0, to_act_seat=0,
        seats=[
            {"seat": 0, "name": "Hero", "stack": 0, "bet": 10, "status": "live", "cards": ["As", "Th"], "last_action": ""},
            {"seat": 1, "name": "Villain", "stack": 970, "bet": 10, "status": "live", "cards": ["??", "??"], "last_action": ""},
        ],
    ))
    comp = screen.comprehend_situation(zero_reading, agent=agent)
    assert not comp["agent_advice"]["available"]

    # High opponent count clamps safely and HU river royal flush is exact 1.0.
    eq10 = screen._snapshot_equity(["As", "Ah"], ["Ks", "7s", "2d"], opponents=10, samples=200)
    assert 0.0 <= eq10 <= 1.0
    assert screen._snapshot_equity(["As", "Ks"], ["Qs", "Js", "Ts", "2c", "3d"], opponents=1) == pytest.approx(1.0)

    # Straight draws: OESD (8-9-T-J), double gutshot (5-7-8-9-J), and one-way gutshots (A-2-3-4 / J-Q-K-A).
    assert screen.describe_hand_and_board(["Jc", "Tc"], ["9d", "8h", "2s"])["draws"] == ["open-ended straight draw"]
    assert screen.describe_hand_and_board(["Jc", "9d"], ["8h", "7s", "5c"])["draws"] == ["double gutshot straight draw"]
    assert screen.describe_hand_and_board(["As", "2c"], ["3d", "4h", "9c"])["draws"] == ["gutshot straight draw"]
    assert screen.describe_hand_and_board(["As", "Kd"], ["Qc", "Jh", "2s"])["draws"] == ["gutshot straight draw"]


def test_screen_validation_and_security_guards():
    for bad in ("http://user:pw@127.0.0.1:11434", "http://127.0.0.1:11434/?x=1", "http://localhost:11434#frag"):
        with pytest.raises(ValueError):
            screen.ollama_url(bad)

    # Boolean indices are ignored rather than coerced to seat 0/1, and placeholder hero_cards fall back to seat 0 cards.
    reading = screen.normalize_reading(_sample_reading(
        num_players=True, hero_seat=0, button_seat=True, to_act_seat=False,
        hero_cards=["??", "??"],
        seats=[
            {"seat": 0, "name": "Hero", "stack": 970, "bet": 0, "status": "live",
             "cards": ["As", "Kd"], "last_action": ""},
            {"seat": 1, "name": "Villain", "stack": 940, "bet": 30, "status": "live",
             "cards": [], "last_action": ""},
        ],
    ))
    assert reading["num_players"] == 2
    assert reading["button_seat"] is None and reading["to_act_seat"] is None
    assert reading["hero_cards"] == ["As", "Kd"]

    with pytest.raises(ValueError, match="to_act"):
        screen.table_from_snapshot(
            holdem(num_players=2), button=0, pot=15, board="", hero_hole="AsKd",
            stacks=[995, 990], bets=[5, 10], statuses=["live", "live"], to_act=2,
        )
    with pytest.raises(ValueError, match="invalid"):
        screen._load_agent_from_args("../runs", None)
    with pytest.raises(ValueError, match="invalid"):
        screen._load_agent_from_args("heads-up", "../latest")
