"""What would the agent do here? Rebuilds a hand from what one player knows and asks the agent."""

from __future__ import annotations

import threading

from poker_env import Table, VecPoker
from poker_env.cards import cards

from .snapshots import options, state

HERO = 0
_ENV_CACHE = threading.local()


def single_env(agent) -> VecPoker:
    """Reuse a thread-local 1-table VecPoker matching ``agent``."""
    cache = getattr(_ENV_CACHE, "envs", None)
    if cache is None:
        cache = {}
        _ENV_CACHE.envs = cache
    key = (agent.rules.to_json(), agent.raise_sizes, agent.history)
    env = cache.get(key)
    if env is None:
        env = VecPoker(agent.rules, 1, auto_reset=False, threads=1, **agent.env_options)
        cache[key] = env
    return env


def advise(agent, hole: str, board: str, button: int, stacks: list[int], actions: list[dict]) -> dict:
    """Seat 0 holds ``hole``. ``actions`` are everybody's moves so far, in order, in agent chips.

    Raises ValueError when the situation is impossible. The reply says what is missing to go on:
    ``need`` board cards, or the next move of seat ``now.seat``. The other hands are random and
    hidden, and the agent cannot see them either."""
    rules = agent.rules
    if len(cards(hole)) != rules.hole_cards:
        raise ValueError(f"choose {rules.hole_cards} cards of your own")
    if min(stacks, default=0) <= 0:
        raise ValueError("every player needs chips")
    known = len(cards(board))
    table = Table(rules).start_hand(button=button, stacks=stacks, holes={HERO: hole}, board=board)
    for i, action in enumerate(actions):
        if len(table.board) // 2 > known:
            raise ValueError("add the board cards before the next move")
        try:
            if action["kind"] == "raise":
                table.raise_to(action["amount"])
            elif action["kind"] == "fold":
                table.fold()
            elif action["kind"] == "call":
                table.call()
            else:
                raise ValueError("unknown move")
        except ValueError as error:
            raise ValueError(f"move {i + 1} is not possible: {error}") from None
    now = state(table)
    need = 0 if now["done"] else max(0, len(table.board) // 2 - known)
    # Everything the person did not enter is random filler: never show it.
    now["holes"] = [h if p == HERO else "??" * (len(h) // 2) for p, h in enumerate(now["holes"])]
    now["boards"] = [now["boards"][0][: 2 * known]] if now["boards"] else []
    now["rewards"] = None
    choices = None
    if not now["done"] and not need and now["seat"] == HERO:
        env = single_env(agent)
        out = env.load([table])
        probs, amounts = agent.probs(out.obs, out.mask)[0], env.raise_amounts[0]
        choices = options(table, amounts, probs)
        legal = [a for a in range(len(amounts)) if amounts[a] >= 0]
        for choice, a in zip(choices, legal):
            choice["kind"] = ("fold", "call", "raise")[min(a, 2)]
            choice["amount"] = int(amounts[a]) if a > 1 else table.legal.to_call if a else 0
    return {"now": now, "need": need, "legal": None if now["done"] or need else table.legal._asdict(),
            "options": choices}
