"""Record how the agent plays, as plain JSON that the UI can replay.

Every milestone plays the same deals, so you can watch the same hands being played better.
"""

from __future__ import annotations

import numpy as np

from poker_env import Table, VecPoker
from poker_env.cards import RANKS

SHOWCASE_SEED = 20_240
STATUS = ("live", "folded", "all-in", "out")


def describe(table: Table, action: int, amount: int, num_actions: int) -> str:
    """Name of a menu action at this table, e.g. "raise to 60"."""
    legal, facing = table.legal, max(table.bets)
    if action == 0:
        return "fold"
    if action == 1:
        return f"call {legal.to_call}" if legal.to_call else "check"
    if amount >= table.bets[table.seat] + table.stacks[table.seat]:
        return f"all-in {amount}"
    return f"raise to {amount}" if facing else f"bet {amount}"


def state(table: Table) -> dict:
    """Everything visible on the table, hidden cards included."""
    n = table.rules.num_players
    return {
        "seat": table.seat, "street": table.street, "button": table.button, "pot": table.pot,
        "boards": table.boards, "holes": [table.hole(p) for p in range(n)],
        "stacks": table.stacks, "bets": table.bets,
        "status": [STATUS[x] for x in table.statuses],
        "done": table.done, "rewards": table.rewards if table.done else None,
    }


def options(table: Table, amounts, probs) -> list[dict]:
    return [{"label": describe(table, a, int(amount), len(amounts)), "prob": round(float(p), 4)}
            for a, (amount, p) in enumerate(zip(amounts, probs)) if amount >= 0]


def record_hands(agent, opponent=None, count: int = 8, seed: int = SHOWCASE_SEED) -> list[dict]:
    """Play ``count`` fixed deals and keep every step. Without an opponent the agent plays itself;
    otherwise it takes seat 0."""
    env = VecPoker(agent.rules, count, seed=seed, auto_reset=False, **agent.env_options)
    rng = np.random.default_rng(seed)
    hands = [{"steps": []} for _ in range(count)]
    out = env.reset()
    while (out.seat >= 0).any():
        probs = agent.probs(out.obs, out.mask)
        actions = agent.act(env, out, rng)
        if opponent is not None:
            actions = np.where(out.seat == 0, actions, opponent.act(env, out, rng))
        amounts = env.raise_amounts
        for i in np.flatnonzero(out.seat >= 0):
            table, a = env.table(i), actions[i]
            by_agent = opponent is None or out.seat[i] == 0
            hands[i]["steps"].append({
                **state(table), "action": describe(table, a, int(amounts[i, a]), len(amounts[i])),
                "options": options(table, amounts[i], probs[i]) if by_agent else None,
            })
        out = env.step(actions)
    for i, hand in enumerate(hands):
        hand["steps"].append({**state(env.table(i)), "action": None, "options": None})
    return hands


def opening_chart(agent) -> dict | None:
    """What the first player to act does with each of the 169 starting hands."""
    rules = agent.rules
    if rules.hole_cards != 2 or rules.start_street:
        return None
    ranks = [r for r in reversed(RANKS) if RANKS.index(r) >= 13 - rules.deck_size // 4]
    first = Table(rules, seed=0).start_hand(button=0).seat
    if first < 0:
        return None
    tables, names = [], []
    for i, a in enumerate(ranks):
        for j, b in enumerate(ranks):  # suited above the diagonal, offsuit below
            hand = f"{a}s{b}s" if j > i else f"{b}s{a}h"
            names.append(a + b + "s" if j > i else b + a + "o" if j < i else a + b)
            tables.append(Table(rules, seed=0).start_hand(button=0, holes={first: hand}))
    env = VecPoker(rules, len(tables), auto_reset=False, **agent.env_options)
    out = env.load(tables)
    p = agent.probs(out.obs, out.mask)
    cells = [[name, round(float(x[0]), 3), round(float(x[1]), 3), round(float(x[2:].sum()), 3)]
             for name, x in zip(names, p)]
    return {"size": len(ranks), "seat": first, "cells": cells}  # name, fold, call, raise
