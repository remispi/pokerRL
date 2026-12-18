"""Measure one player against another on duplicate deals.

Every deal is played once per seat, with the same cards, so card luck largely cancels out.
Results are in big blinds (minimum bets) won per 100 hands, with a 95% margin of error.
"""

from __future__ import annotations

import numpy as np

from poker_env import Rules, VecPoker
from poker_env import engine as E


def evaluate_detailed(player, opponent, rules: Rules, env_options: dict, deals: int = 8192,
                      seed: int = 0) -> dict:
    """Measure overall and per-position bb/100 (plus 95% margins) on duplicate deals."""
    n = rules.num_players
    env = VecPoker(rules, deals * n, seed=seed, duplicate=n, auto_reset=False, copy=False, **env_options)
    rng = np.random.default_rng(seed)
    hero = np.arange(deals * n) % n
    out = env.reset()
    buttons = env._S[:, E.BUTTON].copy()
    total = out.rewards.astype(np.int64)
    while (out.seat >= 0).any():
        mine = out.seat == hero
        their_mask = (out.seat >= 0) & ~mine
        # Each side only thinks at the tables where it is to act.
        ours = (player.act(env, out._replace(seat=np.where(mine, out.seat, -1)), rng)
                if mine.any() else np.ones(len(hero), dtype=np.int64))
        theirs = (opponent.act(env, out._replace(seat=np.where(mine, -1, out.seat)), rng)
                  if their_mask.any() else np.ones(len(hero), dtype=np.int64))
        actions = np.where(mine, ours, theirs)
        out = env.step(actions)
        total += out.rewards
    won = total[np.arange(len(hero)), hero] / rules.effective_min_bet
    per_deal = won.reshape(deals, n).mean(1) * 100
    margin = float(1.96 * per_deal.std(ddof=1) / np.sqrt(deals)) if deals > 1 else 0.0
    overall = (float(per_deal.mean()), margin)
    pos = (hero - buttons) % n
    by_position = []
    for k in range(n):
        vals = won[pos == k] * 100
        pos_margin = float(1.96 * vals.std(ddof=1) / np.sqrt(deals)) if deals > 1 else 0.0
        by_position.append((float(vals.mean()), pos_margin))
    return {"overall": overall, "by_position": by_position}


def evaluate(player, opponent, rules: Rules, env_options: dict, deals: int = 8192,
             seed: int = 0) -> tuple[float, float]:
    return evaluate_detailed(player, opponent, rules, env_options, deals=deals, seed=seed)["overall"]
