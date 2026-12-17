# pokerRL

A fast, exact poker environment for reinforcement learning, with configurable house rules.

```
pip install -r requirements.txt
python -m pytest        # 101 tests, a couple of minutes
python benchmark.py
```

The first run compiles the engine, which takes about a minute; after that it is cached. On Windows,
keep the virtual environment on a short path: Numba fails to load from paths near 260 characters.

## Many tables, for training

```python
import numpy as np
from poker_env import VecPoker, holdem

env = VecPoker(holdem(num_players=6), num_tables=4096, seed=0, raise_sizes=(0.5, 1.0))
obs, mask, seat, rewards, done = env.reset()
rng = np.random.default_rng(0)
for _ in range(100):
    actions = (rng.random(mask.shape) * mask).argmax(1)  # random legal action per table
    obs, mask, seat, rewards, done = env.step(actions)
```

- Actions are fold, check/call, each of `raise_sizes` (fractions of the pot, 0 = minimum raise), then
  the maximum raise. `mask` says which are legal. `env.step_raw(kinds, amounts)` bets exact amounts.
- `obs` is what the seat about to act can see, with seats counted from that player and chips in
  minimum bets. `env.layout` names each block of features.
- A finished table deals its next hand in the same step. `rewards` (chips won per seat) and `done`
  describe the hand that ended. Use `auto_reset=False` to keep finished tables as they are.
- `copy=False` is faster, but the next call overwrites the arrays you were given.

## One table, for analysis and tests

```python
from poker_env import Table, holdem

t = Table(holdem(num_players=3)).start_hand(button=0, holes={0: "AsAh"}, board="Kd7c2s")
t.raise_to(30).call().fold()
print(t, t.legal)
branch = t.clone().check()  # explore without touching t
```

## House rules

Presets `holdem`, `limit_holdem`, `omaha`, `short_deck` and `bomb_pot` accept any of these options.
`rules.to_json()` and `Rules.from_json()` save and load them.

| Option | Meaning |
|---|---|
| `num_players`, `starting_stack` | 2-10 seats; one stack for all, or one per seat |
| `stack_mode` | `reset` every hand, `rebuy` when broke, or `freezeout` until one player is left |
| `hole_cards`, `hole_cards_used` | 2-6 cards; use any, or exactly 2 (Omaha) |
| `board_cards` | cards dealt before each betting round, default `(0, 3, 1, 1)` |
| `lowest_rank`, `ace_plays_low`, `hand_order` | stripped decks, the wheel, reordered hand rankings |
| `hi_lo` | split with an eight-or-better low |
| `boards`, `run_it` | several boards, or several runouts after an all-in |
| `small_blind`, `big_blind`, `straddles`, `button_blind` | live forced bets; after a button blind the small blind acts first |
| `ante`, `ante_type`, `ante_first` | paid by `each` player, the `big_blind` or the `button`; which goes first if short |
| `start_street` | 1 for bomb pots: antes, then straight to the flop |
| `betting` | `no_limit`, `pot_limit` or `fixed_limit` |
| `min_bet`, `limit_bets`, `max_bets_per_street`, `uncap_heads_up` | bet sizes and raise caps |
| `reopen_percent` | share of a full raise an all-in needs to reopen betting (100 = full, 50 = half, 0 = any) |
| `pot_limit_antes` | whether antes count in the preflop pot-limit maximum |
| `chip_unit`, `odd_chip` | smallest chip when splitting, and who gets the odd one first |
| `rake_percent`, `rake_cap`, `no_flop_no_drop` | rake |
| `seven_deuce_bounty` | everyone dealt in pays a sole winner holding 7-2 |

Where rooms differ and there is no option, the engine does this:

- Calling a big blind posted short costs the full big blind.
- The big blind is the first bet towards the raise cap, and `uncap_heads_up` applies as soon as two
  players remain.
- A straddle doubles the first minimum raise. Players too short to straddle skip it.
- In fixed limit, a short all-in is completed to the full bet.
- Raising is not offered when no opponent has chips left to call.
- The button moves to the next player with chips (no dead button).
- With several boards or runs, odd chips go to the first board; in hi-lo, to the high hand.

## How it is checked

- The evaluator is run on all 2,598,960 five-card and 133,784,560 seven-card hands, and compared with
  a naive version for Omaha, hi-lo, short deck and custom rankings.
- Thousands of random hands are played in lockstep with [PokerKit](https://github.com/uoftcprg/pokerkit),
  comparing the player to act, legal amounts and payouts at every step.
- Each house rule has hand-worked cases, and chips, cards and hidden information are checked on
  random play.
