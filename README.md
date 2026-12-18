# pokerRL

A fast, exact poker environment with configurable house rules, an agent that learns it by self-play,
and a local web UI to play against the agent and watch it improve.

```
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu128    # NVIDIA GPU
python -m poker_agent.server                                            # http://127.0.0.1:8000
```

On Windows, you can also double-click `start.bat` (or run it from a terminal) to start local
Ollama if installed, open `http://127.0.0.1:8000`, and launch the web UI using `C:\venvs\pokerRL`
when present. For architecture and implementation details, see `HANDOVER.md`.

Without an NVIDIA GPU, use `pip install torch`; training works but is much slower.
`python -m pytest` runs the tests and `python benchmark.py` measures the environment.

The first run compiles the engine, which takes about a minute; after that it is cached. On Windows,
keep the virtual environment on a short path: Numba fails to load from paths near 260 characters.

## The agent

```
python -m poker_agent.train --name heads-up --minutes 15
python -m poker_agent.train --name heads-up --minutes 30 --resume    # total minutes, not extra
python -m poker_agent.train --name six-max --players 6 --stack 50
python -m poker_agent.train --name plo --rules my_rules.json         # any Rules.to_json() file
```

Training can also be started, stopped and continued from the UI. `--help` lists every setting.

**How it learns.** One network plays every seat at 4,096 tables and improves with PPO. At a quarter of
the tables it faces earlier versions of itself, so that it keeps beating old strategies. The network
treats the four suits alike by design. During training only, a second network (the critic) sees all
the cards in order to tell good decisions from good luck; the player never does.

**Milestones.** At 0, 10K, 30K, 100K, 300K... hands, the first time it beats each bot (confirmed on
fresh hands), and at the end,
the run saves the agent, its results, its opening strategy, and 16 recorded hands. Every milestone
plays the same deals, so the recordings can be compared. Files are in `runs/<name>/milestones/`, and
`runs/` is not committed.

**Results** are in big blinds won per 100 hands against four fixed bots, with a 95% margin of error.
Every deal is played from each seat, which cancels most of the card luck. The equity bot is the only
one that plays sensibly. Beating bots does not mean the agent is hard to exploit: a strong player
may still find holes that these numbers do not show.

**The UI** has six tabs. *Play* deals you in against any milestone and can review a finished hand
with the agent's cards and probabilities. *Advice*, *Screen* and *People* are described below. *Replays* steps through milestone recordings. *Training*
shows progress. It only accepts connections from your own computer.

### Advice on a hand you enter

Enter your cards, the stacks, the button and the blind in your own chips, then each move as it
happened. On your turn the page shows what the agent would do and how often. It needs an agent trained
for the same number of players, and it warns you when the stacks differ much from those it trained
with. It is for studying hands away from the table: poker sites ban such help during a game.

### Reading the screen

In *Screen*, capture a monitor or window (`Alt+S`), or paste/upload a screenshot of a poker table. A
local [Ollama](https://ollama.com/) vision model (for example `ollama pull qwen2.5vl`) reads the
cards, pot, stacks, bets, button and acting player offline, and `pokerRL` computes exact hand
strength, draws, equity, pot odds, SPR and optional agent advice from the snapshot. You can also
trigger captures from anywhere on Windows with a global hotkey:

```
python -m poker_agent.screen --hotkey ctrl+alt+s --server http://127.0.0.1:8000
```

### Testing against people

In *People*, start a test with one agent and a planned number of hands per level, add players as
beginner, regular or strong, and let them take turns on this computer.

- The agent is copied when the test starts, so later training does not change it.
- Every hand counts. An unfinished hand is saved after each move and waits for its player, even after
  a restart. The agent's cards stay hidden from players, except at showdown.
- *Luck removed* takes out the luck of the deal. Each time cards come, the player's chance of winning
  jumps by an amount that averages zero, so subtracting it is fair to everyone and makes the margin of
  error smaller: in simulated hands it took about 40% fewer hands to reach the same margin. After an all-in it is the usual all-in adjustment. Luck in the agent's own random
  choices, and in how hands clash, remains.
- A level gets a verdict only after the planned number of hands. Expect to need thousands.
- The margin of error covers luck in the hands played. It does not say how typical the players are of
  their level, so use several players per level.

Everything is in `human_tests/<name>/`, which is not committed because it holds people's names and
results: `agent.pt`, `players.json` and `hands.jsonl` with every hand and all cards.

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
