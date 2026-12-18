# pokerRL Handover Document

This document explains how `pokerRL` is structured, how each subsystem works, how to run and test it on Windows, and what remains on the roadmap.

---

## 1. Project Overview

`pokerRL` is a Python poker reinforcement learning project consisting of three layers:

1. **`poker_env/`** — A Numba-compiled, rule-driven poker engine supporting vectorized self-play (`VecPoker`) and single-table inspection/branching (`Table`).
2. **`poker_agent/`** — PPO self-play training with a suit-equivariant policy network and privileged critic, bot evaluation on duplicate deals, milestone recording, luck-adjusted human testing, manual hand advice, and local screen reading via Ollama.
3. **`poker_agent/web/`** — A dependency-free local web UI (`index.html`, `app.js`, `style.css`) served from `127.0.0.1:8000` by `poker_agent/server.py`.

---

## 2. Repository Structure

```text
pokerRL/
├── start.bat                  # Windows launcher: starts local Ollama (if installed), opens browser, runs server
├── benchmark.py               # Environment throughput benchmark across table counts & variants
├── pyproject.toml             # Package metadata & optional dependency groups (agent, screen, dev)
├── requirements.txt           # Core runtime & test dependencies
├── README.md                  # User-facing quickstart, rules table, and UI guide
├── HANDOVER.md                # This architecture & implementation handover doc
│
├── poker_env/                 # Compiled poker engine
│   ├── __init__.py            # Public exports: Rules, Table, VecPoker, presets, constants
│   ├── cards.py               # Card encoding (0..51 = rank * 4 + suit) & string parsing
│   ├── rules.py               # Immutable Rules dataclass, compiled integer array R, presets
│   ├── evaluator.py           # Numba bitmask 5..7 card high & A-to-8 low hand evaluator
│   ├── engine.py              # Flat int32 state row layout and @njit game state machine
│   ├── table.py               # Single-table OOP wrapper (Table, Legal, Action)
│   └── vec_env.py             # Multithreaded VecPoker environment & relative observation writer
│
├── poker_agent/               # RL training, evaluation, UI backend, and screen reading
│   ├── __init__.py
│   ├── model.py               # Suit-equivariant Net & Agent wrapper (save/load, probs, act)
│   ├── train.py               # PPO self-play Trainer, GAE advantages, past-version pool, milestones
│   ├── bots.py                # RandomBot, CallBot, ShoveBot, Numba equity(), EquityBot
│   ├── evaluate.py            # Duplicate-deal evaluation (overall & per-position bb/100 ± 95% CI)
│   ├── exploit.py             # Exploiter (best-response PPO vs frozen target) & Greedy wrapper
│   ├── snapshots.py           # Fixed-seed showcase hand recording & 169-hand opening_chart()
│   ├── advice.py              # Reconstruct a hand from hero's POV & return agent action probs
│   ├── luck.py                # AIVAT-style equity-jump luck removal (Luck)
│   ├── humans.py              # Persistent human test storage & luck-adjusted verdicts (HumanTest)
│   ├── screen.py              # Screen/window capture, local Ollama VLM reader, comprehension & hotkey CLI
│   ├── server.py              # Local HTTP server (ThreadingHTTPServer on 127.0.0.1)
│   └── web/
│       ├── index.html         # 6-tab shell: Play, Advice, Screen, People, Replays, Training
│       ├── app.js             # Vanilla JS frontend & SVG/HTML table renderer
│       └── style.css          # Light/dark theme styles
│
├── tests/                     # Pytest suite
│   ├── test_against_pokerkit.py
│   ├── test_agent.py
│   ├── test_evaluator.py
│   ├── test_exploit.py
│   ├── test_humans.py
│   ├── test_rules.py
│   ├── test_screen.py
│   ├── test_server.py
│   └── test_vec_env.py
│
├── runs/                      # Git-ignored training artifacts (e.g. runs/heads-up/)
├── exploits/                  # Git-ignored exploiter runs & reports (e.g. exploits/heads-up-008/)
└── human_tests/               # Git-ignored human test logs & frozen agents
```

---

## 3. How Each Subsystem Works

### 3.1 Poker Engine (`poker_env/`)

- **Cards (`cards.py`)**: Cards are integers `0..51` (`rank * 4 + suit`, with ranks `2..A` = `0..12` and suits `cdhs` = `0..3`).
- **House Rules (`rules.py`)**: `Rules` is a frozen dataclass covering seat count (2–10), stack modes (`reset`, `rebuy`, `freezeout`), Omaha (`hole_cards=4, hole_cards_used=2`), short deck (`lowest_rank`), hi-lo, multiple boards / run-it-twice, blinds/antes/straddles, betting limits (`no_limit`, `pot_limit`, `fixed_limit`), rake, and 7-2 bounties. `rules.compile()` packs these into an `int32` array `R` for Numba.
- **State Machine (`engine.py`)**: Every table is a single flat `int32` row `s` containing scalars (`DONE`, `STREET`, `BUTTON`, `TO_ACT`, `POT`, etc.), per-seat arrays (`STACK`, `START`, `BET`, `TOTAL`, `STATUS`, `ACTED`, `REWARD`), `HOLE`, `BOARD`, `DECK`, and a circular `HIST` buffer of `(seat, street, kind, amount)`. Cloning a table only copies one `int32` row and its `uint64` PRNG word.
- **Evaluator (`evaluator.py`)**: Uses 13-bit per-suit masks (`HIGH`, `TOP5`, `COUNT`, `LOW`, and `straight_table(rules)`). `high_value` returns `category_rank << 20 | kicker_bits`.
- **Vectorized Stepping (`vec_env.py`)**: `VecPoker` steps thousands of tables in parallel with `numba.prange`, produces observations relative to the acting seat (`write_obs`, chips normalized by `effective_min_bet`), legal action masks (`fold`, `check/call`, `raise_sizes` pot fractions, `max_raise`), and `privileged()` hidden cards for training-only critic networks. `duplicate=k` shares deals across groups of `k` tables.

### 3.2 Agent & Training (`poker_agent/model.py`, `train.py`, `bots.py`, `evaluate.py`)

- **Suit-Equivariant Architecture (`model.py`)**: `Net` splits the observation vector into 52-card planes (`1 + rules.boards` public planes, plus `num_players - 1 + boards` hidden planes for the critic) and scalar/history features (`log1p`-scaled). Card planes are reshaped to `(batch, planes, 13, 4)`, permuted by suit, passed through a shared per-suit MLP (`self.suit`), and aggregated across suits with `sum` and `amax` alongside suit-summed rank counts. This guarantees exact suit permutation invariance by construction.
- **PPO Self-Play (`train.py`)**:
  - `Trainer` runs `collect()` over `4096` tables (`steps=64`, `carry=32` so hands spanning an update boundary still finish and are trained on once).
  - At `past_tables=0.25` of tables, one seat trains against a randomly sampled snapshot from the `past` pool (saved every `500,000` hands, max `12` checkpoints) to prevent strategy cycling.
  - `advantages()` computes per-player interleaved GAE traces (`gamma=1`, `gae=0.95`) over complete hands only.
  - PPO clipping (`clip=0.2`), early KL stopping (`max_kl=0.03`), decaying entropy bonus (`0.03 -> 0.003`), Huber critic loss, and `lr` decay (`3e-4` down by 70%).
- **Evaluation & Milestones (`evaluate.py`, `bots.py`, `snapshots.py`)**:
  - `evaluate()` and `evaluate_detailed()` play duplicate deals across all seats against opponents, returning overall and per-position bb/100 with 95% confidence margins.
  - Milestones save at `0`, `10K`, `30K`, `100K`, `300K`, ..., when a bot is first beaten (confirmed on `65,536` fresh hands), and on stop/finish. Each milestone stores `<id>.pt` and `<id>.json` (`opening_chart` + 16 recorded hands on fixed `SHOWCASE_SEED`).
- **Exploiter (`exploit.py`)**:
  - `Exploiter` freezes a target checkpoint (`target.pt`), trains a fresh PPO agent strictly against it across all 4,096 tables (`agent.net` only on learner seats, frozen `target.net` on opponent seats), and writes `latest.pt`, `best.pt`, `metrics.jsonl`, and `report.json` under `exploits/<name>/`.
  - Evaluates both sampled (`Agent`) and deterministic (`Greedy`) policies overall and by position (`BTN/SB`, `BB`, etc.), saving an `opening_chart()` and 8 recorded hands against the target. CLI: `python -m poker_agent.exploit --run heads-up --minutes 5`.

### 3.3 Human Testing, Luck Adjustment & Manual Advice (`humans.py`, `luck.py`, `advice.py`)

- **Luck Removal (`luck.py`)**: `Luck.adjust()` implements AIVAT-style variance reduction by subtracting weighted equity jumps (`WEIGHTS = {"hole": 8.8, "flop": 3.4, "later": 2.2}`, `all-in` weight `1.0`) whenever hole cards or board cards are dealt.
- **Human Tests (`humans.py`)**: `HumanTest` persists frozen `agent.pt`, `test.json`, `players.json`, crash-safe append-only `hands.jsonl`, and per-player `unfinished/<player>.json` states so players cannot abandon bad hands on refresh/restart. Verdicts stay hidden until `target` hands per level are reached.
- **Manual Advice (`advice.py`)**: `advise()` replays `actions` on a `Table(agent.rules)` with hero in seat `0`, validates legality/street transitions, hides unentered cards, and queries `agent.probs()` via a 1-table `VecPoker`.

### 3.4 Screen Reading & Situation Comprehension (`poker_agent/screen.py`)

Designed to work completely offline using a local Ollama vision-language model (`127.0.0.1:11434` / `localhost` only; remote URLs are rejected):

1. **Capture**:
   - `list_monitors()` and `list_windows()` (Win32 `EnumWindows` + `DwmGetWindowAttribute` extended bounds, skipping cloaked/minimized windows).
   - `capture_image()` grabs the selected monitor, window, or rectangle via `mss` and normalizes to PNG (`max_edge=1600`). `prepare_image()` handles uploaded/pasted images.
2. **VLM Extraction**:
   - `list_ollama_models()` and `pick_vision_model()` query `/api/tags` and prioritize vision models (`qwen2.5vl`, `qwen3-vl`, `llama3.2-vision`, `gemma4`, `gemma3`, `minicpm-v`, `llava`, `moondream`, `bakllava`).
   - `read_poker_image()` sends the image to `/api/chat` with `format="json"`, `keep_alive="10m"`, `options={"temperature": 0, "num_predict": 1200}`, and `timeout=180.0`, embedding the exact JSON template in `READING_PROMPT` (using plain JSON mode avoids a GBNF grammar token-loop truncation seen with `qwen2.5vl:3b`). It extracts `is_poker_table`, `hero_cards`, `board_cards`, `pot`, blinds, `button_seat`, `to_act_seat`, per-seat `stack`/`bet`/`status`/`last_action`, `confidence`, and `situation_summary`.
   - `normalize_reading()` canonicalizes card tokens (e.g. `10♥` -> `Th`), removes duplicates, validates street/board counts, and rotates seat indices so hero is always seat `0`.
3. **Deterministic Comprehension & Snapshot Advice**:
   - `describe_hand_and_board()` evaluates exact made hand category via `poker_env.evaluator.high_value`, board texture (`rainbow`/`two-tone`/`monotone`, `paired`/`double-paired`/`trips on board`, `connected`), and draws (`flush draw`, `backdoor flush draw`, `open-ended straight draw`, `gutshot straight draw`).
   - `_snapshot_equity()` computes raw Monte Carlo equity against live/all-in opponents via `poker_agent.bots.equity`.
   - `comprehend_situation()` calculates `positions`, `pot_bb`, `to_call`, `pot_odds`, `effective_stack_bb`, `spr`, an enriched narrative summary (hand/draws/board texture, raw equity compared against pot odds, and SPR depth classification), and an `advice_prefill` payload for the **Advice** tab.
   - `table_from_snapshot()` constructs a mid-hand `Table` directly from the visual snapshot (scaling screen chips to `agent.rules.big_blind` and approximating `START`/`TOTAL` from `pot - sum(bets)`), allowing the trained `Agent` to output action probabilities even when earlier-street action history is not visible.
4. **Global Hotkey & CLI**:
   - `python -m poker_agent.screen` supports single-image analysis (`--image`), one-shot capture (`--capture`), or a Windows system-wide hotkey listener (`--hotkey ctrl+alt+s`) via `user32.RegisterHotKey`. Passing `--server http://127.0.0.1:8000` posts captures to the web server so the **Screen** tab auto-updates.

### 3.5 Local Web Server & UI (`server.py`, `web/`)

- `Handler._check_origin()` enforces `127.0.0.1` / `localhost` `Host` and `Origin` headers.
- Endpoints cover `/api/runs/*`, `/api/games/*`, `/api/advice`, `/api/tests/*`, `/api/train/*`, `/api/exploits/*`, and `/api/screen/{status,latest,analyze}`.
- `app.js` renders 6 tabs (**Play**, **Advice**, **Screen**, **People**, **Replays**, **Training**) without external JS frameworks; **Training** includes launching/monitoring exploiter runs.

### Recent Code Review, Bug Fixes & Optimizations

- **Training & Evaluation Precision/Speed (`model.py`, `train.py`, `exploit.py`, `evaluate.py`, `vec_env.py`)**:
  - Enabled CUDA TF32 matmul precision and `bfloat16` autocast (`autocast_context()`) for policy/critic forward & backward passes while keeping `masked_log_probs()`, GAE, and losses in `float32`.
  - Added a reusable zero-allocation `bool` buffer for `VecPoker.privileged(dtype=np.bool_)` (4× smaller host-to-device transfers).
  - Evaluated the critic only on learner/required seats during `Exploiter.learn()` and past-pool `Trainer.learn()`.
  - Guarded empty minibatches and single-decision batches (`unbiased=False`), `best.pt` updates until `hands > 0`, and `evaluate_detailed(..., deals=1)` margins, and removed unnecessary OpenMP barrier overhead from `vec_env.decode`.
- **Equity & Luck Kernels (`bots.py`, `luck.py`)**:
  - Switched non-Omaha hand evaluations inside `bots.equity` and `luck` to precomputed bitmask `evaluate_masks`, added exact `_share_zero` / `_share_pairs` and Fisher-Yates `_share_mc` kernels without large `argpartition` allocations, and added per-hand street equity caching in `Luck.jumps()`.
- **Screen Reading, Server & UI (`screen.py`, `advice.py`, `server.py`, `web/app.js`)**:
  - Fixed `table_from_snapshot()` when hero has `0` chips, distributed `prior_pot` remainders evenly, aligned board deck placement with `engine.py`, clamped scaled chip values to `MAX_CHIPS`, and clamped `opponents` in `_snapshot_equity()`.
  - Upgraded `_snapshot_equity()` to 20,000 samples (exact 990-combo enumeration on heads-up river), distinguished `double gutshot straight draw` in `_straight_draws()`, cached compiled `Rules`/`VecPoker(1)` instances in `advice.single_env`, and eliminated double PNG encoding in `capture_image()`.
  - Fixed `server.read_metrics()` so long exploit runs retain all `"sampled"` evaluation points, guarded `advisers` (4-entry LRU), `summaries`, and `games` lookups with `self.lock`, and gated 5-second UI polling in `app.js` (`updateExploits`) with a data signature so replay playback is not reset.
- **Measured Benchmark Improvements** (on RTX 4060 Laptop GPU under external host GPU load):
  - `Luck.equity` preflop (20 calls): `233.2 ms -> 9.82 ms/call` (**23.8× faster**); flop: `1.12 ms -> 0.27 ms/call` (**4.2× faster**).
  - `EquityBot` vs `CallBot` (1,024 duplicate deals): `432 -> 10,106 hands/s` (**23.4× faster**).
  - `screen._snapshot_equity` flop: `88.5 ms/call` (4k samples) -> `2.16 ms/call` (20k samples, **40.9× faster**).
  - End-to-end GPU updates (4 updates at 4,096 tables): `Trainer` `2,031 -> 3,098 hands/s` (**1.53× faster**); `Exploiter` `2,399 -> 4,960 hands/s` (**2.07× faster**).

---

## 4. Setup, Running, and Testing

### Environment (Windows)
Numba can fail to load on Windows from very long paths (near 260 characters), so keep the virtual environment on a short path such as `C:\venvs\pokerRL` (provisioned on this machine with Python 3.13.3, CUDA PyTorch `2.11.0+cu128` on NVIDIA RTX 4060 Laptop GPU 8 GB, `numba==0.68.1`, `httpx`, `mss`, `pillow`, `pytest`, and `pokerkit`):

```powershell
uv venv C:\venvs\pokerRL --python 3.13
uv pip install --python C:\venvs\pokerRL\Scripts\python.exe -r requirements.txt
uv pip install --python C:\venvs\pokerRL\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu128
```

### Launching the App
- Double-click `start.bat` (or run `.\start.bat`), which starts `ollama serve` if Ollama is installed and not already running, opens `http://127.0.0.1:8000`, and starts `poker_agent.server` using `C:\venvs\pokerRL\Scripts\python.exe`.
- For local screen reading, Ollama `0.40.23` is installed locally with `qwen2.5vl:3b` (3.2 GB, fits comfortably in 8 GB VRAM). On a fresh setup, install Ollama and pull a vision model:
  ```powershell
  ollama pull qwen2.5vl:3b    # fast 3.2 GB option for 8 GB VRAM (or `ollama pull qwen2.5vl`)
  ```
- Optional OS-wide hotkey capture feeding the UI:
  ```powershell
  C:\venvs\pokerRL\Scripts\python.exe -m poker_agent.screen --hotkey ctrl+alt+s --run heads-up --server http://127.0.0.1:8000
  ```

### Running Tests
The `tests/` directory contains 9 test modules: `test_against_pokerkit.py`, `test_agent.py`, `test_evaluator.py`, `test_exploit.py`, `test_humans.py`, `test_rules.py`, `test_screen.py` (mocks Ollama HTTP calls and capture), `test_server.py`, and `test_vec_env.py`.
- Screen & server tests:
  ```powershell
  C:\venvs\pokerRL\Scripts\python.exe -m pytest tests/test_screen.py tests/test_server.py -v
  ```
- Full test suite (~10 minutes on idle CPU due to exhaustive evaluator and PokerKit fuzzing checks):
  ```powershell
  C:\venvs\pokerRL\Scripts\python.exe -m pytest
  ```

---

## 5. Current State, Git Branches & Planned Next Steps

- **RL primer**: See `README.md` (*A short lesson on reinforcement learning (as used in pokerRL)*) for a conceptual walkthrough linking PPO, the privileged critic, suit equivariance, self-play, and evaluation to the codebase.
- **Git & branches**: `main` and `training` are synced at the latest tip and pushed to `origin/main` (alongside `origin/fast-env`); `origin/environment` and the earlier contributor's commits are left untouched. New commits list only `Rémi <84082813+remispi@users.noreply.github.com>` as author. `runs/` and `human_tests/` are git-ignored.

- **Current baseline (`runs/heads-up/`, 21,331,456 hands, 25 min, 100 BB heads-up)**:
  - Milestone `008.json` results (bb/100 ± 95% margin): random `+225 ± 20`, caller `+284 ± 14`, shover `+64 ± 15`, equity `+40 ± 12`.
  - Known weaknesses: folds `22` on the button ~99.6% of the time in `008.json`, and stopped improving against `EquityBot` around ~12.5M hands.
  - 6-player training is supported by the engine/trainer but only lightly tested.
- **Planned roadmap**:
  1. **Exploiter**: Freeze the agent and train a counter-agent to measure exploitability.
  2. **Regularized self-play (MMD)**: Replace plain PPO with MMD self-play and verify lower exploitability via the exploiter.
  3. **Multi-stack & 6-max**: Train across varied stack depths, then scale 6-player runs.
  4. **Human trials**: Friend trial first, followed by larger samples per skill level.
  5. **Hand history import**: Parse text hand histories and rank hero vs. agent disagreements.
  6. **River solver**: Small exact solver for heads-up river spots.
