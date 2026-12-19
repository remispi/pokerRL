"""Many tables stepped at once by compiled, multithreaded code."""

from __future__ import annotations

from typing import NamedTuple

import numba
import numpy as np
from numba import njit, prange

from . import engine as E
from .engine import *  # noqa: F403
from .evaluator import straight_table
from .rules import *  # noqa: F403
from .rules import MAX_HOLE, Rules

SEAT_FEATURES = ("stack", "bet", "total_bet", "start_stack", "live", "all_in", "folded", "button")
SCALARS = ("pot", "to_call", "min_raise_to", "max_raise_to", "pot_odds", "players_left", "num_bets")
MAX_IDLE_HANDS = 10_000


class Step(NamedTuple):
    obs: np.ndarray  # (tables, obs_size) float32, seen from the seat about to act
    mask: np.ndarray  # (tables, num_actions) bool, legal actions
    seat: np.ndarray  # (tables,) seat about to act, -1 if the hand is over
    rewards: np.ndarray  # (tables, players) chips won or lost by hands that just ended
    done: np.ndarray  # (tables,) True if the action ended a hand


def obs_layout(rules: Rules, history: int) -> dict[str, slice]:
    """Where each block of features sits in an observation vector."""
    n, streets = rules.num_players, len(rules.board_cards)
    sizes = {
        "hole": 52,
        "board": 52 * rules.boards,
        "street": streets,
        "seats": n * len(SEAT_FEATURES),
        "scalars": len(SCALARS),
        "history": history * (n + 3 + streets + 1),
    }
    layout, at = {}, 0
    for name, size in sizes.items():
        layout[name] = slice(at, at + size)
        at += size
    return layout


@njit(cache=True, error_model="numpy")
def write_obs(s, R, me, history, bounds, out):
    """Everything seat ``me`` may know, and nothing else. Seats are relative: 0 = me, 1 = my left.
    Chip amounts are in units of the minimum bet."""
    n, streets = R[R_PLAYERS], R[R_STREETS]
    scale = np.float32(1.0 / R[R_MIN_BET])
    out[:] = 0
    for c in range(R[R_HOLE]):
        card = s[HOLE + me * MAX_HOLE + c]
        if card >= 0:
            out[card] = 1
    at = 52
    for b in range(R[R_BOARDS]):
        for k in range(s[BOARD_LEN]):
            out[at + s[BOARD + 5 * b + k]] = 1
        at += 52
    out[at + s[STREET]] = 1
    at += streets
    left = 0
    p = me
    for _ in range(n):
        status = s[STATUS + p]
        out[at] = s[STACK + p] * scale
        out[at + 1] = s[BET + p] * scale
        out[at + 2] = s[TOTAL + p] * scale
        out[at + 3] = s[START + p] * scale
        out[at + 4] = status == LIVE
        out[at + 5] = status == ALL_IN
        out[at + 6] = status == FOLDED
        out[at + 7] = p == s[BUTTON]
        left += status == LIVE or status == ALL_IN
        at += 8
        p = p + 1 if p + 1 < n else 0
    out[at] = s[POT] * scale
    to_call, lo, hi = bounds
    if s[TO_ACT] == me:
        out[at + 1], out[at + 2], out[at + 3] = to_call * scale, lo * scale, hi * scale
        if to_call:
            out[at + 4] = to_call / (s[POT] + to_call)
    out[at + 5], out[at + 6] = left, s[NUM_BETS]
    at += 7
    size = R[R_HISTORY]
    slot = np.int64(s[HIST_LEN]) % size
    for _ in range(min(history, s[HIST_LEN], size)):  # most recent first
        slot = slot - 1 if slot > 0 else size - 1
        h = HIST + 4 * slot
        seat = s[h] - me
        out[at + (seat if seat >= 0 else seat + n)] = 1
        out[at + n + s[h + 2]] = 1
        out[at + n + 3 + s[h + 1]] = 1
        out[at + n + 3 + streets] = s[h + 3] * scale
        at += n + 3 + streets + 1


@njit(cache=True, error_model="numpy")
def write_actions(s, R, menu, bounds, amounts):
    """Amount of each menu action, -1 if illegal: fold, check/call, raise sizes..., maximum raise."""
    to_call, lo, hi = bounds
    if to_call > 0:
        amounts[0] = 0
    amounts[1] = to_call
    if hi == 0:
        return
    amounts[len(amounts) - 1] = hi
    unit = R[R_UNIT]
    pot = np.int64(s[POT]) + to_call
    last = np.int64(0)
    for k in range(len(menu)):
        if menu[k] == 0:
            to = lo
        else:
            to = s[CUR_BET] + (pot * menu[k] + 500) // 1000
            to = (to + unit // 2) // unit * unit
        if lo <= to < hi and to > last:  # never two actions for the same bet
            amounts[2 + k] = last = to


@njit(cache=True, error_model="numpy")
def refresh_row(s, R, menu, history, amounts, obs, mask):
    """Write one table's legal actions and observation; returns the seat to act."""
    amounts[:] = -1
    me = s[TO_ACT]
    if s[DONE]:
        mask[:] = False
        obs[:] = 0
        return -1
    bounds = legal(s, R)
    write_actions(s, R, menu, bounds, amounts)
    for a in range(len(amounts)):
        mask[a] = amounts[a] >= 0
    write_obs(s, R, me, history, bounds, obs)
    return me


@njit(cache=True, error_model="numpy", parallel=True)
def refresh(S, R, menu, history, amounts, obs, mask, seat):
    for i in prange(len(S)):
        seat[i] = refresh_row(S[i], R, menu, history, amounts[i], obs[i], mask[i])


@njit(cache=True, error_model="numpy")
def new_hand(s, R, T, rng, i, stacks, rewards, auto):
    """Start a hand. With auto, skip hands the blinds finish before anyone can act, adding up
    their results. False if no hand with a decision could be found."""
    for _ in range(MAX_IDLE_HANDS):
        if not next_hand(s, R, T, rng, i, stacks):
            return False
        if not s[DONE]:
            return True
        for p in range(R[R_PLAYERS]):
            rewards[p] += s[REWARD + p]
        if not auto:
            return True
    return False


@njit(cache=True, error_model="numpy", parallel=True)
def reset_tables(S, R, T, rng, stacks, which, auto, rewards):
    failed = 0
    for i in prange(len(S)):
        rewards[i] = 0
        if which[i]:
            failed += not new_hand(S[i], R, T, rng, i, stacks[i], rewards[i], auto)
    return failed


@njit(cache=True, error_model="numpy")
def first_illegal(S, R, kinds, values):
    """Index of the first illegal action, or -1. Fills in the amounts of calls."""
    for i in range(len(S)):
        if S[i, DONE]:
            continue
        to_call, lo, hi = legal(S[i], R)
        k = kinds[i]
        ok = (k == CALL or (k == FOLD and to_call > 0)
              or (k == RAISE and hi > 0 and lo <= values[i] <= hi))
        if not ok:
            return i
        if k == CALL:
            values[i] = to_call
    return -1


@njit(cache=True, error_model="numpy")
def first_bad_choice(S, amounts, actions):
    for i in range(len(S)):
        if not S[i, DONE]:
            a = actions[i]
            if a < 0 or a >= amounts.shape[1] or amounts[i, a] < 0:
                return i
    return -1


@njit(cache=True, error_model="numpy", parallel=True)
def step_tables(S, R, T, rng, stacks, kinds, values, auto, rewards, done,
                menu, history, amounts, obs, mask, seat):
    failed = 0
    for i in prange(len(S)):
        s = S[i]
        rewards[i] = 0
        done[i] = False
        if s[DONE]:
            continue
        play(s, R, T, kinds[i], values[i])
        if s[DONE]:
            done[i] = True
            for p in range(R[R_PLAYERS]):
                rewards[i, p] = s[REWARD + p]
            if auto:
                failed += not new_hand(s, R, T, rng, i, stacks[i], rewards[i], True)
        seat[i] = refresh_row(s, R, menu, history, amounts[i], obs[i], mask[i])
    return failed


@njit(cache=True, error_model="numpy")
def validate_and_decode(S, amounts, actions, kinds, values):
    """Validate actions and decode into (kinds, values) in one pass. Returns first bad index or -1."""
    ncols = amounts.shape[1]
    for i in range(len(S)):
        if not S[i, DONE]:
            a = actions[i]
            if a < 0 or a >= ncols:
                return i
            amt = amounts[i, a]
            if amt < 0:
                return i
            kinds[i] = RAISE if a > RAISE else a
            values[i] = amt
    return -1


@njit(cache=True, error_model="numpy", parallel=True)
def observe_seat(S, R, seat, history, out):
    for i in prange(len(S)):
        s = S[i]
        bounds = legal(s, R) if s[TO_ACT] == seat else (0, 0, 0)
        write_obs(s, R, seat, history, bounds, out[i])


@njit(cache=True, error_model="numpy", parallel=True)
def write_privileged(S, R, seat, out):
    """Hidden information relative to each acting seat: the other hands, then every board to come."""
    n = R[R_PLAYERS]
    base = DECK + n * R[R_HOLE]
    width = R[R_BOARD_AFTER + R[R_STREETS] - 1]
    for i in prange(len(S)):
        s = S[i]
        out[i] = False
        if seat[i] < 0:
            continue
        for k in range(1, n):
            p = (seat[i] + k) % n
            if s[STATUS + p] == LIVE or s[STATUS + p] == ALL_IN:
                for c in range(R[R_HOLE]):
                    out[i, 52 * (k - 1) + s[HOLE + p * MAX_HOLE + c]] = True
        for b in range(R[R_BOARDS]):
            for c in range(width):
                out[i, 52 * (n - 1 + b) + s[base + width * b + c]] = True


def seed_states(seed, n) -> np.ndarray:
    return np.random.SeedSequence(seed).generate_state(n, np.uint64)


class VecPoker:
    """``num_tables`` independent tables under the same rules.

    ``raise_sizes`` are fractions of the pot (0 = minimum raise). The action menu is fold,
    check/call, each raise size, then the maximum raise (all-in, pot, or the fixed-limit bet).
    Use ``step_raw`` to bet any exact amount instead.

    With ``auto_reset`` a finished table deals its next hand within the same ``step``; rewards and
    done describe the hand that ended, everything else the new one. With ``copy=False`` the
    returned arrays are reused by the next call, which is faster but overwrites earlier results.

    ``duplicate=k`` gives each group of k consecutive tables the same button and, hand after hand,
    the same cards. Rotating the players through the seats of a group cancels most of the luck.
    """

    def __init__(self, rules: Rules = Rules(), num_tables: int = 1024, *, seed: int | None = None,
                 raise_sizes=(0.5, 1.0), history: int = 12, auto_reset: bool = True,
                 threads: int | None = None, copy: bool = True, duplicate: int = 1):
        if num_tables < 1:
            raise ValueError("num_tables must be positive")
        if not 0 <= history <= rules.history_size:
            raise ValueError("history must be between 0 and rules.history_size")
        if duplicate < 1 or num_tables % duplicate:
            raise ValueError("num_tables must be a multiple of duplicate")
        self.duplicate = duplicate
        sizes = tuple(sorted(raise_sizes))
        if any(x < 0 for x in sizes):
            raise ValueError("raise_sizes must not be negative")
        self.rules, self.num_tables = rules, num_tables
        self.raise_sizes, self.history = sizes, history
        self.auto_reset, self.copy = auto_reset, copy
        limit = numba.config.NUMBA_NUM_THREADS
        # Waking threads costs more than it saves on small batches.
        self.threads = min(limit, threads or max(1, min(limit, num_tables // 256)))

        self._R, self._T = rules.compile(), straight_table(rules)
        self._menu = np.array([round(x * 1000) for x in sizes], dtype=np.int64)
        self.num_actions = len(sizes) + 3
        self.layout = obs_layout(rules, history)
        self.obs_size = self.layout["history"].stop
        n = num_tables
        self._S = np.zeros((n, E.row_size(rules)), dtype=np.int32)
        for row in self._S[:1]:
            E.init_deck(row, self._R)
        self._S[:] = self._S[0]
        self._stacks = np.tile(np.array(rules.stacks, dtype=np.int32), (n, 1))
        self._amounts = np.full((n, self.num_actions), -1, dtype=np.int64)
        self._kinds = np.zeros(n, dtype=np.int64)
        self._values = np.zeros(n, dtype=np.int64)
        self._obs = np.zeros((n, self.obs_size), dtype=np.float32)
        self._mask = np.zeros((n, self.num_actions), dtype=np.bool_)
        self._seat = np.zeros(n, dtype=np.int32)
        self._rewards = np.zeros((n, rules.num_players), dtype=np.int32)
        self._done = np.zeros(n, dtype=np.bool_)
        self._priv_bool = np.zeros((n, 52 * (rules.num_players - 1 + rules.boards)), dtype=np.bool_)
        self._started = False
        self._seed(seed)

    def _seed(self, seed):
        words = seed_states(seed, 2 * self.num_tables)
        words = words[np.arange(len(words)) // self.duplicate * self.duplicate]
        self._rng = words[: self.num_tables].copy()
        # Spread the first button evenly over the seats.
        self._S[:, E.BUTTON] = words[self.num_tables :] % np.uint64(self.rules.num_players)

    def reset(self, *, seed: int | None = None, which=None, stacks=None) -> Step:
        """Deal new hands on every table, or on those selected by the boolean array ``which``.

        ``stacks`` (broadcast to tables x players) replaces the starting stacks and is applied now.
        """
        n = self.num_tables
        if seed is not None:
            self._S[:, E.DECK : E.DECK + 52] = 0
            E.init_deck(self._S[0], self._R)
            self._S[:, E.DECK : E.DECK + 52] = self._S[0, E.DECK : E.DECK + 52]
            self._seed(seed)
        which = np.ones(n, dtype=np.bool_) if which is None else np.asarray(which, dtype=np.bool_)
        if which.shape != (n,):
            raise ValueError("which must have one entry per table")
        if not self._started and not which.all():
            raise ValueError("the first reset must cover every table")
        if stacks is not None:
            stacks = np.broadcast_to(np.asarray(stacks), self._stacks.shape)
            if not np.issubdtype(stacks.dtype, np.integer):
                raise ValueError("stacks must be whole chips")
            if (stacks < 0).any() or (stacks > MAX_CHIPS).any() or ((stacks > 0).sum(1) < 2).any():
                raise ValueError("each table needs two or more stacks between 1 and MAX_CHIPS")
            self._stacks[which] = stacks[which]
        if stacks is not None or seed is not None or not self._started:
            self._S[which, E.STACK : E.STACK + self.rules.num_players] = self._stacks[which]
        if numba.get_num_threads() != self.threads:
            numba.set_num_threads(self.threads)
        failed = reset_tables(self._S, self._R, self._T, self._rng, self._stacks, which,
                              self.auto_reset, self._rewards)
        self._check(failed)
        self._started = True
        self._done[:] = self._S[:, E.DONE]
        return self._output()

    def step(self, actions) -> Step:
        """Play one menu action per table. An illegal action raises and changes nothing."""
        actions = self._ints(actions, "actions")
        bad = validate_and_decode(self._S, self._amounts, actions, self._kinds, self._values)
        if bad >= 0:
            raise ValueError(f"illegal action {actions[bad]} at table {bad}; "
                             f"legal: {np.flatnonzero(self._amounts[bad] >= 0).tolist()}")
        if numba.get_num_threads() != self.threads:
            numba.set_num_threads(self.threads)
        return self._step()

    def step_raw(self, kinds, amounts) -> Step:
        """Play FOLD, CALL (or check) or RAISE; raise amounts are exact street totals."""
        self._kinds[:] = self._ints(kinds, "kinds")
        self._values[:] = self._ints(amounts, "amounts")
        bad = first_illegal(self._S, self._R, self._kinds, self._values)
        if bad >= 0:
            to_call, lo, hi = E.legal(self._S[bad], self._R)
            raise ValueError(f"illegal action ({self._kinds[bad]}, {self._values[bad]}) at table "
                             f"{bad}; to call {to_call}, raise to {lo}-{hi}")
        if numba.get_num_threads() != self.threads:
            numba.set_num_threads(self.threads)
        return self._step()

    def _ints(self, values, name):
        if not self._started:
            raise RuntimeError("call reset() first")
        values = np.asarray(values)
        if values.shape != (self.num_tables,) or not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"{name} must be {self.num_tables} integers")
        return values.astype(np.int64, copy=False)

    def _step(self) -> Step:
        failed = step_tables(self._S, self._R, self._T, self._rng, self._stacks, self._kinds,
                             self._values, self.auto_reset, self._rewards, self._done,
                             self._menu, self.history, self._amounts, self._obs, self._mask,
                             self._seat)
        self._check(failed)
        return self._result()

    @staticmethod
    def _check(failed):
        if failed:
            raise RuntimeError(f"{failed} tables could not deal a hand with a decision in it: "
                               "stacks are too short for the blinds")

    def _output(self) -> Step:
        refresh(self._S, self._R, self._menu, self.history, self._amounts, self._obs, self._mask,
                self._seat)
        return self._result()

    def _result(self) -> Step:
        out = Step(self._obs, self._mask, self._seat, self._rewards, self._done)
        return Step(*(a.copy() for a in out)) if self.copy else out

    def observe(self, seat: int) -> np.ndarray:
        """Observation of one fixed seat at every table, whoever is to act."""
        if not 0 <= seat < self.rules.num_players:
            raise ValueError("no such seat")
        if numba.get_num_threads() != self.threads:
            numba.set_num_threads(self.threads)
        out = np.zeros_like(self._obs)
        observe_seat(self._S, self._R, seat, self.history, out)
        return out

    def privileged(self, *, dtype=np.float32) -> np.ndarray:
        """What the acting seats must NOT know: the other live hands and the full boards to come.

        Only for training a critic, which judges decisions afterwards and never makes them.
        """
        if numba.get_num_threads() != self.threads:
            numba.set_num_threads(self.threads)
        if np.dtype(dtype) == np.bool_:
            write_privileged(self._S, self._R, self._seat, self._priv_bool)
            return self._priv_bool.copy() if self.copy else self._priv_bool
        out = np.zeros((self.num_tables, self._priv_bool.shape[1]), dtype=dtype)
        write_privileged(self._S, self._R, self._seat, out)
        return out

    def load(self, tables) -> Step:
        """Replace every table with a copy of the given ``Table`` objects (one per table)."""
        if len(tables) != self.num_tables or any(t.rules != self.rules for t in tables):
            raise ValueError("need one table per slot, with the same rules")
        for i, table in enumerate(tables):
            self._S[i] = table._s
            self._rng[i] = table._rng[0]
        self._started = True
        self._rewards[:] = 0
        self._done[:] = self._S[:, E.DONE]
        return self._output()

    @property
    def raise_amounts(self) -> np.ndarray:
        """Chips behind each menu action (raises are street totals), -1 where illegal."""
        return self._amounts.copy()

    def table(self, i: int):
        """An independent copy of table i, including its hidden cards."""
        from .table import Table

        return Table._from_row(self.rules, self._S[i].copy(), self._rng[i : i + 1].copy())
