"""One table with a readable interface, for tests, analysis, search and playing by hand."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from . import engine as E
from .cards import cards, to_str
from .evaluator import straight_table
from .rules import MAX_CHIPS, MAX_HOLE, Rules
from .vec_env import seed_states

KINDS = ("fold", "call", "raise")


class Legal(NamedTuple):
    can_fold: bool
    to_call: int
    min_raise_to: int  # 0 when raising is not allowed
    max_raise_to: int


class Action(NamedTuple):
    seat: int
    street: int
    kind: str
    amount: int  # chips added by a call, street total for a raise


class Table:
    """Shows everything, including hidden cards; never hand it to an agent."""

    def __init__(self, rules: Rules = Rules(), *, seed: int | None = None):
        self.rules = rules
        self._R, self._T = rules.compile(), straight_table(rules)
        self._s = np.zeros(E.row_size(rules), dtype=np.int32)
        self._rng = seed_states(seed, 1)
        E.init_deck(self._s, self._R)
        self._s[E.BUTTON] = rules.num_players - 1
        self._s[E.DONE] = 1

    @classmethod
    def _from_row(cls, rules, row, rng):
        table = cls(rules)
        table._s, table._rng = row, rng
        return table

    def clone(self) -> "Table":
        return self._from_row(self.rules, self._s.copy(), self._rng.copy())

    def start_hand(self, *, stacks=None, button: int | None = None, holes=None, board="") -> "Table":
        """Deal a hand. ``holes`` maps seats to cards ({0: "AsKs"}); ``board`` fixes the board, or
        is a list with one string per board/run. Anything left out is random. ``stacks`` defaults
        to the starting stacks and ``button`` to the next seat; a seat with no chips sits out."""
        n, s = self.rules.num_players, self._s
        stacks = self.rules.stacks if stacks is None else [int(x) for x in stacks]
        if len(stacks) != n or any(not 0 <= x <= MAX_CHIPS for x in stacks):
            raise ValueError(f"need {n} stacks between 0 and {MAX_CHIPS}")
        playing = [p for p in range(n) if stacks[p] > 0]
        if len(playing) < 2:
            raise ValueError("at least two players need chips")
        if button is None:
            button = s[E.BUTTON] + 1
        elif not 0 <= button < n:
            raise ValueError("no such seat")
        button = next(q % n for q in range(button, button + n) if stacks[q % n] > 0)

        h, width = self.rules.hole_cards, sum(self.rules.board_cards)
        order = [q % n for q in range(button + 1, button + n + 1) if stacks[q % n] > 0]
        fixed = {}  # deck position -> card
        for seat, text in (holes or {}).items():
            hand = cards(text)
            if seat not in order or len(hand) > h:
                raise ValueError(f"cannot give {text!r} to seat {seat}")
            for c, value in enumerate(hand):
                fixed[order.index(seat) * h + c] = value
        boards = [board] if isinstance(board, str) else list(board)
        if len(boards) > max(self.rules.boards, self.rules.run_it):
            raise ValueError("more boards than the rules allow")
        for b, text in enumerate(boards):
            values = cards(text)
            if len(values) > width:
                raise ValueError("too many board cards")
            for k, value in enumerate(values):
                if self.rules.run_it > 1 and value == fixed.get(n * h + k):
                    continue  # later runs share the cards dealt before the all-in
                fixed[n * h + width * b + k] = value

        E.shuffle(s, self._R, self._rng, 0)
        deck = s[E.DECK : E.DECK + self.rules.deck_size]
        if len(set(fixed.values())) != len(fixed) or not set(fixed.values()) <= set(deck.tolist()):
            raise ValueError("a card is repeated or not in this deck")
        for at, value in fixed.items():
            other = int(np.flatnonzero(deck == value)[0])
            deck[at], deck[other] = deck[other], deck[at]
        s[E.STACK : E.STACK + n] = stacks
        s[E.BUTTON] = button
        E.start_hand(s, self._R, self._T)
        return self

    # Actions return the table, so they can be chained.

    def _act(self, kind, amount=0):
        if self.done:
            raise ValueError("the hand is over")
        if not E.apply(self._s, self._R, self._T, kind, amount):
            raise ValueError(f"illegal {KINDS[kind]} {amount or ''} by seat {self.seat}: {self.legal}")
        return self

    def fold(self):
        return self._act(E.FOLD)

    def check(self):
        if not self.done and self.legal.to_call:
            raise ValueError(f"cannot check: {self.legal.to_call} to call")
        return self._act(E.CALL)

    def call(self):
        """Call, or check when there is nothing to call."""
        return self._act(E.CALL)

    def raise_to(self, amount: int):
        """Bet or raise so that this street's total is ``amount``."""
        return self._act(E.RAISE, int(amount))

    # State

    @property
    def legal(self) -> Legal:
        if self.done:
            return Legal(False, 0, 0, 0)
        to_call, lo, hi = E.legal(self._s, self._R)
        return Legal(to_call > 0, to_call, lo, hi)

    def _seats(self, at) -> list[int]:
        return self._s[at : at + self.rules.num_players].tolist()

    done = property(lambda self: bool(self._s[E.DONE]))
    seat = property(lambda self: int(self._s[E.TO_ACT]), doc="Seat to act, -1 when done.")
    street = property(lambda self: int(self._s[E.STREET]))
    button = property(lambda self: int(self._s[E.BUTTON]))
    pot = property(lambda self: int(self._s[E.POT]), doc="All chips wagered this hand.")
    rake = property(lambda self: int(self._s[E.RAKE]))
    stacks = property(lambda self: self._seats(E.STACK))
    bets = property(lambda self: self._seats(E.BET), doc="Chips put in on this street.")
    statuses = property(lambda self: self._seats(E.STATUS), doc="0 live, 1 folded, 2 all-in, 3 out.")
    rewards = property(lambda self: self._seats(E.REWARD), doc="Net chips, once done.")

    def hole(self, seat: int) -> str:
        at = E.HOLE + seat * MAX_HOLE
        return to_str(self._s[at : at + MAX_HOLE])

    @property
    def boards(self) -> list[str]:
        return [to_str(self._s[E.BOARD + 5 * b : E.BOARD + 5 * b + 5])
                for b in range(self._s[E.NUM_BOARDS])]

    @property
    def board(self) -> str:
        return self.boards[0]

    @property
    def history(self) -> list[Action]:
        """Voluntary actions, oldest first (at most ``rules.history_size``)."""
        total, size = int(self._s[E.HIST_LEN]), self.rules.history_size
        out = []
        for k in range(max(0, total - size), total):
            seat, street, kind, amount = self._s[E.HIST + 4 * (k % size) :][:4].tolist()
            out.append(Action(seat, street, KINDS[kind], amount))
        return out

    def __repr__(self):
        lines = [f"pot {self.pot}  board {' | '.join(self.boards) or '-'}  street {self.street}"]
        status = self._seats(E.STATUS)
        for p in range(self.rules.num_players):
            note = ("", " folded", " all-in", " out")[status[p]]
            lines.append(f"{'>' if p == self.seat else ' '} seat {p}{'*' if p == self.button else ' '} "
                         f"{self.hole(p) or '-'}  stack {self.stacks[p]}  bet {self.bets[p]}{note}")
        if self.done:
            lines.append(f"result {self.rewards}")
        return "\n".join(lines)
