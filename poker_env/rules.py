"""House rules. A ``Rules`` object is immutable, validated, and JSON-serialisable."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace

import numpy as np

MAX_PLAYERS = 10
MAX_HOLE = 6
MAX_BOARDS = 4
MAX_STREETS = 5
MAX_STRADDLES = 4
MAX_CHIPS = 100_000_000  # per stack; keeps every pot inside int32

# Hand categories, weakest to strongest under standard rules.
CATEGORIES = (
    "high_card", "pair", "two_pair", "trips", "straight",
    "flush", "full_house", "quads", "straight_flush",
)

# Slots of the compiled rules array.
(
    R_PLAYERS, R_HOLE, R_HOLE_USED, R_DECK_LOW, R_HILO, R_STREETS, R_START_STREET,
    R_SB, R_BB, R_ANTE, R_ANTE_TYPE, R_ANTE_FIRST, R_BUTTON_BLIND, R_NUM_STRADDLES,
    R_BETTING, R_MIN_BET, R_MAX_BETS, R_UNCAP_HU, R_REOPEN, R_PL_ANTES, R_UNIT,
    R_BOARDS, R_RUNS, R_ODD_CHIP, R_RAKE_BP, R_RAKE_CAP, R_NO_FLOP_NO_DROP,
    R_BOUNTY, R_STACK_MODE, R_HISTORY, R_STD_ORDER,
) = range(31)
R_STRADDLES = 32
R_BOARD_AFTER = R_STRADDLES + MAX_STRADDLES  # cumulative board cards at each street
R_LIMITS = R_BOARD_AFTER + MAX_STREETS
R_CAT_RANK = R_LIMITS + MAX_STREETS
R_SIZE = R_CAT_RANK + len(CATEGORIES)

BETTING = ("no_limit", "pot_limit", "fixed_limit")
ANTE_TYPES = ("each", "big_blind", "button")
ODD_CHIP = ("left_of_button", "button_first")
STACK_MODES = ("reset", "rebuy", "freezeout")


@dataclass(frozen=True, kw_only=True)
class Rules:
    """Every amount is a whole number of chips. See README.md for the full rule reference."""

    # Table
    num_players: int = 6
    starting_stack: int | tuple[int, ...] = 1000
    stack_mode: str = "reset"  # reset | rebuy (only broke seats) | freezeout

    # Cards
    hole_cards: int = 2
    hole_cards_used: int = 0  # 0 = any number, 2 = exactly two (Omaha)
    board_cards: tuple[int, ...] = (0, 3, 1, 1)  # cards dealt before each betting round
    lowest_rank: str = "2"  # "6" = short deck
    ace_plays_low: bool = True  # A-2-3-4-5, or A-6-7-8-9 in short deck
    hand_order: tuple[str, ...] = CATEGORIES  # weakest to strongest
    hi_lo: bool = False  # split pot with an eight-or-better low
    boards: int = 1  # double-board games etc.; each board wins an equal share
    run_it: int = 1  # run the remaining board N times once betting is closed by all-ins

    # Forced bets
    small_blind: int = 5
    big_blind: int = 10
    ante: int = 0
    ante_type: str = "each"  # each | big_blind | button (one player pays for the table)
    ante_first: bool = False  # for a short single payer: ante before blind
    straddles: tuple[int, ...] = ()  # live straddles from UTG onwards
    button_blind: int = 0  # live button blind/straddle; small blind then acts first
    start_street: int = 0  # 1 = bomb pot: antes only, straight to the flop

    # Betting
    betting: str = "no_limit"
    min_bet: int | None = None  # default: big blind, else button blind, else ante
    limit_bets: tuple[int, ...] | None = None  # fixed limit, per street
    max_bets_per_street: int | None = None  # blinds count as the first bet; 0 = no cap
    uncap_heads_up: bool = False  # no cap while only two players remain
    reopen_percent: int = 100  # raise size, in % of a full raise, that reopens the action
    pot_limit_antes: bool = True  # antes count towards the preflop pot-limit maximum

    # Pots
    chip_unit: int = 1  # smallest chip used for pot splits, rake and menu bet sizes
    odd_chip: str = "left_of_button"
    rake_percent: float = 0.0
    rake_cap: int = 0  # 0 = no cap
    no_flop_no_drop: bool = True
    seven_deuce_bounty: int = 0  # paid by everyone dealt in to a sole winner holding 7-2

    # Recording
    history_size: int = 64  # actions kept per table (older ones are overwritten)

    def __post_init__(self):
        def check(ok, message):
            if not ok:
                raise ValueError(f"invalid rules: {message}")

        for name in ("board_cards", "hand_order", "straddles"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if self.limit_bets is not None:
            object.__setattr__(self, "limit_bets", tuple(self.limit_bets))
        if not isinstance(self.starting_stack, int):
            object.__setattr__(self, "starting_stack", tuple(self.starting_stack))

        for name in (
            "num_players", "hole_cards", "hole_cards_used", "boards", "run_it", "small_blind",
            "big_blind", "ante", "button_blind", "start_street", "reopen_percent", "chip_unit",
            "rake_cap", "seven_deuce_bounty", "history_size",
        ):
            value = getattr(self, name)
            check(isinstance(value, int) and 0 <= value <= MAX_CHIPS, f"{name}={value!r}")
        amounts = (*self.stacks, *self.straddles, *(self.limit_bets or ()))
        check(all(isinstance(a, int) and 0 < a <= MAX_CHIPS for a in amounts),
              "stacks, straddles and limit bets must be positive whole chips")

        check(2 <= self.num_players <= MAX_PLAYERS, f"2 to {MAX_PLAYERS} players")
        check(len(self.stacks) == self.num_players, "one starting stack per player")
        check(2 <= self.hole_cards <= MAX_HOLE, f"2 to {MAX_HOLE} hole cards")
        check(self.hole_cards_used in (0, 2), "hole_cards_used is 0 (any) or 2 (exactly two)")
        check(1 <= len(self.board_cards) <= MAX_STREETS, f"1 to {MAX_STREETS} streets")
        check(all(isinstance(n, int) and n >= 0 for n in self.board_cards), "board_cards")
        total = sum(self.board_cards)
        check(total <= 5, "at most 5 board cards")
        check((self.hole_cards_used or self.hole_cards) + total >= 5, "too few cards for a hand")
        check(not self.hole_cards_used or total >= 3, "too few board cards for a hand")
        check(self.lowest_rank in tuple("23456789"), "lowest_rank is one of 2-9")
        check(sorted(self.hand_order) == sorted(CATEGORIES), f"hand_order must reorder {CATEGORIES}")
        place = self.hand_order.index
        check(place("high_card") < min(place("straight"), place("flush"))
              and max(place("straight"), place("flush")) < place("straight_flush"),
              "hand_order must keep high_card < straight, flush < straight_flush")
        check(not self.hi_lo or self.lowest_rank == "2", "hi_lo needs the full deck")
        check(1 <= self.boards <= MAX_BOARDS and 1 <= self.run_it <= MAX_BOARDS,
              f"1 to {MAX_BOARDS} boards / runs")
        check(self.boards == 1 or self.run_it == 1, "use several boards or several runs, not both")
        needed = self.num_players * self.hole_cards + total * max(self.boards, self.run_it)
        check(needed <= self.deck_size, f"{needed} cards needed, deck has {self.deck_size}")

        check(self.small_blind <= self.big_blind, "small blind exceeds big blind")
        check(self.ante_type in ANTE_TYPES, f"ante_type in {ANTE_TYPES}")
        check(self.ante_type != "big_blind" or not self.ante or self.big_blind,
              "a big blind ante needs a big blind")
        check(self.start_street < len(self.board_cards), "start_street is past the last street")
        check(len(self.straddles) <= MAX_STRADDLES, f"at most {MAX_STRADDLES} straddles")
        check(not (self.straddles and self.button_blind), "UTG and button straddles are exclusive")
        check(not self.straddles or self.big_blind, "straddles need a big blind")
        live = (self.big_blind, *self.straddles)
        check(all(a < b for a, b in zip(live, live[1:])), "each straddle must exceed the last")
        check(not self.button_blind or self.button_blind > self.big_blind,
              "button_blind must exceed the big blind")
        if self.start_street:
            check(self.ante > 0, "skipping preflop betting needs an ante")
            check(self.ante_type != "big_blind", "there is no big blind when preflop is skipped")
            check(not (self.straddles or self.button_blind), "no straddles when preflop is skipped")

        check(self.betting in BETTING, f"betting in {BETTING}")
        check(self.effective_min_bet > 0, "needs a blind, an ante or min_bet")
        check(self.effective_min_bet <= MAX_CHIPS, "min_bet too large")
        check(self.limit_bets is None or self.betting == "fixed_limit", "limit_bets is fixed-limit only")
        check(len(self.effective_limits) == len(self.board_cards), "one limit bet per street")
        check(0 <= self.max_bets <= 1000, "max_bets_per_street")
        check(self.reopen_percent <= 100, "reopen_percent is 0 to 100")
        check(self.chip_unit >= 1, "chip_unit is at least 1")
        check(self.odd_chip in ODD_CHIP, f"odd_chip in {ODD_CHIP}")
        check(0 <= self.rake_percent <= 100, "rake_percent is 0 to 100")
        check(abs(self.rake_percent * 100 - round(self.rake_percent * 100)) < 1e-6,
              "rake_percent has at most two decimals")
        check(self.stack_mode in STACK_MODES, f"stack_mode in {STACK_MODES}")
        check(1 <= self.history_size <= 4096, "history_size is 1 to 4096")

    # Derived values

    @property
    def stacks(self) -> tuple[int, ...]:
        s = self.starting_stack
        return (s,) * self.num_players if isinstance(s, int) else s

    @property
    def deck_size(self) -> int:
        return (13 - "23456789TJQKA".index(self.lowest_rank)) * 4

    @property
    def effective_min_bet(self) -> int:
        if self.min_bet is not None:
            return self.min_bet
        return self.big_blind or self.button_blind or self.ante

    @property
    def effective_limits(self) -> tuple[int, ...]:
        """Fixed-limit bet sizes; by default the bet doubles for the second half of the streets."""
        if self.limit_bets is not None:
            return self.limit_bets
        n, b = len(self.board_cards), self.effective_min_bet
        return tuple(b if i < (n + 1) // 2 else 2 * b for i in range(n))

    @property
    def max_bets(self) -> int:
        if self.max_bets_per_street is not None:
            return self.max_bets_per_street
        return 4 if self.betting == "fixed_limit" else 0

    # Conversion

    def replace(self, **changes) -> "Rules":
        return replace(self, **changes)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "Rules":
        return cls(**json.loads(text))

    def compile(self) -> np.ndarray:
        r = np.zeros(R_SIZE, dtype=np.int64)
        r[R_PLAYERS] = self.num_players
        r[R_HOLE] = self.hole_cards
        r[R_HOLE_USED] = self.hole_cards_used
        r[R_DECK_LOW] = 52 - self.deck_size
        r[R_HILO] = self.hi_lo
        r[R_STREETS] = len(self.board_cards)
        r[R_START_STREET] = self.start_street
        r[R_SB], r[R_BB] = self.small_blind, self.big_blind
        r[R_ANTE], r[R_ANTE_TYPE] = self.ante, ANTE_TYPES.index(self.ante_type)
        r[R_ANTE_FIRST] = self.ante_first
        r[R_BUTTON_BLIND] = self.button_blind
        r[R_NUM_STRADDLES] = len(self.straddles)
        r[R_STRADDLES : R_STRADDLES + len(self.straddles)] = self.straddles
        r[R_BETTING] = BETTING.index(self.betting)
        r[R_MIN_BET] = self.effective_min_bet
        r[R_MAX_BETS] = self.max_bets
        r[R_UNCAP_HU] = self.uncap_heads_up
        r[R_REOPEN] = self.reopen_percent
        r[R_PL_ANTES] = self.pot_limit_antes
        r[R_UNIT] = self.chip_unit
        r[R_BOARDS], r[R_RUNS] = self.boards, self.run_it
        r[R_ODD_CHIP] = ODD_CHIP.index(self.odd_chip)
        r[R_RAKE_BP], r[R_RAKE_CAP] = round(self.rake_percent * 100), self.rake_cap
        r[R_NO_FLOP_NO_DROP] = self.no_flop_no_drop
        r[R_BOUNTY] = self.seven_deuce_bounty
        r[R_STACK_MODE] = STACK_MODES.index(self.stack_mode)
        r[R_HISTORY] = self.history_size
        r[R_STD_ORDER] = self.hand_order == CATEGORIES
        n = len(self.board_cards)
        r[R_BOARD_AFTER : R_BOARD_AFTER + n] = np.cumsum(self.board_cards)
        r[R_LIMITS : R_LIMITS + n] = self.effective_limits
        for strength, name in enumerate(self.hand_order):
            r[R_CAT_RANK + CATEGORIES.index(name)] = strength
        return r


# Presets: pass overrides, e.g. ``holdem(num_players=2, ante=1)``

def holdem(**rules) -> Rules:
    return Rules(**rules)


def limit_holdem(**rules) -> Rules:
    return Rules(**{"betting": "fixed_limit", "reopen_percent": 50, **rules})


def omaha(**rules) -> Rules:
    """Pot-limit Omaha; ``hole_cards=5`` or ``6`` for the bigger versions, ``hi_lo=True`` for PLO8."""
    return Rules(**{"hole_cards": 4, "hole_cards_used": 2, "betting": "pot_limit", **rules})


def short_deck(**rules) -> Rules:
    """6+ hold'em: everyone antes, the button posts one more ante live, flushes beat full houses."""
    order = list(CATEGORIES)
    order[5], order[6] = order[6], order[5]
    return Rules(**{
        "lowest_rank": "6", "hand_order": tuple(order), "small_blind": 0, "big_blind": 0,
        "ante": 10, "button_blind": 10, "min_bet": 10, **rules,
    })


def bomb_pot(**rules) -> Rules:
    """Double-board bomb pot: everyone antes and play starts on the flop."""
    return Rules(**{
        "start_street": 1, "small_blind": 0, "big_blind": 0, "ante": 20, "min_bet": 10,
        "boards": 2, **rules,
    })
