"""Cards are integers 0..51: ``rank * 4 + suit``, rank 0 = deuce .. 12 = ace, suit in "cdhs"."""

RANKS = "23456789TJQKA"
SUITS = "cdhs"


def card(text: str) -> int:
    """``card("As") -> 51``"""
    if len(text) != 2 or text[0].upper() not in RANKS or text[1].lower() not in SUITS:
        raise ValueError(f"not a card: {text!r}")
    return RANKS.index(text[0].upper()) * 4 + SUITS.index(text[1].lower())


def cards(text: str) -> list[int]:
    """``cards("AsKd") -> [51, 45]`` (spaces are ignored)"""
    text = "".join(text.split())
    if len(text) % 2:
        raise ValueError(f"odd number of characters in {text!r}")
    return [card(text[i : i + 2]) for i in range(0, len(text), 2)]


def to_str(values) -> str:
    return "".join(RANKS[int(c) >> 2] + SUITS[int(c) & 3] for c in values if c >= 0)
