"""Compare a recomputed number with a number as a report printed it."""

from __future__ import annotations

import math
import re

_NUMBER = re.compile(r"^-?\d+(\.(\d+))?$")
_SCIENTIFIC = re.compile(r"^-?\d(\.(\d+))?e-?\d+$")


def same_as_printed(value: float, printed: str) -> bool:
    """Whether ``value`` prints as ``printed`` at the digits ``printed`` shows.

    ``printed`` is a plain decimal ("0.0266", "73.6"), scientific notation ("6.8e-4",
    "1e-5"), or an upper bound: "< 1e-5", or "≤ 6.0e-7", which also holds for a value
    that prints as the bound.

    Raises:
        ValueError: For any other form.
    """
    text = printed.strip().replace("−", "-")
    if text.startswith("≤"):
        bound = text[1:].strip()
        return value <= float(bound) or same_as_printed(value, bound)
    if text.startswith("<"):
        return value < float(text[1:].strip())
    match = _NUMBER.match(text)
    if match:
        decimals = len(match.group(2) or "")
        return f"{value:.{decimals}f}" == f"{float(text):.{decimals}f}"
    match = _SCIENTIFIC.match(text)
    if match:
        decimals = len(match.group(2) or "")
        return math.isclose(
            float(f"{value:.{decimals}e}"), float(text), rel_tol=1e-9, abs_tol=0.0
        )
    raise ValueError(f"cannot read {printed!r} as a printed number")


def printed_like(value: float, printed: str) -> str:
    """``value`` written with the digits of ``printed``."""
    text = printed.strip().replace("−", "-")
    if text.startswith("≤"):
        return printed_like(value, text[1:])
    if text.startswith("<"):
        return f"{value:.1e}"
    match = _NUMBER.match(text)
    if match:
        return f"{value:.{len(match.group(2) or '')}f}"
    match = _SCIENTIFIC.match(text)
    if match:
        return f"{value:.{len(match.group(2) or '')}e}"
    return repr(value)
