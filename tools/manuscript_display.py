# -*- coding: utf-8 -*-
"""Shared manuscript display rules and explicitly registered exceptions."""
from dataclasses import dataclass


@dataclass(frozen=True)
class DisplayException:
    raw: float
    paper: str
    conventional: str
    reason: str


@dataclass(frozen=True)
class DisplayResult:
    ok: bool
    formatted: str
    rounded_match: bool
    display_exception: bool
    note: str
    detail: str


DISPLAY_EXCEPTIONS = {
    "table3_id1024_vfield": DisplayException(
        raw=1.75758278469357,
        paper="1.757",
        conventional="1.758",
        reason="paper value is truncated to three decimals",
    ),
    "table5_g3_1000x144_max_masked": DisplayException(
        raw=1.342486836159395,
        paper="1.343",
        conventional="1.342",
        reason="paper value is retained from the finalized manuscript",
    ),
}


def evaluate_display(check_id, raw, paper, signed=False):
    """Evaluate one display value without tolerating ordinary rounding errors."""
    raw = float(raw)
    paper = str(paper)
    formatted = ("%+.3f" if signed else "%.3f") % raw
    rounded_match = formatted == paper
    exception = DISPLAY_EXCEPTIONS.get(check_id)

    if exception is None:
        return DisplayResult(
            ok=rounded_match,
            formatted=formatted,
            rounded_match=rounded_match,
            display_exception=False,
            note="",
            detail="got %s expected %s" % (formatted, paper),
        )

    raw_ok = abs(raw - exception.raw) <= 1e-12
    paper_ok = paper == exception.paper
    conventional_ok = formatted == exception.conventional
    ok = raw_ok and paper_ok and conventional_ok
    detail = (
        "got raw=%r paper=%s conventional=%s; registered raw=%r paper=%s conventional=%s"
        % (raw, paper, formatted, exception.raw, exception.paper, exception.conventional)
    )
    return DisplayResult(
        ok=ok,
        formatted=formatted,
        rounded_match=rounded_match,
        display_exception=True,
        note="documented display exception; " + exception.reason,
        detail=detail,
    )
