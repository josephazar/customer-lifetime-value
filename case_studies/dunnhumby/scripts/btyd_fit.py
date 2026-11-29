"""Shared BG/NBD fitting helper for stages 04 and 07.

On this dense panel the BG/NBD likelihood is nearly flat along the dropout
parameters (a, b): the data contain very little dropout, so many (a, b) pairs
with a small mean dropout probability a / (a + b) fit almost equally well.
An unpenalized fit converges on some subsets of the data and not on others.
The helper therefore tries penalizer 0 first and moves up a short ladder of
small penalties only if lifetimes reports a convergence failure. The penalty
actually used is returned so each stage can record it.

Gamma-Gamma is always fit with penalizer 0: its scale parameter v is in
dollars, and lifetimes adds penalizer * v**2 to the average log-likelihood,
which would swamp the data.
"""
from __future__ import annotations

import contextlib
import io

from lifetimes import BetaGeoFitter
from lifetimes.utils import ConvergenceError

PENALTY_LADDER = (0.0, 1e-5, 1e-4, 1e-3)


def fit_bgnbd_smallest_penalty(frequency, recency, T):
    """Fit BG/NBD with the smallest penalty in PENALTY_LADDER that converges.

    Returns (fitted BetaGeoFitter, penalizer used).
    """
    last_error = None
    for pen in PENALTY_LADDER:
        try:
            bgf = BetaGeoFitter(penalizer_coef=pen)
            # lifetimes prints the full optimizer report before raising
            # ConvergenceError; keep it out of the log and report one line.
            with contextlib.redirect_stdout(io.StringIO()):
                bgf.fit(frequency, recency, T)
            return bgf, pen
        except ConvergenceError as exc:  # try the next, slightly larger penalty
            print(f"[bg/nbd] penalizer_coef = {pen:g} did not converge; trying the next value")
            last_error = exc
    raise last_error
