"""Single scoring convention for human and simulated trajectories."""

import numpy as np


def evaluate(path, par, rule="ceil"):
    points = np.asarray(path, dtype=float)
    if (
        points.ndim != 1
        or not len(points)
        or not np.isfinite(points).all()
        or not np.isfinite(par)
    ):
        raise ValueError("Expected finite scores starting with the initial board")
    if rule in ("ceil", "rounded_par"):
        points = np.ceil(points - 1e-9)
    elif rule != "raw":
        raise ValueError("Unknown scoring rule")
    if rule == "rounded_par":
        par = round(par)
    delta = par - points[0]
    if delta <= 0:
        return dict(
            achievement_pct=None,
            efficiency=None,
            persistence_moves=None,
            first_par=0,
            status="Already at par",
        )
    hits = np.flatnonzero(points >= par)
    k = int(hits[0]) if hits.size else None
    return dict(
        achievement_pct=float(100 * (points[-1] - points[0]) / delta),
        efficiency=float(delta / k) if k else None,
        persistence_moves=len(points) - 1 - k if k else None,
        first_par=k,
        status="Par unseen"
        if not k
        else ("Stopped" if k == len(points) - 1 else "Continued"),
    )
