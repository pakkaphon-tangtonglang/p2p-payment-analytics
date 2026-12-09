"""The only module that touches the survival libraries (import contract in pyproject.toml).

Each function takes and returns plain typed values, so the rest of the code never sees the
libraries' untyped objects.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.utils import qth_survival_time


@dataclass(frozen=True)
class KmQuantile:
    """Kaplan-Meier time by which `share` of the group had the event.

    days = None when the curve never gets that low (not reached, "NR").
    lowest_survival = where the curve stops, reported next to an NR (D-B4 rev. 1.3).
    """

    share: float
    days: float | None
    lowest_survival: float


def km_quantiles(
    durations: npt.NDArray[np.float64],
    observed: npt.NDArray[np.bool_],
    shares: list[float],
) -> list[KmQuantile]:
    """Fit Kaplan-Meier once and read the first time S(t) <= 1 - share for each share."""
    if len(durations) == 0 or len(durations) != len(observed):
        msg = f"need matching non-empty arrays, got {len(durations)} and {len(observed)}"
        raise ValueError(msg)
    fitter = KaplanMeierFitter()
    fitter.fit(durations, event_observed=observed)  # pyright: ignore[reportUnknownMemberType]
    curve = pd.Series(
        fitter.survival_function_.iloc[:, 0].to_numpy(dtype=float),  # pyright: ignore[reportUnknownMemberType]
        index=fitter.survival_function_.index.to_numpy(dtype=float),  # pyright: ignore[reportUnknownMemberType]
    )
    lowest = float(curve.min())
    results: list[KmQuantile] = []
    for share in shares:
        days = float(qth_survival_time(1.0 - share, curve))
        results.append(KmQuantile(share, days if np.isfinite(days) else None, lowest))
    return results
