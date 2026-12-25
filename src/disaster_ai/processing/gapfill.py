"""Gap filling. Only causal filling is allowed upstream of a forecast."""

import pandas as pd


def fill_causal(frame: pd.DataFrame, limit: int = 6) -> pd.DataFrame:
    """Carry the last value forward for at most ``limit`` steps. Uses no future data."""
    return frame.ffill(limit=limit)


def fill_offline(frame: pd.DataFrame, limit: int = 6) -> pd.DataFrame:
    """Time interpolation of gaps up to ``limit`` steps long, for archives and plots.

    Looks at values after the gap, so it must never feed a forecast. Longer gaps stay NaN.
    """
    filled = frame.interpolate("time", limit_area="inside")
    out = frame.copy()
    for col in frame:
        missing = frame[col].isna()
        run = missing.ne(missing.shift()).cumsum()
        length = missing.groupby(run).transform("sum")
        out[col] = frame[col].where(~(missing & (length <= limit)), filled[col])
    return out
