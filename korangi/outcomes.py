"""Eligibility for Canadian forecast dates after entity review and censoring."""

import pandas as pd


def eligible_ccaa(hist):
    """Attach the endpoint and label to the supplied history and return a pair of masks."""
    hist["horizon_end"] = hist.ts + pd.DateOffset(months=12)
    hist["positive"] = (
        hist.event_date.notna()
        & hist.event_date.gt(hist.ts)
        & hist.event_date.le(hist.horizon_end)
    )
    eligible = (
        hist.ts.between("2010-01-01", "2022-12-31")
        & hist.history_count.ge(4)
        & hist.n_features.ge(14)
    )
    positive_observed = hist.positive & hist.event_date.le(hist.censor_date)
    negative_observed = ~hist.positive & hist.horizon_end.le(hist.censor_date)
    keep = eligible & (positive_observed | negative_observed)
    return eligible, keep
