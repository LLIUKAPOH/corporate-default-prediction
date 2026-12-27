import os

import numpy as np
import pandas as pd

from pipeline.config import OUT, SEED

cols = [
    "gvkey",
    "datadate",
    "ts",
    "q_index",
    "ok_period",
    "ok_mcap",
    "ok_price",
    "next_default_date",
    "y_36m",
    "split",
]
df = pd.read_csv(
    os.path.join(OUT, "panel.csv.gz"),
    usecols=cols,
    dtype={"gvkey": str},
    parse_dates=["ts"],
)
el = df[
    (df.ok_period == 1) & (df.ok_mcap == 1) & (df.ok_price == 1) & (df.q_index >= 3)
].sort_values(["gvkey", "ts"])
dfirms = set(el.loc[el.y_36m == 1, "gvkey"])
D = (
    el[el.y_36m == 1]
    .groupby(["gvkey", "next_default_date"], group_keys=False)
    .tail(12)
    .assign(paper_role="default")
)
rng = np.random.default_rng(SEED)
S = []
for g, grp in el[~el.gvkey.isin(dfirms)].groupby("gvkey", sort=False):
    n = len(grp)
    s = rng.integers(0, max(n - 12, 0) + 1)
    S.append(grp.iloc[s : s + 12])
S = pd.concat(S).assign(paper_role="survivor")
P = pd.concat([D, S])[["gvkey", "datadate", "paper_role", "split", "y_36m"]]
P.drop(columns=["split", "y_36m"]).to_csv(
    os.path.join(OUT, "paper_sample.csv"), index=False
)
print(
    "default firms",
    D.gvkey.nunique(),
    "rows",
    len(D),
    "| survivor firms",
    S.gvkey.nunique(),
    "rows",
    len(S),
)
print("y_3y positive rate", round(P.y_36m.mean(), 4))
print(P.groupby("split").gvkey.nunique().to_dict(), P.groupby("split").size().to_dict())
