import os

import numpy as np
import pandas as pd

from pipeline.config import DATA, RAW

ix = pd.read_csv(
    os.path.join(RAW, "crsp_indexes_daily_1987_2025.csv.gz"), parse_dates=["dlycaldt"]
).rename(columns={"dlycaldt": "date"})
ix = ix.sort_values("date").set_index("date")
fr = (
    pd.read_csv(
        os.path.join(RAW, "frb_rates_daily_1987_2025.csv.gz"), parse_dates=["date"]
    )
    .set_index("date")
    .sort_index()
)
fr = fr.apply(pd.to_numeric, errors="coerce")
fr = fr.reindex(fr.index.union(ix.index)).ffill(limit=10).reindex(ix.index)
m = pd.DataFrame(index=ix.index)
lr = np.log1p(ix.sprtrn)
m["mkt_sp_ret_3m"] = lr.rolling(63, min_periods=50).sum()
m["mkt_sp_ret_12m"] = lr.rolling(252, min_periods=200).sum()
m["mkt_sp_vol_3m"] = ix.sprtrn.rolling(63, min_periods=50).std() * np.sqrt(252)
m["mkt_sp_vol_12m"] = ix.sprtrn.rolling(252, min_periods=200).std() * np.sqrt(252)
m["mkt_log_spindx"] = np.log(ix.spindx)
m["mkt_vw_ret_3m"] = np.log1p(ix.vwretd).rolling(63, min_periods=50).sum()
m["mkt_ew_ret_3m"] = np.log1p(ix.ewretd).rolling(63, min_periods=50).sum()
t3 = fr.dtb3.fillna(fr.get("dgs3mo"))
m["mkt_tsy10"] = fr.dgs10
m["mkt_tbill3m"] = t3
m["mkt_term"] = fr.dgs10 - t3
m["mkt_tsy10_chg_12m"] = fr.dgs10 - fr.dgs10.shift(252)
m["mkt_aaa"] = fr.daaa
m["mkt_baa"] = fr.dbaa
m["mkt_baa_aaa"] = fr.dbaa - fr.daaa
m["mkt_baa_tsy10"] = fr.dbaa - fr.dgs10
m["mkt_ff"] = fr.dff
m["mkt_ted"] = fr.tedrate
m["mkt_hy_oas"] = fr.bamlh0a0hym2
m["mkt_hy_yield"] = fr.bamlh0a0hym2ey
m["mkt_ig_yield"] = fr.bamlc0a0cmey
m["mkt_aaa_corp_yield"] = fr.bamlc0a1caaaey
m["_sprtrn"] = ix.sprtrn
m["_vwretd"] = ix.vwretd
m["_vwtotval"] = ix.vwtotval
m.reset_index().to_csv(
    os.path.join(DATA, "macro_daily.csv"), index=False, float_format="%.6g"
)
print(m.shape, m.index.min(), m.index.max())
print(m.notna().mean().round(2).to_dict())
