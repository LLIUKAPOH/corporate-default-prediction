import csv
import datetime as dt
import gzip
import os
from collections import defaultdict

from pipeline.config import DATA, OUT, RAW, REPEAT_GAP_YEARS

D = dt.date.fromisoformat
ev = defaultdict(list)
for r in csv.DictReader(open(os.path.join(DATA, "compustat_firms.csv"))):
    if r["dlrsn"] in ("02", "03") and r["dldte"]:
        ev[r["gvkey"]].append((D(r["dldte"]), "dlrsn" + r["dlrsn"]))
link = defaultdict(list)
with gzip.open(os.path.join(RAW, "crsp_compustat_link_1970_2025.csv.gz"), "rt") as f:
    for r in csv.DictReader(f):
        if (
            r["LPERMNO"]
            and r["LINKTYPE"] in ("LU", "LC")
            and (r["LINKPRIM"] in ("P", "C"))
        ):
            end = (
                D(r["LINKENDDT"])
                if r["LINKENDDT"] not in ("", "E")
                else dt.date(2099, 1, 1)
            )
            link[r["LPERMNO"]].append((r["gvkey"], D(r["LINKDT"]), end))


def gv_of(permno, day, slack=400):
    best = None
    for g, s, e in link.get(permno, []):
        if s - dt.timedelta(days=slack) <= day <= e + dt.timedelta(days=slack):
            best = g
            if s <= day <= e:
                return g
    return best


with gzip.open(os.path.join(RAW, "crsp_delistings_1986_2025.csv.gz"), "rt") as f:
    for r in csv.DictReader(f):
        if r["delreasontype"] == "BKPY":
            d = D(r["delistingdt"])
            g = gv_of(r["permno"], d)
            if g:
                ev[g].append((d, "crsp_bkpy"))
prev = {}
with gzip.open(os.path.join(RAW, "sp_ratings_1987_2017.csv.gz"), "rt") as f:
    for r in csv.DictReader(f):
        g, rt = (r["gvkey"], r["splticrm"])
        isd = rt in ("D", "SD")
        if isd and (not prev.get(g, False)):
            ev[g].append((D(r["datadate"]), "sp_" + rt))
        prev[g] = isd
e204 = defaultdict(list)
for r in csv.DictReader(open(os.path.join(DATA, "edgar_8k_events.csv"))):
    items = [i.strip() for i in r["items"].split(",")]
    d = D(r["report_date"]) if r.get("report_date") else D(r["filing_date"])
    if d > D(r["filing_date"]) or (D(r["filing_date"]) - d).days > 120:
        d = D(r["filing_date"])
    if "1.03" in items:
        ev[r["gvkey"]].append((d, "8k103"))
    elif "2.04" in items:
        e204[r["gvkey"]].append(d)
for r in csv.DictReader(open(os.path.join(DATA, "cds_events_matched.csv"))):
    if r["cls"] == "US" and r["gvkey"]:
        ev[r["gvkey"]].append((D(r["event_date"]), "cds"))
n204_used = n204_all = 0
for g, ds in e204.items():
    for d in ds:
        n204_all += 1
        if any((abs((d - x).days) <= 365 for x, s in ev.get(g, []) if s != "8k204")):
            ev[g].append((d, "8k204"))
            n204_used += 1
gap = dt.timedelta(days=round(365.25 * REPEAT_GAP_YEARS))
rows = []
for g, lst in ev.items():
    lst.sort()
    cur = None
    for d, s in lst:
        if cur is None or d - cur["date"] > gap:
            cur = {"gvkey": g, "default_date": d, "date": d, "sources": {s}}
            rows.append(cur)
        else:
            cur["sources"].add(s)
out = os.path.join(OUT, "defaults.csv")
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["gvkey", "default_date", "n_sources", "sources"])
    for r in sorted(rows, key=lambda r: (r["default_date"], r["gvkey"])):
        w.writerow(
            [
                r["gvkey"],
                r["default_date"],
                len(r["sources"]),
                "|".join(sorted(r["sources"])),
            ]
        )
print(
    f"defaults: {len(rows)} events, {len({r['gvkey'] for r in rows})} firms; 8-K 2.04 used {n204_used}/{n204_all}"
)
