"""Inventory raw issuer identifiers; blacklist every issuer used in the US study."""

import csv
import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path("data/ca")
OUT = Path("data/ca/cohort")
PROJECT = ROOT.parent
US = PROJECT / "us"
from korangi.labels import norm

norm = lru_cache(maxsize=30000)(norm)


@lru_cache(maxsize=30000)
def core(s):
    return [
        t
        for t in norm(s).split()
        if t
        not in {
            "inc",
            "incorporated",
            "corp",
            "ltd",
            "co",
            "company",
            "and",
            "the",
            "et",
            "al",
            "ulc",
            "llc",
            "lp",
            "plc",
            "canada",
            "canadian",
            "international",
            "holdings",
            "holding",
            "group",
            "ontario",
            "alberta",
            "quebec",
            "british",
            "columbia",
            "manitoba",
            "saskatchewan",
            "labrador",
            "newfoundland",
        }
    ]


def main():
    cols = [
        "gvkey",
        "conm",
        "conml",
        "cusip",
        "cik",
        "tic",
        "loc",
        "fic",
        "curcdq",
        "sic",
        "add1",
        "city",
        "phone",
        "weburl",
        "ipodate",
        "dldte",
        "dlrsn",
    ]
    raw = pd.read_csv(
        ROOT / "raw/compustat_canada_quarterly_all_fields_1987_2026.csv.gz",
        usecols=cols,
        dtype=str,
    ).fillna("")
    assert raw.groupby("gvkey").conml.nunique().max() == 1
    ca = raw[raw["loc"].eq("CAN")].drop_duplicates("gvkey").copy()
    ca.to_csv(OUT / "issuer_inventory.csv", index=False)
    sample = pd.read_csv(
        US / "processed/paper_sample.csv", usecols=["gvkey"], dtype=str
    )
    seen = set(sample.gvkey)
    ucols = ["gvkey", "conm", "cusip", "cik"]
    us = pd.read_csv(
        US / "raw_slim/compustat_quarterly_1987_2023.csv.gz", usecols=ucols, dtype=str
    ).fillna("")
    us = us[us.gvkey.isin(seen)].drop_duplicates()
    us.to_csv(OUT / "us_study_issuer_inventory.csv", index=False)
    ucus = {x[:8] for x in us.cusip if len(x) >= 8}
    ucik = {str(int(x)) for x in us.cik if x.isdigit() and int(x) > 0}
    unames = {norm(x) for x in us.conm}
    reasons = {}
    for r in ca.to_dict("records"):
        why = []
        if r["gvkey"] in seen:
            why.append("gvkey_in_US_study")
        if len(r["cusip"]) >= 8 and r["cusip"][:8] in ucus:
            why.append("cusip_in_US_study")
        if r["cik"].isdigit() and int(r["cik"]) > 0 and str(int(r["cik"])) in ucik:
            why.append("cik_in_US_study")
        if norm(r["conm"]) in unames or norm(r["conml"]) in unames:
            why.append("full_name_in_US_study")
        reasons[r["gvkey"]] = "|".join(why)
    ca["us_overlap_reason"] = ca.gvkey.map(reasons)
    ca.to_csv(OUT / "issuer_inventory.csv", index=False)
    # Orbis aliases only from exact security identifier, never ticker-only linkage.
    aliases = defaultdict(set)
    bycus = defaultdict(set)
    for r in ca.to_dict("records"):
        aliases[r["gvkey"]].update([r["conm"], r["conml"]])
        if len(r["cusip"]) >= 8:
            bycus[r["cusip"][:8]].add(r["gvkey"])
    with gzip.open(ROOT / "raw/orbis_canada_company_lookup.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            isin = r.get("SD_ISIN", "")
            if len(isin) == 12 and isin.startswith(("CA", "US")):
                matches = bycus.get(isin[2:10], set())
                if len(matches) == 1 and r.get("NAME_INTERNAT"):
                    aliases[next(iter(matches))].add(r["NAME_INTERNAT"])
    (OUT / "identifier_backed_aliases.json").write_text(
        json.dumps({g: sorted(a) for g, a in aliases.items()}, indent=2)
    )
    print(
        "Universe",
        len(ca),
        "US study issuers",
        len(seen),
        "CA excluded for overlap",
        sum(bool(v) for v in reasons.values()),
        flush=True,
    )


def screen():
    ca = pd.read_csv(OUT / "issuer_inventory.csv", dtype=str).fillna("")
    aliases = json.loads((OUT / "identifier_backed_aliases.json").read_text())
    reg = pd.read_csv(OUT / "registry_all_cases.csv", dtype=str).fillna("")
    assert reg.error.eq("").all() and reg.debtor_text.ne("").all(), (
        "Missing case pages must be resolved"
    )
    # Candidate generation intentionally broad; it cannot create a positive label.
    freq = Counter(
        t for aa in aliases.values() for t in set(t for a in aa for t in core(a))
    )
    rows = []
    for r in reg.to_dict("records"):
        clean = re.sub(
            r"Other names under which the company carries on business\s*:",
            " ",
            r["debtor_text"],
            flags=re.I,
        )
        text = norm(clean)
        segments = re.split(
            r"\b(?:incorporated|inc|corporation|corp|limited|ltd|ulc|llc|llp|lp|trust|partnership)\b\.?",
            clean,
            flags=re.I,
        )
        segment_tokens = [set(core(s)) for s in segments]
        for g, aa in aliases.items():
            best = None
            for alias in aa:
                at = set(core(alias))
                if not at:
                    continue
                shared = max((at & tokens for tokens in segment_tokens), key=len)
                exact = f" {norm(alias)} " in f" {text} "
                strong = len(at) >= 2 and len(shared) == len(at)
                rare = [t for t in shared if len(t) >= 6 and freq[t] <= 2]
                head = core(alias)[0]
                headmatch = head in shared and len(head) >= 4 and freq[head] <= 5
                possible = (
                    exact
                    or strong
                    or bool(rare)
                    or (headmatch and len(shared) >= 2 and len(shared) / len(at) >= 0.6)
                )
                if possible:
                    rank = (int(exact), int(strong), len(shared) / len(at))
                    if best is None or rank > best[0]:
                        best = (rank, alias, exact, strong, "|".join(rare))
            if best:
                rows.append(
                    dict(
                        gvkey=g,
                        case_key=r["case_key"],
                        date=r["initial_order_date"],
                        company=r["company_name_raw"],
                        detail_url=r["detail_url"],
                        alias=best[1],
                        exact_name=int(best[2]),
                        all_core_tokens=int(best[3]),
                        rare_tokens=best[4],
                    )
                )
    pd.DataFrame(rows).merge(
        ca[["gvkey", "conml", "us_overlap_reason"]], on="gvkey"
    ).to_csv(OUT / "all_registry_candidate_links.csv", index=False)
    print(
        "Screened",
        len(reg),
        "cases; candidate links",
        len(rows),
        "issuers",
        len({x["gvkey"] for x in rows}),
        flush=True,
    )


if __name__ == "__main__":
    if "--screen" in sys.argv:
        screen()
    else:
        main()
