"""Resolve audited positives; quarantine unresolved links instead of inventing zeros."""

import csv
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path("data/ca")
OUT = Path("data/ca/cohort")


def main():
    reviewed = json.loads((ROOT / "review/adjudication.json").read_text())
    NEW = reviewed["additions"]
    CLEAR = {tuple(pair) for pair in reviewed["cleared_pairs"]}
    inv = pd.read_csv(OUT / "issuer_inventory.csv", dtype=str).fillna("")
    links = pd.read_csv(OUT / "all_registry_candidate_links.csv", dtype=str).fillna("")
    reg = pd.read_csv(OUT / "registry_all_cases.csv", dtype=str).fillna("")
    byurl = reg.set_index("detail_url")
    bykey = reg.set_index("case_key")
    old = pd.read_csv(ROOT / "review/audit_all_94.csv", dtype=str).fillna("")
    decisions = json.loads((ROOT / "review/review_decisions.json").read_text())
    events = []
    known = {}
    for r in old.to_dict("records"):
        case = byurl.loc[r["detail_url"]]
        key = case.case_key
        known[(r["gvkey"], key)] = r["review_status"]
        if r["accepted_event"] == "1":
            events.append(
                dict(
                    gvkey=r["gvkey"],
                    event_date=r["event_date"],
                    event_group_id=key,
                    source_url=r["detail_url"],
                    reason=r["review_reason"],
                    prior_insolvency_date=decisions.get(r["gvkey"], {}).get(
                        "prior_other_insolvency", ""
                    ),
                )
            )
    for g, (key, date, reason) in NEW.items():
        case = bykey.loc[key]
        text = (OUT / "sources" / f"case_{key}.txt").read_text()
        found = re.search(
            r"(?:Date of the )?Initial Order\s*:?\s*(\d{4}-\d{2}-\d{2})", text, re.I
        )
        assert found and found.group(1) == date
        events.append(
            dict(
                gvkey=g,
                event_date=date,
                event_group_id=key,
                source_url=case.detail_url,
                reason=reason,
                prior_insolvency_date="",
            )
        )
        known[(g, key)] = "accept"
    events = pd.DataFrame(events).sort_values(["gvkey", "event_date"])
    assert not events.duplicated(["gvkey", "event_date"]).any()
    dates = events.groupby("gvkey").event_date.min().to_dict()
    reasons = defaultdict(set)
    for r in inv.to_dict("records"):
        if r["us_overlap_reason"]:
            reasons[r["gvkey"]].add("overlap_with_US_study")
    review = []
    uncertain = defaultdict(list)
    for r in links.to_dict("records"):
        pair = (r["gvkey"], r["case_key"])
        status = known.get(pair, "")
        if status == "accept":
            verdict = "verified_positive_event"
        elif status == "reject_wrong_entity":
            verdict = "cleared_wrong_entity_link"
        elif pair in CLEAR:
            verdict = "cleared_wrong_entity_link"
        elif r["gvkey"] in dates and r["date"] > dates[r["gvkey"]]:
            verdict = "after_first_event_already_censored"
        else:
            verdict = "censor_from_unresolved_registry_date"
            uncertain[r["gvkey"]].append(r["date"])
        review.append(dict(r, verdict=verdict, manual_note=CLEAR.get(pair, "")))
    # Legacy unresolved and predecessor cases remain excluded even if strict
    # generation does not reproduce the old bad match.
    for r in old.to_dict("records"):
        if r["review_status"].startswith("quarantine"):
            uncertain[r["gvkey"]].append(r["event_date"])
        if r["review_status"].startswith("exclude_"):
            reasons[r["gvkey"]].add(r["review_status"])
    for issuer in reviewed["prior_events"]:
        reasons[issuer].add("known_pre2009_CCAA")
    # Distress flags are audit metadata only, not outcome-dependent exclusions.
    # A BIA default without CCAA is a zero for this narrow target if observed.
    distress = defaultdict(set)
    for r in inv.to_dict("records"):
        code = r["dlrsn"].split(".")[0].zfill(2)
        if code in {"02", "03"}:
            distress[r["gvkey"]].add("compustat_bankruptcy_or_liquidation_code")
    bycus = defaultdict(set)
    for r in inv.to_dict("records"):
        if len(r["cusip"]) >= 8:
            bycus[r["cusip"][:8]].add(r["gvkey"])
    risky = {
        "Bankruptcy",
        "Dissolved (bankruptcy)",
        "In liquidation",
        "Dissolved (liquidation)",
        "Active (insolvency proceedings)",
        "Active (default of payment)",
        "Active (rescue plan)",
    }
    with gzip.open(ROOT / "raw/orbis_canada_company_lookup.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            isin = r.get("SD_ISIN", "")
            matches = (
                bycus.get(isin[2:10], set())
                if len(isin) == 12 and isin.startswith(("CA", "US"))
                else set()
            )
            if len(matches) == 1 and r.get("HISTORIC_STATUS_STR") in risky:
                g = next(iter(matches))
                distress[g].add("identifier_linked_Orbis_distress")
    # Named co-applicants of an accepted event shared with an issuer in the US
    # study cannot enter the independent Canadian cohort.
    seen = set(inv.loc[inv.us_overlap_reason.ne(""), "gvkey"])
    usgroups = set(events.loc[events.gvkey.isin(seen), "event_group_id"])
    for g in events.loc[events.event_group_id.isin(usgroups), "gvkey"]:
        reasons[g].add("named_CCAA_group_overlap_US")
    inv["exclusion_reason"] = inv.gvkey.map(lambda g: "|".join(sorted(reasons[g])))
    inv["uncertain_registry_date"] = inv.gvkey.map(
        lambda g: min(uncertain[g]) if uncertain[g] else ""
    )
    inv["distress_audit_only"] = inv.gvkey.map(lambda g: "|".join(sorted(distress[g])))
    inv.to_csv(OUT / "issuer_exclusions.csv", index=False)
    pd.DataFrame(review).to_csv(OUT / "case_link_review.csv", index=False)
    events.to_csv(OUT / "final_event_registry.csv", index=False)
    print(
        "Verified events",
        len(events),
        "excluded issuers",
        inv.exclusion_reason.ne("").sum(),
        "event issuers excluded",
        events.gvkey.isin(inv.loc[inv.exclusion_reason.ne(""), "gvkey"]).sum(),
        flush=True,
    )
    print(
        inv[inv.gvkey.isin(events.gvkey) & inv.exclusion_reason.ne("")][
            ["gvkey", "conml", "exclusion_reason"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
