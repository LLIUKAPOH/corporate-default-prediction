"""Build reviewed CCAA event labels. Never infer non-events from this candidate list.

Run with pandas. Raw data and legacy outputs remain unchanged.
"""

import csv
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

OUT = Path("data/ca/review")
ROOT = OUT.parent
START = pd.Timestamp("2010-01-01")
END = pd.Timestamp("2023-12-31")
ORIGIN_END = pd.Timestamp("2022-12-31")


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = s.replace("&", " and ")
    s = re.sub("\\b(corporation|corp)\\b", "corp", s)
    s = re.sub("\\b(limited|ltd)\\b", "ltd", s)
    return " ".join(re.findall("[a-z0-9]+", s))


def read(name):
    with name.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    legacy = read(ROOT / "processed/ccaa_compustat_accepted_links.csv")
    assert len(legacy) == 94 and len({r["gvkey"] for r in legacy}) == 94
    overrides = json.loads((OUT / "review_decisions.json").read_text())
    manifest = {
        r["proceeding_id"]: r
        for r in json.loads((OUT / "fetch_manifest.json").read_text())
    }
    identity = {r["gvkey"]: r for r in read(OUT / "compustat_identity.csv")}
    history = pd.read_csv(OUT / "compustat_candidate_history.csv", dtype={"gvkey": str})
    for c in ["datadate", "rdq"]:
        history[c] = pd.to_datetime(history[c], errors="coerce")
    history["atq"] = pd.to_numeric(history.atq, errors="coerce")
    history["actual_release"] = history.rdq.where(history.rdq.ge(history.datadate))
    history["proxy_release"] = history.actual_release.fillna(
        history.datadate + pd.Timedelta(days=90)
    )
    origins = pd.date_range(START, ORIGIN_END, freq="ME")
    audit = []
    positives = []
    for i, r in enumerate(legacy):
        g = r["gvkey"]
        review = overrides.get(g, {})
        m = manifest[r["proceeding_id"]]
        assert not m["error"] and m["date"]
        source_path = OUT / "sources" / f"osb_{r['proceeding_id']}.html"
        assert hashlib.sha256(source_path.read_bytes()).hexdigest() == m["sha256"]
        txt = re.sub("\\s+", " ", source_path.with_suffix(".txt").read_text())
        debtor = (
            re.search("Company Name:\\s*(.*?)(?:Other names)", txt, re.I)
            .group(1)
            .strip()
        )
        debtor_block = re.split(
            "Monitor\\s+Information", txt[txt.index("Debtor Company Information") :]
        )[0]
        d = identity[g]
        name_match = norm(d["conml"]) in norm(debtor)
        domain = re.sub(
            "^www\\.",
            "",
            urlparse(
                "https://" + d["weburl"].replace("https://", "").replace("http://", "")
            ).netloc,
        )
        phone = re.sub("\\D", "", d["phone"])[-10:]
        corroboration = []
        if domain and domain.lower() in debtor_block.lower():
            corroboration.append("website")
        if len(phone) == 10 and phone in re.sub("\\D", "", debtor_block):
            corroboration.append("phone")
        if d["add1"] and norm(d["add1"]) in norm(debtor_block):
            corroboration.append("address")
        if d["city"] and norm(d["city"]) in norm(debtor_block):
            corroboration.append("city")
        status = review.get("status", "accept")
        if g not in overrides:
            assert name_match and any(
                (x in corroboration for x in ["website", "phone", "address"])
            ), (g, d["conml"], corroboration)
        date = review.get("date", m["date"])
        event = pd.Timestamp(date)
        accepted = status == "accept"
        inperiod = START <= event <= END
        h = history[history.gvkey.eq(g)].copy()
        valid = h[h.atq.gt(0) & h.datadate.lt(event)]
        actual_origins = []
        proxy_origins = []
        if accepted and inperiod:
            for origin in origins:
                if not origin < event <= origin + pd.DateOffset(months=12):
                    continue
                fresh = valid[valid.datadate.ge(origin - pd.Timedelta(days=365))]
                for mode, col, dest in [
                    ("observed_rdq", "actual_release", actual_origins),
                    ("rdq_or_90d_proxy", "proxy_release", proxy_origins),
                ]:
                    available = fresh[fresh[col].le(origin)]
                    if available.empty:
                        continue
                    chosen = available.sort_values(["datadate", col]).iloc[-1]
                    dest.append(origin)
                    if mode == "observed_rdq":
                        positives.append(
                            {
                                "gvkey": g,
                                "prediction_date": origin.date().isoformat(),
                                "event_date": date,
                                "y_ccaa_12m": 1,
                                "event_group_id": r["proceeding_id"],
                                "report_date": chosen.datadate.date().isoformat(),
                                "report_release": chosen.actual_release.date().isoformat(),
                                "atq": chosen.atq,
                            }
                        )
        out = dict(r)
        out.update(
            {
                "candidate_index": i,
                "raw_compustat_name": d["conml"],
                "raw_cusip": d["cusip"],
                "raw_cik": d["cik"],
                "official_debtors": debtor,
                "official_detail_date": m["date"],
                "event_date": date,
                "date_corrected": int(date != r["initial_order_date"]),
                "review_status": status,
                "review_reason": review.get(
                    "reason",
                    "Named debtor matches raw Compustat full company name, with corroborating identifying attribute.",
                ),
                "identity_corroboration": "|".join(corroboration),
                "additional_source": review.get("source", ""),
                "source_sha256": m["sha256"],
                "event_group_id": r["proceeding_id"],
                "accepted_event": int(accepted),
                "main_period_event": int(accepted and inperiod),
                "first_event_scope": "first observed domestic CCAA in supplied 2009-2023 registry; not certified lifetime first",
                "prior_other_insolvency_date": review.get("prior_other_insolvency", ""),
                "last_report_before_event": str(
                    h[h.datadate.lt(event)].datadate.max().date()
                )
                if h.datadate.lt(event).any()
                else "",
                "positive_origins_observed_rdq": len(actual_origins),
                "positive_origins_90d_sensitivity": len(proxy_origins),
                "eligible_observed_rdq": int(bool(actual_origins)),
                "eligible_90d_sensitivity": int(bool(proxy_origins)),
                "eligibility_scope": "atq>0 and recent pre-event published report; not full feature/matching completion",
            }
        )
        out["main_exclusion_reason"] = (
            review.get("reason", status)
            if not accepted
            else "Event before main observation period 2010-2023"
            if not inperiod
            else "No pre-event report in raw extract"
            if not h.datadate.lt(event).any()
            else "No origin with positive assets and observed publication date, report age <=365 days, within 12 months before event"
            if not actual_origins
            else ""
        )
        audit.append(out)
    a = pd.DataFrame(audit)
    a.to_csv(OUT / "audit_all_94.csv", index=False, encoding="utf-8-sig")
    a[a.accepted_event.eq(1)].to_csv(
        OUT / "ccaa_events_verified.csv", index=False, encoding="utf-8-sig"
    )
    a[a.main_period_event.eq(1)].to_csv(
        OUT / "ccaa_events_2010_2023.csv", index=False, encoding="utf-8-sig"
    )
    a[a.eligible_observed_rdq.eq(1)].to_csv(
        OUT / "ccaa_events_with_pre_event_reports.csv",
        index=False,
        encoding="utf-8-sig",
    )
    a[~a.eligible_observed_rdq.eq(1)].to_csv(
        OUT / "exclusions_and_unusable.csv", index=False, encoding="utf-8-sig"
    )
    pos = pd.DataFrame(positives)
    assert not pos.duplicated(["gvkey", "prediction_date"]).any()
    pos.to_csv(OUT / "positive_month_labels_12m.csv", index=False, encoding="utf-8-sig")
    counts = {
        "candidates": len(a),
        "review_status": a.review_status.value_counts().to_dict(),
        "verified_events": int(a.accepted_event.sum()),
        "verified_case_groups": int(a[a.accepted_event.eq(1)].event_group_id.nunique()),
        "events_2010_2023": int(a.main_period_event.sum()),
        "case_groups_2010_2023": int(
            a[a.main_period_event.eq(1)].event_group_id.nunique()
        ),
        "events_with_observed_pre_event_rdq": int(a.eligible_observed_rdq.sum()),
        "events_with_90day_proxy_sensitivity": int(a.eligible_90d_sensitivity.sum()),
        "positive_month_rows": len(pos),
        "corrected_dates": a[a.date_corrected.eq(1)][
            ["gvkey", "compustat_name", "initial_order_date", "event_date"]
        ].to_dict("records"),
        "NOT_DONE": [
            "Complete population negative labels",
            "Proof of registry completeness and lifetime-first events",
            "Full feature availability and US issuer-overlap filtering",
        ],
    }
    inputs = [
        ROOT / "processed/ccaa_compustat_accepted_links.csv",
        OUT / "compustat_identity.csv",
        OUT / "compustat_candidate_history.csv",
        OUT / "review_decisions.json",
        OUT / "fetch_manifest.json",
    ]
    (OUT / "input_hashes.json").write_text(
        json.dumps(
            {
                str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in inputs
            },
            indent=2,
        )
    )
    (OUT / "summary.json").write_text(json.dumps(counts, ensure_ascii=False, indent=2))
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
