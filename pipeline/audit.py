"""Read-only audit of legacy candidates; outputs are NOT training labels."""

import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path("data/ca")
OUT = Path("data/ca/audit")


def read(name):
    with (ROOT / "processed" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


rows = read("canada_default_events_final_1987_2023.csv")
links = {r["gvkey"]: r for r in read("ccaa_compustat_accepted_links.csv")}
for r in rows:
    reasons = []
    date = r["proposed_event_date"]
    if not date or not "1987-01-01" <= date <= "2023-12-31":
        reasons.append("outside_1987_2023")
    if r["proposed_date_source"] == "Compustat_dldte":
        reasons.append("deletion_date_is_not_verified_event_date")
    if re.search("\\b(ETF|FUND|FUNDS)\\b", r["compustat_name"], re.I):
        reasons.append("possible_fund_requires_entity_type_review")
    link = links.get(r["gvkey"], {})
    r["match_method"] = link.get("match_method", "")
    r["registry_url"] = link.get("detail_url", "")
    if r["proposed_date_source"] == "OSB_CCAA_initial_order":
        reasons.append("verify_legal_entity_and_earliest_event")
    if (
        r["gvkey"]
        in json.loads((ROOT / "review/adjudication.json").read_text())["wrong_entity"]
    ):
        reasons.append("confirmed_wrong_entity_event")
    if r["proposed_date_source"] == "manual_verified_legal_source":
        reasons.append("recheck_primary_source_and_entity")
    r["audit_flags"] = "|".join(reasons)
    r["audit_training_ready"] = "0"
with (OUT / "all_367_candidates_audited.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
summary = {
    "rows": len(rows),
    "source_counts": dict(Counter((r["proposed_date_source"] for r in rows))),
    "flags_nonexclusive": dict(
        Counter((v for r in rows for v in r["audit_flags"].split("|")))
    ),
    "within_cutoff_by_source": dict(
        Counter(
            (
                r["proposed_date_source"]
                for r in rows
                if "outside_1987_2023" not in r["audit_flags"]
            )
        )
    ),
    "ccaa_match_methods": dict(Counter((r["match_method"] for r in links.values()))),
    "note": "No candidate automatically certified. Existing source files unchanged.",
}
(OUT / "summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(summary, ensure_ascii=False, indent=2))
