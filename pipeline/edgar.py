"""Collect Item 1.03 and 2.04 candidates for an authorized local CIK map."""

import csv
import json
import os
import sys
import time
import urllib.error
import urllib.request

USER_AGENT = os.environ.get("SEC_USER_AGENT", "")

HERE = os.environ.get("KR_ROOT", "data/us")
DATA = os.path.join(HERE, "data")
CIKS = os.path.join(DATA, "cik_list.csv")
OUT = os.path.join(DATA, "edgar_8k_events.csv")
DONE = os.path.join(DATA, "edgar_done_ciks.txt")
ITEMS = ("1.03", "2.04")
MIN_INTERVAL = 0.125

_last = [0.0]


def get_json(url):
    wait = MIN_INTERVAL - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(5):
        try:
            _last[0] = time.time()
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code in (429, 503):
                time.sleep(2**attempt * 5)
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            time.sleep(2**attempt)
    raise RuntimeError(
        "Request retries exhausted. Check data coverage before continuing."
    )


def rows_from(block, cik, gvkey):
    out = []
    n = len(block.get("form", []))
    for i in range(n):
        form = block["form"][i]
        if not form.startswith("8-K"):
            continue
        items = block.get("items", [""] * n)[i] or ""
        hit = [it for it in ITEMS if it in items.split(",")]
        if not hit:
            continue
        out.append(
            [
                gvkey,
                cik,
                form,
                block["filingDate"][i],
                block.get("reportDate", [""] * n)[i],
                items,
                block["accessionNumber"][i],
            ]
        )
    return out


def main():
    if "@" not in USER_AGENT:
        sys.exit("Provide your contact in SEC_USER_AGENT.")
    done = set(open(DONE).read().split()) if os.path.exists(DONE) else set()
    todo = [r for r in csv.DictReader(open(CIKS)) if r["cik"].lstrip("0") not in done]
    new_file = not os.path.exists(OUT)
    out = open(OUT, "a", newline="")
    w = csv.writer(out)
    if new_file:
        w.writerow(
            ["gvkey", "cik", "form", "filing_date", "report_date", "items", "accession"]
        )
    dlog = open(DONE, "a")
    t0 = time.time()
    for k, r in enumerate(todo, 1):
        cik = r["cik"].lstrip("0")
        js = get_json(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json")
        if js:
            rows = rows_from(js["filings"]["recent"], cik, r["gvkey"])
            for f in js["filings"].get("files", []):
                if f.get("filingTo", "9999") < "2004-01-01":
                    continue
                extra = get_json("https://data.sec.gov/submissions/" + f["name"])
                if extra:
                    rows += rows_from(extra, cik, r["gvkey"])
            w.writerows(rows)
        out.flush()
        dlog.write(cik + "\n")
        dlog.flush()
        if k % 200 == 0:
            el = time.time() - t0
            print(
                f"{k}/{len(todo)} issuers, ~{el / k * (len(todo) - k) / 60:.0f} minutes left",
                flush=True,
            )
    print("Saved:", OUT)


if __name__ == "__main__":
    main()
