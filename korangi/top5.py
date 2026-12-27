"""Compare the top five percent from two saved run 07 prediction files."""

import argparse
import csv
import gzip
import zipfile


def load_predictions(archive, name):
    rows = {}
    with archive.open(name) as member, gzip.open(member, "rt") as stream:
        for row in csv.DictReader(stream):
            key = (row["gvkey"], row["datadate"], row["ts"])
            if key in rows:
                raise ValueError(f"Duplicate observation: {key}")
            rows[key] = (float(row["p_12m"]), int(row["y_12m"]))
    return rows


def positive_cases_in_top(rows, size):
    ordered = sorted(rows, key=lambda key: (-rows[key][0], key))
    return {key for key in ordered[:size] if rows[key][1] == 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", help="Path to completed 07 temporal results ZIP")
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as archive:
        market = load_predictions(archive, "mkt_predictions.csv.gz")
        full = load_predictions(archive, "price_mkt_fund_predictions.csv.gz")
    if market.keys() != full.keys() or any(
        (market[k][1] != full[k][1] for k in market)
    ):
        raise ValueError("Observations or outcomes differ between models")
    size = round(len(market) * 0.05)
    a = positive_cases_in_top(market, size)
    b = positive_cases_in_top(full, size)
    print(f"Rows: {len(market)}, reviews per model: {size}")
    print(
        f"Market: {len(a)}, full: {len(b)}, shared: {len(a & b)}, gain: {len(b) - len(a)}"
    )


if __name__ == "__main__":
    main()
