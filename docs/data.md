# Data access and contracts

The code and synthetic tests work without project data. Reconstructing the research cohorts requires institutional access, historical extracts, entity crosswalks and human review. The [MIT license](../LICENSE) covers the project code and documentation. Access to the underlying datasets is separate. Run commands from the project root without disabling Python assertions. Store all restricted inputs in ignored `data/` and derived outputs in `outputs/` or the indicated private staging directories. Use only trusted artifacts. The original workflows load model files, pickle objects and a local Python model definition.

## US inputs

1. Obtain authorized exports through [WRDS](https://wrds-www.wharton.upenn.edu/) for Compustat North America quarterly and Security Daily, CRSP daily, delistings and index returns, the CRSP/Compustat link and S&P ratings. Supply the historical rates series. Keep identifiers as strings and preserve source sorting, dates, units and vintage.
2. Place the extracts below in `data/raw/`. [Quarterly code](../pipeline/s2_fundamentals.py) lists the stock, flow and year-to-date fields. The [CRSP extractor](../pipeline/s3_extract_crsp.sh) uses positional fields that differ between the two exports. Verify the column order before running. Security Daily uses headers.
3. In `data/us/data/` place compustat_firms.csv (gvkey, dlrsn, dldte), cds_events_matched.csv (cls, gvkey, event_date) and edgar_8k_events.csv (gvkey, items, report_date, filing_date). Obtain CDS auction records under their source terms and review entity matches. To build the EDGAR file from a local cik_list.csv (cik, gvkey), set SEC_USER_AGENT to a valid contact in the shell and run `python -m pipeline.edgar`. Check missing submissions against [EDGAR](https://www.sec.gov/edgar/search/).
4. Install Bash, gzip, mawk and zstd. Use a dedicated empty work area. Run `bash pipeline/run_all.sh`. It replaces intermediate shards and generated tables. Settings live in [config.py](../pipeline/config.py). The CLI expects the default processed location.

```text
compustat_quarterly_1987_2023.csv.gz
compustat_secd_daily_*.csv.gz
crsp_compustat_link_1970_2025.csv.gz
crsp_daily_1962_2013.csv.gz
crsp_daily_2014_2025_hl.csv.gz
crsp_delistings_1986_2025.csv.gz
crsp_indexes_daily_1987_2025.csv.gz
frb_rates_daily_1987_2025.csv.gz
sp_ratings_1987_2017.csv.gz
```

### Processed schema

| Under data/us/processed | Required contents |
|---|---|
| panel.csv.gz | Unique gvkey and datadate, ts, permno, split, q_index, eligibility flags, next_default_date, months_to_default, y_3m through y_36m, ordered features |
| features.json | fundamental, market_firm and market_macro arrays of column names |
| paper_sample.csv | gvkey, datadate, paper_role and sampling metadata |
| prices/prices_*.csv.gz | permno, date, close_idx, high_idx, low_idx |
| fund_panel.csv.gz | Quarterly releases and rdq_imputed for follow-up checks |
| defaults.csv | Event cluster start, gvkey and evidence sources |

The historical snapshot is part of the design. Several runners reject row counts or hashes that differ. New exports may require a separately documented protocol. Keep assertions enabled and investigate deviations.

## Canadian preparation

Use the [Office of the Superintendent of Bankruptcy](https://ised-isde.canada.ca/site/office-superintendent-bankruptcy/en) CCAA records and initial orders. Preserve evidence for entity matches and order dates. Obtain licensed Canadian Compustat and Orbis extracts. The review decisions and matched registries are private prerequisites. Candidate names or company deletion dates alone cannot certify an event.

- Under `data/ca/raw/` supply compustat_canada_quarterly_all_fields_1987_2026.csv.gz and orbis_canada_company_lookup.csv.gz. Under `data/us/raw_slim/` provide compustat_quarterly_1987_2023.csv.gz for identity screening and compustat_security_daily_1996_2021_full.csv.gz for 11.
- Under `data/ca/processed/` supply canada_default_events_final_1987_2023.csv and ccaa_compustat_accepted_links.csv. Review the legacy 367 candidates and 94 links separately. Under `data/ca/review/` supply compustat_identity.csv, compustat_candidate_history.csv, review_decisions.json, fetch_manifest.json and sources/osb_ID.html plus matching text extracts. The [review code](../korangi/labels.py) verifies source digests.
- Supply private review/adjudication.json with wrong_entity and prior_events arrays of issuer keys, additions mapping each issuer to [case key, order date, reason], and cleared_pairs as [issuer, case key] pairs. The port moves case-specific decisions out of the source.
- Under `data/ca/cohort/` stage registry_all_cases.csv (case_key, initial_order_date, company_name_raw, detail_url), sources/case_KEY.txt for reviewed additions and sources/DEXCAUS.csv with observation_date and DEXCAUS from [FRED](https://fred.stlouisfed.org/series/DEXCAUS).
- After checking completion, copy outputs/temporal_cpu.zip to data/07a.zip. This contains the US splits, scalers and baseline models. Run the following sequence only with all prerequisites present.

```bash
mkdir -p data/ca/audit data/ca/cohort data/ca/11
python -m pipeline.audit
python -m korangi.labels
python -m pipeline.universe
python -m pipeline.universe --screen
python -m pipeline.registry
python -m pipeline.features
python -m pipeline.cohort
python -m pipeline.validate
python -m pipeline.canada_cpu
```

Review unresolved links before freezing a cohort. The [endpoint function](../korangi/outcomes.py) applies calendar boundaries after prior events and exclusions. [Validation](../pipeline/validate.py) reconstructs 200 windows, checks dates, follow-up and feature order and exports numerical Logit coefficients. The Canadian test includes a 2011–20 primary mask within a broader 2010–22 file.

## Model inputs

1. Run `python -m pipeline.prepare_context` for 09. This writes aligned US and Canadian tables and a manifest. Run 10 can use those inputs without fitting 09 first.
2. Copy the completed outputs/temporal.zip to data/07.zip. Run `python -m pipeline.prepare_full` for 10. It selects the US fundamental checkpoint by validation performance and assembles twelve-quarter histories. Check feature order, row IDs and the training count before running 10.
3. After 10, copy outputs/10_full_train_resume.zip to data/10.zip. Run `python -m pipeline.daily`, `python -m pipeline.prepare_frozen` and `python -m pipeline.validate_frozen` in order. Check quote coverage and exact row alignment before 11. The validation includes small CPU inference and a resume check with private inputs.

See the [experiment map](experiments.md) for execution commands. Match outputs to their own manifests. The raw exports, historical data vintage, review decisions, weights and bundled predictions are absent.

## Reuse

This is independent research based on [Korangi, Mues and Bravo](https://doi.org/10.1016/j.ejor.2022.10.032), adapted from the project team's supplied scripts. The paper authors are credited for the method. The project code and documentation are available under the [MIT license](../LICENSE). The article, source datasets, libraries and pretrained weights retain their respective terms. Review [TabICL](https://huggingface.co/jingang/TabICL) and [Kumo-Tabular](https://huggingface.co/nvidia/Kumo-Tabular) terms before obtaining weights. Keep model caches and restricted derivatives private.
