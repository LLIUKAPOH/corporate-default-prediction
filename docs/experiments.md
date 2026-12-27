# Experiment map

Start in the repository root with the [environment](../README.md#quickstart) and [data contracts](data.md). Each job name below completes the command `python -m korangi JOB`. The CLI never starts training on import. Runs can take hours and require licensed inputs. Use fresh destinations. Check completion flags and expected trial counts before reading any score.

**Evidence key.** Executed means stored output in the original notebook. Reported means prior aggregate evidence in the slides or project records. Code identifies a workflow or optional protocol. All reported metrics come from historical runs.

## Panel and historical notebooks

Run `bash pipeline/run_all.sh` to convert authorized source extracts into the US panel, price shards and sampled keys. [Settings](../pipeline/config.py) control dates, firm split and seed. For the following [historical jobs](../korangi/historical.py), U denotes `data/us/processed`, T denotes `outputs/historical/tensors` and R denotes `outputs/historical/results`. Shared [model code](../korangi/models.py) writes JSON lines and branch weights. The old 11-hour budget can leave a partial grid.

| Source experiment | Job | Inputs → outputs | Status and evidence |
|---|---|---|---|
| 00 build tensors | `legacy-00` | U → T, fold IDs and scalers | Code, fixed firm-training scaling |
| 01 Logit and XGB | `legacy-01` | T → R | Historical search, superseded for quarterly comparison |
| 02a quarterly | `legacy-02a` | T → R, branch weights | Historical, use corrected job below |
| 02b prices | `legacy-02b` or `legacy-02b1` then `legacy-02b2` | T → 24-month weights | Reported, slides 7 and 11 |
| 03 price windows | `legacy-03` | T and 02b settings → R | Reported, slide 11 |
| 04 multimodal | `legacy-04` | T and 02 branches → R | Reported, slides 5 and 7 |
| 05a / 05b | `legacy-05a`, `legacy-05b` | T and 02 parameters → folds 0–4, 5–9 | [Historical three-channel estimates](results.md#historical-three-channel-cross-validation) |
| 06 coalitions and periods | `legacy-06` or `legacy-06-reuse` | T and 02 weights → R and table6_periods.csv | Reported, slide 12 |
| 07 / 07a / 07b | `legacy-07`, `legacy-07a`, `legacy-07b` | T, 02 parameters → R, time split | Code, superseded by fresh temporal runs |
| 08 learning rates | `legacy-08` | T and 02 weights → R and lr_weights | Diagnostic only |
| 99 summary | `legacy-99` | R → console tables | Summary only, packaging omitted |

## Separate US protocols

Each job reads U and writes `outputs/JOB` unless specified. The [CLI](../korangi/__main__.py) supplies dependencies. Quarterly inputs require the original sample keys and feature order.

| Source → module | Job | Output | Evidence |
|---|---|---|---|
| 01/07b → [CPU baselines](../korangi/paper_cpu.py) | `paper_cpu` | results.csv and per-fit artifacts | Reported 01, slide 3. Firm quarterly and temporal price tasks differ |
| Remaining seven → [continuation](../korangi/remaining.py) | `remaining` | Separate results.csv | Only 36m combined XGB and six temporal price logits. Avoid counting duplicate fits |
| 02a corrected → [quarterly](../korangi/quarterly.py) | `quarterly` | metrics.csv, histories, 12 selected models | Reported, slides 3 and 7. GPU |
| 05a fold 0 → [probe](../korangi/probe.py) | `probe` | Market diagnostic | Code, single fold |
| 05ab + 07 → [grouped](../korangi/grouped.py) | `grouped` | 30 grouped and 3 temporal fits | [Reported quarterly comparison](results.md#why-we-reran-only-the-quarterly-models), seed 42 |
| 05 quarterly → [CV](../korangi/cv.py) | `cv` | Fold scores and paired summaries | Optional sensitivity analysis, three seeds |
| 07a → [CPU temporal](../korangi/temporal_cpu.py) | `temporal_cpu` | temporal_cpu.zip, 36 fit target | Reported upstream source for Canadian and foundation inputs |
| 07 and continuations → [fresh temporal](../korangi/temporal.py) | `temporal` | temporal.zip, depth trials, fusion, predictions | Reported, slides 4, 6, 7. GPU |
| 10/11/12 clean-time → [independent market test](../korangi/clean_time.py) | `clean_build` then `clean_tep` or `clean_xgb` | U → clean_build tensors → scores | Code, separate experiment family |

For the retrospective comparison run `python -m korangi.top5 outputs/temporal.zip`. Both prediction files must have identical keys and outcomes. Sort by descending probability and then by the observation key, taking round(0.05 × N). Counts appear on stdout. See [slide evidence](results.md#us-results--presentation-evidence).

## Canadian and foundation protocols

Prepare local inputs in the order given in [Data access](data.md). The independent 08 Canadian test has no relation to the historical learning-rate check.

| Source → module | Job or command | Inputs → outputs | Evidence |
|---|---|---|---|
| Candidate [audit](../pipeline/audit.py), [review](../korangi/labels.py) | `python -m pipeline.audit`, `python -m korangi.labels` | Candidate records → flags, reviewed links | Code, human decisions required |
| [Screen](../pipeline/universe.py), [resolve](../pipeline/registry.py), [build](../pipeline/cohort.py) | See data guide | Registry, reports, FX and 07a → cohort | Code, row count corroborated by 10 |
| 08 [Canadian CPU](../pipeline/canada_cpu.py) | `python -m pipeline.canada_cpu` | Validated cohort and 07a models → metrics.csv | Code, frozen sequence baselines |
| 09 [context](../korangi/context.py) | `09` | data/09/foundation_12m_inputs → outputs/09 | Reported subset, slide 10 |
| 10 [full](../korangi/full.py) | `10` | data/10/foundation_full_inputs → outputs/10 | Executed historical table, slides 8 and 10 |
| 11 [frozen branches](../korangi/frozen.py) | `11` | data/ca/11/canada_07_inputs → outputs/11 | Optional frozen five-model evaluation |

For 09 and 10 install `python -m pip install -r requirements-foundation.txt` alongside PyTorch in a compatible CUDA environment. Both retrieve pinned model revisions and check their hashes. Outputs include per-split scores and paired issuer-cluster bootstrap estimates. For temporal, 09, 10 or 11 supply `--resume PATH` only with a trusted matching archive and a clean destination. Check the run status before interpreting metrics.
