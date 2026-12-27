# Evidence ledger

The local code inventory contains 390 index rows, 130 distinct packaged paths and 124 distinct SHA-256 values. Every indexed digest was located. The index records 220 Python, 137 notebook, 18 shell, 11 text and four Markdown references including duplicates. There are [37 packaged notebook files](notebooks.md), including alternate releases and continuations. One has stored execution outputs. Source locations and original files stay private.

## Which version ran?

Digest prefixes refer to source bytes before porting. The project scripts are reformatted Python ports with English diagnostics, explicit imports and local paths. File hashes and resume identities change. Use new output directories and do not assume old partial checkpoints are interchangeable.

| Evidence | Interpretation |
|---|---|
| Executed 10 notebook, `02577391eccf` | Five completed models. Its embedded runner exactly matches the direct runner `216ec4d88ff0` and the full-run launcher. [Port](../korangi/full.py). |
| Other 10 runner, `6156275b84bc` | Adds a foundation preflight call and changes setup telemetry. The reported table comes from the direct runner above. |
| 09 runner, `490265c2b9b1` | Both launchers embed identical code. Slide 10 compares XGBoost and KumoTabular across training sizes. |
| 11 evaluator, `802d85d443e3` | Both copies agree on the five frozen models and the Canadian cohort from 10. |
| 07 temporal runner, `9a1cf9d436a7` | Initial and continuation launchers contain the same core. Their setup and resume checks vary. Use the selected temporal run for the top-5% comparison. |
| Corrected 02a, `6ccc1cde64af` | Embeds the quarterly runner and grouped preprocessing. Keep separate from the original single-channel experiment. |
| Grouped `68063ee24ee2` and CV `daf61b6f4ab0` | The reported 33 fits use the grouped runner. The three-seed CV protocol is a separate design. |
| Main library `eb999ae07276` and embedded `e7a3648f34d4` | The latter copies the firm index before shuffling. The shared port defaults to the copy for read-only array compatibility. The archive variant `ae695c7d16f2` reuses the pretrained head on singleton coalitions. It is available as legacy-06-reuse. The archived scores do not identify the exact variant. |

The [results ledger](results.md) distinguishes stored output from slide evidence. The seminar presentation and research history clarify which experiments were combined. Explanatory examples are excluded from reported scores. The paper reference is the supplied manuscript, [arXiv v4](https://arxiv.org/abs/2111.09902v4), especially Figure 1 and Tables 2 and 4. No paper, slide deck, conversation, raw log or notebook dump is included.

## Environment

The executed 10 output identifies Tesla T4 and PyTorch 2.11.0+cu130. A Python 3.13 package path appears in the output. The installation cells for 09/10 request the versions in [requirements-foundation.txt](../requirements-foundation.txt). Those pins record requested packages, not an independently captured environment lock. Earlier runs used different environments. [requirements.txt](../requirements.txt) is a working environment specification for the port. Select a compatible PyTorch build for the target hardware. Repeated runs can differ across libraries and devices.

## Scope of verification

Local checks exercise synthetic events, calendar boundaries, time gaps, grouped folds, train-only scaling, missingness, price cutoffs, model shapes, depth selection, Shapley arithmetic and rank ties. The stored run 10 table was compared with the presentation. No licensed panel, foundation weights, training process, live registry collection or full resumption sequence was used in these checks.
