# Beyond Reversal

How should a model read an unordered set of examples when it only gets four passes? This project compares ways of averaging scores over example orders, from synthetic associative memory to small Transformers trained from scratch.

**Start with the [research handoff](HANDOFF.md)** for the timeline, definitions, results, caveats and next experiment. The [ACL-style draft](papers/Beyond_Reversal.pdf) covers delta-rule memory. The [Transformer supplement](papers/Transformer_Stress_Test.pdf) reports the later intervention study.

## Main findings

PARITY couples four orders by flipping an even number of three switches. The switches exchange halves, exchange quarters within halves and reverse each quarter. HALF uses a random base order, its reverse, a half turn and that rotation’s reverse. Both start uniformly, reset the model between passes and average class scores before choosing a label.

| Comparison | Finding |
|---|---|
| 128-fact delta recall | Against HALF, PARITY reduced centered score variance by 31.66% and improved accuracy by 0.956 percentage points. |
| Eight-language classification | Variance fell 13.72%. The accuracy difference was 0.015 points. |
| Ten small causal Transformer checkpoints | Across two training families the variance advantage dropped from about 9.3% to 1.3–1.6% when we enabled an attention distance penalty. |
| Separate-label Transformer, 1.19M parameters | The comparison against HALF was inconclusive at 128 and 512 examples. |
| Pretrained Qwen2.5 on SST-2, 8 examples | Variance fell 39.1% against HALF at 0.5B and a borderline 9.6% at 1.5B. No accuracy gain over HALF. |
| Pretrained Qwen2.5 and SmolLM2, three tasks, 16 examples | PARITY, HALF and Recursive tied on average. PARITY had 28.9% less variance than four random orders. Which schedule is best depends on the model and task. |

These are exploratory results. The classifiers trained in this project use projected features. Studies 09 and 10 use frozen pretrained language models, with their main tests fixed before data collection. **The paper draft predates both and has not been updated.** See the [paired results](experiments/08_transformers/replication.csv) and [recurrent comparisons](experiments/06_beyond_reversal/contrasts.csv).

## Quick start

Use Python 3.12 on Linux. The experiments are unpacked. Run the first command below before using either text study. It joins three binary parts from [data](data) into the original projections.npz in both study folders, then verifies all 320 source files. It leaves existing files untouched. From the repository root, check integrity with only the standard library, then run the offline verification suites.

```bash
python3 verify.py --hashes-only
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python verify.py
```

The checks do not retrain models or download datasets. They cover studies 05 to 08. Studies 09 and 10 have their own `--test` checks and also need torch, transformers and datasets. Each study is self-contained. Run individual programs from the directory containing their script. Reproduction scripts can overwrite results, so use a fresh clone or branch. The hash check compares against the original snapshot and will flag deliberate changes.

## Experiments

| Directory | Contents |
|---|---|
| [01 · Swaps](experiments/01_swaps) | Single-bridge and multi-hop interference experiments |
| [02 · Retrieval](experiments/02_retrieval) | Learned delta and diagonal memories, error predictors |
| [03 · Controls](experiments/03_controls) | Separating order effects from random rerun noise |
| [04 · Inference](experiments/04_inference) | Reversal, random and confidence-gated replay |
| [05 · Four passes](experiments/05_four_passes) | HALF, digits, shifts, stress tests and larger checkpoints |
| [06 · Beyond Reversal](experiments/06_beyond_reversal) | PARITY, proofs, counterexample, text features and results |
| [07 · Order pilot](experiments/07_order_pilot) | GPT banking pilot and [pretrained starter notebook](experiments/07_order_pilot/start.ipynb) |
| [08 · Transformers](experiments/08_transformers) | 20 checkpoints, position intervention, Spanish GPT outputs and memory benchmarks |
| [09 · Qwen order study](experiments/09_qwen_order) | HALF and PARITY on pretrained Qwen2.5 0.5B and 1.5B, SST-2, 8 and 16 examples |
| [10 · Schedule landscape](experiments/10_schedule_landscape) | All 35 four-order schedules from sixteen orders, two model families, three tasks |

The [first report](papers/Four_Passes.pdf), [LaTeX sources](papers/latex), [reference links](REFERENCES.md), [file index](FILE_INDEX.csv) and [continuation prompt](RESUME_PROMPT.txt) are included. The index maps all 314 files from the eight original ZIPs plus six standalone files to their Git paths. Git stores repeated content once. All NumPy checkpoints are stored directly. The 23 MB feature array is stored once in three parts to fit the upload limit.

## Scope and data

This research assumes exchangeable examples. Do not shuffle time-dependent records or overwrite histories. The studies reuse some checkpoints and datasets. Evaluation counts are correlated. See the handoff for uncertainty estimates and limitations.

The [archive](archive) preserves prior handoff materials, including Spanish message excerpts from software localization catalogs. Check data rights and attribution before public redistribution. The projects and catalog hashes are documented in the experiment folders. AI-assisted research drafts require human review before submission.
