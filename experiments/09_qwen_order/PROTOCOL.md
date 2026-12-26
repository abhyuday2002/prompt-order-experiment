# Protocol, fixed before data collection

Written 26 December 2026, after the exploratory runs in `pilot/` and before any run in `results/`.

**Question.** With four passes over one set of demonstrations, does PARITY estimate the all-order mean score of a frozen
pretrained model with lower variance than HALF?

**Task.** SST-2 validation queries, plain `Review: ... Sentiment: positive|negative` prompt, one query per prompt.
Demonstrations come from the training split, balanced by class, longer than 12 characters, excluding exact normalized
matches to validation text. Every query gets its own support set. The 64 pilot queries are excluded.
Scores are the next-token logits of ` negative` and ` positive`, centered over the two labels.

| Cell | Model | Demonstrations | Queries | Random starts | Orders per start |
|---|---|---:|---:|---:|---:|
| A, primary | Qwen2.5-0.5B-Instruct | 8 | 800 | 2 | 8 |
| B, primary | Qwen2.5-1.5B-Instruct | 8 | 800 | 2 | 8 |
| C, secondary | Qwen2.5-0.5B-Instruct | 16 | 400 | 2 | 11 |
| D, secondary | Qwen2.5-1.5B-Instruct | 16 | 400 | 2 | 11 |

**Primary estimate.** 100 x (1 - V_PARITY / V_HALF), each V a mean over queries. V is the variance of the eight-order
mean over random starts plus the mean squared BC (HALF) or ABC (PARITY) contrast. This is the exact identity of the
paper, estimated from the same eight passes. Intervals resample queries, 10,000 bootstrap draws.

**Decision rule.** Two primary tests, so each uses a 97.5% interval. PARITY is supported in a model if its interval is
entirely above zero, HALF if entirely below, otherwise the cell is inconclusive.

**Secondary, 95% intervals, no multiplicity correction.** Reduction against four random orders and two reversal pairs
(both computed from the same passes); direct two-start variance estimates; accuracy and disagreement differences;
all seven contrast energies; at 16 demonstrations, PARITY against the Recursive schedule of study 06. At 8 demonstrations
Recursive is identical to PARITY.

**Stopping.** Fixed query counts. No interim look decides whether to continue. Cells run in the order A, B, C, D and any
unfinished cell is reported as unfinished.

**Numerics.** bfloat16, batch size 1, so each prompt has one deterministic score. Noise relative to float32 inflates both
contrasts about equally and pulls the ratio toward zero.

**Scope.** One task and one model family. A positive result concerns score stability, not accuracy.
