# Schedule landscape: all sixteen commuting orders of 16 demonstrations

- [PROTOCOL.md](PROTOCOL.md): design and tests, committed before data collection, with one amendment.
- `study.py` collects, `run.sh` runs one machine, `analyze.py` writes `summary.txt` (planned analysis, committed before
  results were seen).
- `sensitivity.py` and `calibrate.py` were written after seeing the results. Treat them as exploratory.

HALF, PARITY and Recursive are three of 35 four-order schedules built from xor position maps. Sixteen passes score all 35.

## Planned results, seven model and task cells, 1,725 queries

Variance reduction in percent, geometric mean over cells. Negative means the first schedule has more variance.

| Comparison | Result | Interval |
|---|---:|---|
| **Primary:** PARITY against Recursive | -0.7 | [-3.9, 2.4], 97.5% |
| **Primary:** PARITY against HALF | -0.2 | [-5.5, 5.1], 97.5% |
| PARITY against four random orders | 28.9 | [25.9, 32.0], 95% |
| PARITY against two reversal pairs | 9.5 | [4.8, 14.4], 95% |

Neither primary test separates the schedules. For HALF the average hides large differences of opposite sign:

| Cell | Queries | PARITY vs HALF | PARITY vs Recursive | PARITY vs four random |
|---|---:|---:|---:|---:|
| SmolLM2-360M, SST-2 | 331 | 37.5 [31.0, 43.2] | 9.4 [1.1, 17.4] | 32.3 |
| SmolLM2-360M, TREC | 620 | 3.2 [0.3, 6.0] | 1.2 [-0.8, 3.3] | 19.2 |
| SmolLM2-360M, SUBJ | 374 | -119.0 [-143.8, -97.4] | -8.6 [-12.6, -4.5] | 23.6 |
| Qwen2.5-0.5B, TREC | 28 | -1.5 [-16.9, 12.6] | -2.3 [-10.4, 5.0] | 31.4 |
| Qwen2.5-0.5B, SUBJ | 149 | -2.2 [-16.6, 10.1] | 1.6 [-7.2, 10.1] | 32.6 |
| Qwen2.5-1.5B, TREC | 152 | 10.2 [3.7, 16.1] | 2.7 [-1.5, 6.8] | 37.9 |
| SmolLM2-1.7B, SST-2 | 71 | 17.6 [1.3, 33.5] | -10.4 [-23.1, 0.7] | 23.3 |

- Among the 35 schedules, Recursive, HALF and PARITY rank 6, 7 and 8 on average, each with bootstrap range 3 to 9. The worst
  schedule, masks {0,1,2,3}, has 2.4 times PARITY's variance.
- No fixed schedule transferred better. The best schedule on the other cells was 5.4% worse than PARITY on the held-out
  cell [0.9, 10.2], picks held fixed.
- Accuracy: PARITY minus HALF +0.03 points [-0.25, 0.33], minus Recursive +0.14 [-0.29, 0.57], minus one order
  +3.22 [2.60, 3.83].

## Exploratory

- Leaving out SmolLM2-360M SUBJ changes PARITY against HALF to 12.0 [6.8, 17.2]. Leaving out SmolLM2-360M SST-2 changes it
  to -8.4 [-15.0, -2.2]. PARITY against Recursive includes zero in every variant tried (`sensitivity.txt`).
- HALF does relatively better where more of the order effect flips sign under full reversal: 84% of the contrast energy in the
  SUBJ cell it wins, 37% in the SST-2 cell it loses. HALF contains the full reversal, so it cancels exactly those contrasts.
- Choosing a schedule per cell from 20 calibration queries came within 2.9 to 12.7% of the best held-out schedule and
  averaged 10.7% less variance than PARITY and than HALF over six cells. Against PARITY the gain comes from one cell,
  SmolLM2-360M SUBJ; four of the other five were 1 to 6% worse (`calibrate.txt`).

## Data problems

- Qwen2.5-0.5B TREC has 28 queries because its machine appears to have been suspended for about 40 minutes.
- Qwen2.5-1.5B TREC contains only entity and place questions. Queries cycle through the four classes, and this machine took
  every second one. Only half of that cell was collected.
- Qwen2.5-1.5B SUBJ was not run. The larger models have few queries.
- Leaving out either or both TREC cells above does not change the conclusion of the primary tests.
