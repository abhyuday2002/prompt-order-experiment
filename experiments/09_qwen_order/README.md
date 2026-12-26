# Four-pass order study on pretrained Qwen

- [PROTOCOL.md](PROTOCOL.md): question, cells and decision rule, committed before the runs.
- [pilot/](pilot): exploratory runs that shaped the design.
- `study.py` runs or resumes a cell and packs it; `analyze.py` writes `summary.txt`; `analyze.py --test` checks the estimators.
- `results/CELL.npz`: logits, demonstration order, validation index and label for every query. `results/CELL/config.json`:
  model revision, seed and library versions. The runs wrote one file per query, joined afterwards without changing a value.

Needs Python 3.12, numpy, torch, datasets and `transformers>=4.45,<5`. On a 4-core CPU with 15 GB of memory use
`--workers 4` for the 0.5B model and `--workers 2` for the 1.5B model.

    python study.py --run --cell A --workers 4
    python study.py --pack --cell A
    python analyze.py

## Results

All four cells finished with the query counts fixed in the protocol. Score variance reduction of PARITY, percent:

| Cell | Against HALF | Four random orders | Two reversal pairs | Recursive (direct) |
|---|---:|---:|---:|---:|
| A, 0.5B, 8 demos, primary | 39.1 [32.2, 45.6] | 59.0 [55.6, 62.4] | 57.6 [53.2, 61.6] | same orders |
| B, 1.5B, 8 demos, primary | 9.6 [0.1, 18.2] | 43.2 [38.7, 47.4] | 33.0 [26.7, 38.6] | same orders |
| C, 0.5B, 16 demos, secondary | 27.9 [18.5, 36.6] | 31.3 [24.5, 37.8] | 32.4 [23.0, 40.5] | -4.7 [-28.5, 14.9] |
| D, 1.5B, 16 demos, secondary | 18.6 [12.1, 24.7] | 22.9 [14.9, 30.2] | 28.7 [20.2, 36.3] | -19.9 [-43.1, 0.3] |

Intervals are 97.5% for the two primary HALF comparisons and 95% elsewhere, without multiplicity correction.
Negative values mean PARITY has the higher variance.

- Both primary tests pass the decision rule. Cell B is borderline: over eight other bootstrap seeds the lower limit
  ranged from -0.08 to 0.39.
- PARITY has lower variance than random orders and reversal pairs in every cell. ABC is the smallest of the seven
  contrast energies in every cell.
- PARITY shows no advantage over Recursive, which has the lower point estimate in both 16-demonstration cells.
  Neither interval excludes zero.
- No accuracy gain over HALF. PARITY minus HALF, in points: A -0.06 [-0.62, 0.50], B -0.56 [-1.06, -0.06],
  C +0.88 [-0.25, 2.00], D -0.38 [-1.12, 0.12].

Computed afterwards, not in the protocol: HALF against four random orders was 32.7 [27.7, 37.4], 37.2 [32.1, 42.0],
4.7 [-6.3, 14.5] and 5.2 [-3.8, 14.2] in cells A to D. Recursive against HALF was 26.0 [8.9, 40.1] in C and
28.5 [11.6, 42.9] in D (direct estimates).

`analyze.py` was changed after cell A finished to skip incomplete cells, and at the end to read the packed files. Estimators
and intervals did not change.
