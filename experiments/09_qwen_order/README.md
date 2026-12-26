# Four-pass order study on pretrained Qwen

- [PROTOCOL.md](PROTOCOL.md): question, cells and decision rule, committed before the runs.
- [pilot/](pilot): exploratory runs that shaped the design.
- `study.py` runs or resumes a cell; `analyze.py` writes `summary.txt`; `analyze.py --test` checks the estimators.
- `results/CELL/`: one file per query with logits, demonstration order, validation index and label.

Needs Python 3.12, numpy, torch, datasets and `transformers>=4.45,<5`. On a 4-core CPU with 15 GB of memory use
`--workers 4` for the 0.5B model and `--workers 2` for the 1.5B model.

    python study.py --run --cell A --workers 4
    python analyze.py
