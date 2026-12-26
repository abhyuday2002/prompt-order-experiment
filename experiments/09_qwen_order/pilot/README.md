# Qwen pilot, 26 December 2026

First runs of the order study on a pretrained language model (Qwen2.5-0.5B-Instruct, SST-2, 8 demonstrations, CPU).
These runs were used to choose the design in the parent folder. Treat them as exploratory.

1. **results/ab_labels_32q**: `07_order_pilot/study.py --run --queries 32 --shots 8 --repeats 4 --batch 8` exactly as supplied, float32.
   The model answers B on almost every query, so accuracy and disagreement carry no information.
   On a separate balanced set of 100 queries this prompt has AUC 0.483 (`prompts.py`).
2. **results/word_labels_64q**: `word_pilot.py`, same design with a plain `Review: ... Sentiment: positive` prompt,
   64 other queries, 2 random starts, bfloat16. Run once with last argument 0 and once with 1 to cover all queries:
   `python word_pilot.py Qwen/Qwen2.5-0.5B-Instruct 8 64 2 OUT 0`

`python analyze.py results/NAME` prints the saved `.txt` summaries.

Prompt check, 100 balanced validation queries, one random order each, bfloat16 (`prompts.py`):

| Prompt | 0.5B accuracy | 0.5B AUC | 1.5B accuracy | 1.5B AUC |
|---|---:|---:|---:|---:|
| Supplied A/B prompt | 0.510 | 0.483 | 0.810 | 0.908 |
| Supplied prompt, A and B swapped | 0.540 | 0.582 | 0.730 | 0.918 |
| Plain text, word labels | 0.900 | 0.951 | 0.960 | 0.985 |
| Chat turns, word labels | 0.910 | 0.954 | 0.940 | 0.971 |

Numerical noise (`bench.py`, 16 prompts): float32 gives the same A/B logit margin at batch sizes 1, 8 and 16 to four
decimals. bfloat16 differs from float32 by 0.061 RMS at batch size 1, and by 0.108 RMS between batch sizes 1 and 8.
The standard deviation over the eight orders was 0.41 and 0.65 for the two queries checked.

With 8 demonstrations the Recursive schedule of study 06 (`design(n, 4)`) contains the same four orders as PARITY.
Separating the two requires at least 16 demonstrations.
