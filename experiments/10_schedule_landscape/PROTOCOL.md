# Protocol, fixed before data collection

Written 26 December 2026, after study 09 and a prompt accuracy check (`study.py --prompt`, items outside the study),
before any run in `results/`.

**Observation behind the design.** With 16 demonstrations, HALF, PARITY and Recursive each consist of four position
maps i -> i xor m. Their masks m are HALF {0,15,8,7}, PARITY {0,12,11,7}, Recursive {0,11,6,13}. All sixteen xor maps
commute, so a pass over all sixteen gives every one of the 35 four-order subgroup schedules exactly:

V(K) = V16 + sum of E_u over nonzero u with <u,m> = 0 for every m in K,

where V16 is the variance of the sixteen-order mean over uniform base orders and E_u the mean squared Walsh contrast.
This is the identity of study 09 with one more switch. The surviving contrasts are {3,5,6} for HALF, {3,13,14} for
PARITY and {7,9,14} for Recursive.

**Data.** 16 class-balanced demonstrations, a fresh support set and 2 uniform base orders per query, 16 orders per base.
Tasks: SST-2 sentiment, TREC question type (entity, person, place, number), SUBJ (plot or review). Query items are
class balanced and disjoint from the demonstration pools. Scores are next-token logits of the label words, centered.
bfloat16, batch 1.

| Cell | Model | Task | Machines |
|---|---|---|---:|
| s03-sst2, s03-trec, s03-subj | SmolLM2-360M-Instruct | each | 1 each |
| q05-trec, q05-subj | Qwen2.5-0.5B-Instruct | each | 1 each |
| q15-trec, q15-subj | Qwen2.5-1.5B-Instruct | each | 2 each |
| s17-sst2 | SmolLM2-1.7B-Instruct | SST-2 | 2 |

**Stopping.** Each machine takes queries in a fixed order until 22:24 UTC on 26 December 2026. The clock, not the
results, sets the counts. Every completed query is analyzed. No results are analyzed before that time.

**Amendments, before any result was looked at.** At 21:38 UTC five of the ten extra machines had been refused by the
account's session limit, and a two-phase plan for six machines was recorded. The five running machines kept their original
job, so that plan was replaced at 21:41 UTC by the following. The analysis is unchanged.

| Machine | Job |
|---|---|
| 1 to 4 | s03-sst2, s03-trec, s03-subj, q05-trec, each until 22:24 |
| 5 | q15-trec shard 0/2 until 22:24 |
| 6 | q05-subj until 21:58, then s17-sst2 until 22:30 |

Cell q15-subj is dropped, which leaves seven cells. The larger models get fewer queries than planned.

**Primary.** Two tests, pooled over cells with equal weight: the mean over cells of log(V_PARITY / V_other), for
other = Recursive and other = HALF. Intervals resample queries within each cell, 10,000 draws, 97.5% each. A schedule is
better if the interval excludes zero. These are statements about these eight cells, not about all models and tasks.

**Secondary, 95% intervals, no multiplicity correction.**
1. The same two comparisons in each cell, and against four random orders and two reversal pairs.
2. Rank of the three schedules among the 35, by the mean over cells of log V relative to the average of the 35.
3. Leave one cell out: pick the schedule with the lowest mean log relative V on the other seven cells and compare it with
   PARITY and Recursive on the held-out cell. This tests whether a better fixed schedule transfers.
4. Mean normalized energy of each of the fifteen contrasts.
5. Accuracy of each schedule, averaged over its four cosets.
