# Research handoff

26 December 2026

> **Update, later on 26 December 2026.** The pretrained test recommended below has been run. Sections 1 to 10 describe the
> project before it. Current state:
>
> - [Study 09](experiments/09_qwen_order), Qwen2.5 on SST-2: PARITY had 39.1% less score variance than HALF at 0.5B and
>   9.6% at 1.5B (borderline) with 8 examples. The supplied A/B prompt left the 0.5B model at chance, so the study uses word labels.
> - [Study 10](experiments/10_schedule_landscape), two model families and three tasks with 16 examples: PARITY, HALF and
>   Recursive tied on average and beat four random orders by about 29%. PARITY against HALF ranged from 37.5% less
>   variance to more than twice as much, depending on the model and task.
> - The supported claim is that the contrast identity shows which orders cancel noise and that the best schedule depends
>   on the model and task. PARITY is not the best schedule in general, and neither study shows an accuracy gain over HALF.
>
> **To do**
>
> 1. Paper draft: not updated. It needs both studies, the narrower claim, and related work on
>    [Batch-ICL](https://arxiv.org/abs/2401.06469), [permutation self-consistency](https://arxiv.org/abs/2310.07712) and
>    [PCFJudge](https://arxiv.org/abs/2603.20562).
> 2. Test two exploratory leads on fresh data: picking a schedule from about 20 calibration queries, and predicting when
>    HALF wins from how much of the order effect flips sign under reversal.
> 3. Complete the thin cells of study 10, listed in its README, and add larger models.

## Start here

**Research question.** When a model reads the same labeled examples in different orders, how should we spend four forward passes to estimate its average scores? How does the way the model represents position affect the answer?

**Current answer.** Our four-order schedule, PARITY, helped most in overloaded delta-rule memory. On 128-fact recall it reduced score variance by 31.66% and raised accuracy by 0.956 percentage points against a strong four-pass alternative, HALF. In a controlled experiment on small causal Transformers, the variance advantage fell from about 9.3% to 1.3–1.6% when a distance penalty was enabled. Accuracy changed very little. A larger Transformer gave inconclusive results. The next high-value test is a frozen pretrained language model on real tokenized prompts.

This handoff reconstructs the research conversation and decisions from the saved work. It is a summary, not a verbatim chat export. The papers are exploratory AI-assisted drafts. The most recent Transformer results have their own supplement and have yet to be integrated into the ACL-style draft.

- Read the [ACL-style draft](papers/Beyond_Reversal.pdf) for the method, proofs and original experiments.
- Read the [Transformer supplement](papers/Transformer_Stress_Test.pdf) for the latest experiments. The 32-repeat analysis on page 2 is the best estimate of the effect of toggling the distance penalty.
- Open [replication.csv](archive/Additional/Tables/replication.csv) to inspect that result seed by seed. Look at the two rows named **interaction_pp**.
- For a new machine, follow the [setup guide](README.md#quick-start). To give another assistant the project, send this repository with [the continuation prompt](RESUME_PROMPT.txt).

## What changed over the conversation

### 1. From a needle test to a controlled swap

We started by asking what research was feasible on CPU. The initial ideas were attention versus state-space models and needle-in-a-haystack retrieval across increasing context lengths. The goal was a result worth sharing, ideally a paper, with an emphasis on original experiments. A generic comparison would mix up many causes of failure. We narrowed the question to a change with a known correct answer. Keep the same target, query and distractors. Change only the order in which the distractors arrive.

We worked with associative memory and a diagonal recurrence. No full Mamba/S6 training run or head-to-head pretrained long-context benchmark was completed. Early lengths count key–value writes. Later lengths count demonstration records or feature positions.

**First pilot.** An untrained memory had 64 key dimensions and 16 output classes. Each write added the outer product of a key and its residual prediction error. Two distractor keys were individually orthogonal to the query. A third key between them could still pass information from a distractor into the queried direction. We varied that bridge and checked an exact expression for the score difference. At length 128 the disconnected, random and aligned cases produced 0, 252 and 998 changed decisions respectively, each out of 5,000 matched pairs. The first table was regenerated during packaging in [replayed_retrieval_swap.csv](archive/Additional/Tables/replayed_retrieval_swap.csv).

**Multi-hop check.** Ten seeds supplied 2,000 pairs per condition and background count. With 20 background writes, connected paths of one through four hops changed 2,019, 1,004, 448 and 227 answers out of 20,000 each. Both cut-path controls changed zero. Each added designed link multiplied the analytic score difference by −0.48. Background counts matched across hops, total lengths differed. The early effect was deliberately constructed, so its size is specific to that geometry. Rerunning the original follow-up reproduced the archived CSV byte for byte.

### 2. Training small memories and identifying a measurement trap

The next study trained five delta and five diagonal memories on 10-record sequences. Each used a 24 × 8 state, 64 unique key IDs to sample from, eight random labels, a uniformly selected query and no position features. Training used 1,200 Adam steps with 128 fresh sequences per step. The memories had different parameter counts. Each test condition used 12,000 examples per seed.

At length 32, swapping two random non-targets changed 4.70% of delta predictions and 0.25% of diagonal predictions. Selecting the two non-targets least similar to the query still changed 2.46% of delta predictions. A confidence-only predictor of correct-to-wrong changes attained AUROC 0.941 on random delta swaps at this length. Adding position, direct similarity and geometry features raised it to 0.957. The added features do not isolate indirect paths. Some easy conditions had too few failures to score. See **experiments/02_retrieval/metrics.csv**.

We tried routing low-margin examples to three extra shuffles. Reusing the same auxiliary permutations across two orientations could make them agree mechanically. Drawing them independently introduced a different problem, since the answer could now change on an identical input. We measured rerun noise explicitly. In **experiments/03_controls/control.csv**, for random swaps at length 32, routing about 10.3% of cases improved accuracy from 82.24% to 86.78%. Raw disagreement was 5.12%, of which 2.03 points were same-input rerun noise. The adjusted difference was 3.09 points. This estimates half the squared distance between prediction distributions. It is not a per-item probability of a causal flip.

### 3. How to spend a limited number of passes

We compared single orders, reversal, random replays and confidence-gated replay. In the separate **experiments/04_inference/means.csv** experiment at length 32, random non-target swaps and delta memory, the one-pass, two-pass reversal and four-pass random strategies reached 82.40%, 96.54% and 92.93% accuracy. The four-pass random strategy had 8.57% raw disagreement and 8.54% rerun noise. Rankings depended on which quantity we cared about. We shifted toward a precise target, the mean score over all permutations of the same set.

### 4. First report and the HALF baseline

[Four passes through a set](papers/Four_Passes.pdf) compared two independent reversal pairs with one pair plus a half-length rotation and its reverse. We called the latter HALF. At 128 facts on five larger delta memories, the independent pairs reached 83.07% accuracy and HALF reached 84.91%. The paired improvement was 1.846 percentage points, variance fell 30.12% and disagreement fell 4.74 points. This was an earlier evaluation draw. Later tables use fresh draws and can show slightly different numbers for the same method.

The larger delta memories used 48-dimensional keys, 128 IDs and 16 labels. Additional checks covered half-turn offsets, random unit keys, different write gains, noisy queries and the scikit-learn handwritten digits data. HALF reduced variance across the four digit settings, while nearest neighbor was more accurate. Among designs formed from two reversal pairs, the half turn minimizes a combinatorial proxy involving triples that retain their middle item. That does not guarantee optimal prediction variance.

### 5. Beyond Reversal and PARITY

The key observation was that reversal balances every pair while leaving the middle member of every triple unchanged. We asked whether four carefully coupled passes could preserve pair balance and vary more triples.

Draw a **uniform random base order** of complete examples, keeping each label attached. Divide it into four equal quarters. Switch A exchanges halves, B swaps quarters inside each half, and C reverses the contents of each quarter. Reset the model for each pass, keep the same query and average the class scores before taking the largest.

| Schedule | Settings written as ABC | What it uses |
|---|---|---|
| HALF | 000, 111, 100, 011 | Base order, reverse, half turn, reversed half turn |
| PARITY | 000, 011, 101, 110 | All settings with an even number of active switches |
| ORBIT8 | All eight | Shared diagnostic and higher-cost comparison |

**Implementation detail.** In the main code the switch weights are A=1, B=2 and C=4. HALF therefore uses indices {0,1,6,7}. The pretrained pilot numbers A=4, B=2 and C=1 and uses {0,4,3,7}. These are the same transformations. PARITY uses {0,3,5,6} in both conventions. Compare actual permutations when porting. In the original tables, block4 means PARITY and half4 means HALF.

With 128 records, PARITY fixes the middle item in 19,840 triples versus 83,328 under HALF, out of 341,376. Neither schedule samples all six orders of a triple. Every constituent order is marginally uniform, so both schedules estimate the same permutation-mean score without bias.

**Exact result.** For a fixed query let F(s) be its class-centered score on setting s. For mask u, take the signed mean of the eight F values, giving a plus sign when u and s overlap on an even number of bits and a minus sign otherwise. The variance of the four passes selected by that mask is the variance of the full eight-order mean plus the expected squared norm of the signed mean. Symmetry cancels the cross term. HALF retains the BC interaction and PARITY retains ABC. PARITY wins exactly when ABC has lower expected squared norm. This identity works for a fixed deterministic scorer.

**Model-specific result.** For a single delta recurrence with fixed item-local gates, a fixed query, linear readout and write scale t, PARITY agrees with the eight-order mean through degree three in t. HALF agrees through degree two. The excess variance over the full orbit scales as O(t⁸) versus O(t⁶) near zero. This argument does not extend automatically to contextual Transformer layers. An eight-key counterexample enumerated all 40,320 orders. At gate 1 the variances were 0.02229 for HALF and 0.02354 for PARITY. At gate 0.5 the order of the two methods reversed.

### 6. Results in the ACL-style draft

| Task | HALF accuracy | PARITY accuracy | Relative variance reduction |
|---|---:|---:|---:|
| 128-fact delta recall | 85.25% | 86.21% | 31.66% |
| Eight-way language ID | 95.79% | 95.81% | 13.72% |
| Software source ID, gate 0.5 | 41.39% | 41.39% | 28.27% |
| Software source ID, gate 1 | 40.73% | 40.83% | 19.18% |

The recall result used 5,000 fresh sets per seed. Disagreement dropped from 12.68% to 10.12%. The accuracy gain was 0.956 points with a paired 95% interval of 0.625 to 1.287. At 64 records the larger model was already above 99.6% for both methods. A diagonal control showed little benefit. In the language experiment, the gain was only 0.0146 points, with an interval from −0.0071 to 0.0364. The centroid baseline scored 96.07%. A source-ID ridge classifier reached 41.42%. A dictionary solves unique-key lookup exactly given unrestricted storage.

The text pool contained 8,075 aligned groups, 64,600 strings in German, Spanish, French, Italian, Dutch, Polish, Brazilian Portuguese and Swedish. GIMP and GTK properties provided the training text for character 2–4 gram TF-IDF and 96-dimensional SVD. Inkscape, GLib, Thunar and KIO provided held-out applications. Five models for language ID were episodic classifiers learning a 96-to-32 projection and a scalar write gate. Language ID used 64 supports and 256 queries per episode. Source ID predicted application within language using the same pool. These tasks share data. The feature arrays and catalog hashes are included.

We also checked all seven masks, noisy queries, independent high-pass references and budgets up to 32. The estimated BC and ABC energies were 0.01386 and 0.00556 on fresh recall problems. Their difference of 0.00830 closely matched the observed variance gap of 0.00822. On 600 text episodes a fixed sort disagreed with a 256-pass reference 3.73% of the time, versus 0.64% for randomized HALF and 0.57% for randomized PARITY. A repeatable answer can still be a poor approximation to the desired average. Repeating small groups worked well in the tested higher-budget settings.

### 7. Two small GPT pilots

- **Synthetic banking requests.** Ten fresh GPT-6-luna agent calls classified the same 16 messages after eight demonstrations. The first eight orders produced some disagreement on queries 9, 11 and 13. A repeated 000 order changed no answers. A repeated 111 changed answers 11 and 13. HALF and PARITY gave the same majority answers. There were no gold labels. Order_Pilot includes the prompts in code and the observed responses.
- **Spanish software messages.** Eight further GPT-6-luna calls each classified 32 queries jointly after 16 labeled examples. Individual runs got 20–26 correct and 11 queries had some disagreement. HALF got 25 correct. PARITY had three ties and 24.5 expected correct under uniform tie breaking. The labels were W for Inkscape, Z for GLib, X for Thunar and Q for KIO. The eight saved input bodies are in **archive/Additional/Spanish_pilot**. Answers and gold labels are in the Transformer archive as **gpt.txt** and **truth.txt**.

These 416 individual label outputs came from 18 batched agent calls. They are correlated and subject to run-to-run variability. They do not provide model logits or a controlled causal estimate of ordering effects. The separate pretrained-model runner has only passed offline checks.

### 8. Training and testing Transformers on CPU

The final research push tested whether the phenomenon extended beyond a small recurrent memory. We used the projected text features, randomly reassigned language labels in each episode, kept evaluation sources outside training, and masked queries from each other. Each query could read the support and itself. We implemented gradients in NumPy and checked them numerically, including a smaller finite-difference step for the large ReLU network. The independent variable in the intervention below is the attention distance penalty.

| Family | Checkpoints | Model and training setup |
|---|---:|---|
| Invariant, causal, causal with bias | 5 each | 105,536 parameters, 3 layers, width 64, 4 heads, one position per record. Each run used 1,800 batches of 16 episodes with 24 supports and 8 queries. |
| Separate feature and label positions | 5 | 1,194,112 parameters, 6 layers, width 128, 8 heads. Each run used 1,600 batches of 8 episodes with 16 supports and 8 queries. |

The 20 new models account for 496,000 training episodes with reuse. They are classifiers on projected features. The larger family also changes token layout, training schedule and bias. Size alone cannot explain a cross-family difference.

**Initial comparison at 128 examples.** Positive numbers mean lower PARITY variance. Each effect averages the five per-seed relative changes. The first row uses a causal mask without a distance penalty.

| Model | vs. 4 random orders | vs. HALF, 95% interval | PARITY accuracy |
|---|---:|---:|---:|
| Causal, no penalty | 77.3% | 11.7% [4.5, 19.0] | 96.21% |
| Causal, distance penalty | 57.8% | 1.2% [−5.8, 8.2] | 96.16% |
| Separate labels | 20.6% | −3.7% [−18.1, 10.7] | 94.87% |
| Invariant | Undefined | Undefined | 96.33% |

The invariant model showed only numerical noise. On a separate single-order check at 128 examples, the larger model went from 93.55% with intact labels to 12.64% after reassigning labels among demonstrations while preserving counts. Chance was 12.5%. The model used the demonstration mapping. At 512 supports the larger model scored 94.43% under PARITY and 94.58% under HALF. With only 12 sets per seed, neither the direct variance comparison nor the cube decomposition distinguished them clearly.

**Why more than one number appears in the chat.** The early roughly 9% figure for the no-penalty model was a ratio of means. The main table gives 11.74% as a mean of within-seed ratios. A later 9.29% is from a separate direct replication with 32 starting orders. The three estimates are different summaries or draws. Use the last one for the matched bias intervention.

### 9. Holding the model fixed and changing the distance penalty

We took ten small causal checkpoints and tested distance multipliers 0, 1/16, 1/4, 1 and 4 with identical support, query and order draws within a pair. Multipliers 0 and 1 mean no penalty and the standard penalty. The initial two-draw estimates differed in precision when we used the direct variance estimator versus the eight-order identity. We therefore ran a post-hoc replication on 64 fresh sets per seed with 128 supports, 16 queries and **32 independent starting orders per set** at 0 and 1. For each schedule, we calculated ordinary sample variance of its averaged centered logits over the 32 starts and summed across classes.

| Training family | Penalty off | Penalty on | Paired decrease in advantage, points [95% interval] |
|---|---:|---:|---:|
| Trained without penalty | 9.29% | 1.61% | 7.68 [3.29, 12.08] |
| Trained with penalty | 9.27% | 1.28% | 7.99 [7.25, 8.72] |

All ten checkpoints showed a smaller relative variance advantage with the penalty enabled. In these four cells, the absolute mean accuracy gap between HALF and PARITY never exceeded 0.021 percentage points. The central observation concerns **score stability**. Toggling a bias can induce distribution shift. The same checkpoints and applications were reused, so the replication tests fresh draws rather than broad model transfer.

### 10. Compute and memory

The runtime exposed nine logical CPUs, an Intel Xeon Platinum 8573C identifier and roughly 9.7 GiB of RAM. Training used at most five worker processes with one BLAS thread each. The original logs show roughly 66 seconds for the 15 small models and 151 seconds for the five larger models. These are environment-specific wall times. No external GPU, paid model API or pretrained weights were used in these CPU runs.

We implemented exact tiled causal attention in blocks of 128 rows. The largest attention array grows linearly in length for fixed tile height. Arithmetic still grows quadratically. All 48 checked predictions matched dense inference through 2,056 positions, with maximum absolute logit difference about 0.0000043.

| Positions | Dense peak RSS | Tiled peak RSS | Tiled forward time |
|---:|---:|---:|---:|
| 1,032 | 211 MiB | 55 MiB | 0.32 s |
| 2,056 | 723 MiB | 75 MiB | 1.01 s |
| 4,104 | Untested | 116 MiB | 3.55 s |
| 8,200 | Untested | 225 MiB | 12.14 s |
| 24,824 | Untested | 494 MiB | 163.74 s |

The final run used 12,408 demonstrations in two positions each and eight isolated queries. It measured capacity once. It did not establish retrieval accuracy at 24,824 natural-language tokens. Each measurement used a fresh process. RSS includes the interpreter, model and input, while forward time excludes loading. Other jobs overlapped some runs.

**Accounting.** The main study scored 3,563,520 query-order combinations. The small-model multiplier sweep added 1,638,400, the 512-support extension added 30,720 and the 32-repeat replication added 5,242,880. The resulting 10,475,520 count excludes controls and timing benchmarks. Many scores share queries, records, orders or weights. For paired model intervals the statistical unit was a seed summary, five per family. The source-ID summary used languages. Intervals are exploratory, with no multiple-testing correction.

## How to read the measurements

- **Accuracy** measures correct answers. Average real-valued scores before argmax. A percentage-point change is an absolute difference in accuracy percentages.
- **Disagreement** measures whether the predicted class changes between independently randomized repeats of the same input. The early targeted swap test used a different perturbation and is labeled separately.
- **Centered score variance** measures the distance from the all-order average after subtracting each score vector’s mean across classes. With independent repeats Z and Z′, half the squared Euclidean distance between them estimates this variance. Absolute score scales can differ between models.
- **Relative reduction** is 100 × (1 − variance of PARITY / variance of baseline), calculated within each seed and then averaged for the main comparisons. Avoid ratios if the denominator is approximately zero.
- **Applicability** requires exchangeable examples, a resettable model, replay and a label that is unchanged by order. Preserve complete records. Do not reorder chronology, dialogue turns or overwrite sequences.

## What the paper can claim

The strongest case combines a precise variance identity, a cancellation argument for delta memory, a counterexample and controlled experiments that expose limits. The position-bias effect is a promising follow-up. A paper claiming general accuracy improvements for LLMs would overreach. The original novelty goal remains open. A focused workshop or methods submission is plausible after independent review, prior-work verification and additional external validation.

The literature discussion moved from generic long-context evaluation to demonstration ordering, permutation averaging, antithetic sampling, order-of-addition designs, fractional factorial designs and delta updates. The classical design and reversal are established ideas. The proposed research contribution concerns the nested order construction, surviving interaction, delta-specific cancellation and conditions under which the empirical advantage shrinks. [Source links](REFERENCES.md) preserve the references from both manuscripts. No new bibliographic verification was performed in this packaging step.

## Running elsewhere

See the [setup guide](README.md#quick-start) and [file index](FILE_INDEX.csv).

## Where to resume

**Recommended next test at the time of writing, since run as study 09.** Use **experiments/07_order_pilot/start.ipynb** or the commands below in a separate environment with compatible PyTorch installed. The model run needs network access or cached data and weights. The pilot defaults to Qwen/Qwen2.5-0.5B-Instruct on SST-2. Its self-test checks the ordering and metric code only. No live download or device-specific behavior was verified here.

~~~bash
cd experiments/07_order_pilot
python -m pip install numpy datasets 'transformers>=4.45,<5'
python study.py
python study.py --run --queries 2 --batch 2 --out smoke
python study.py --run --queries 32 --shots 8 --repeats 4 --out small
~~~

One query, four random starts and eight orders use 32 prompts. The small run uses 1,024. A 200-query run with eight starts uses 12,800 before extra controls. Each run saves configuration, logits, order indices and labels. Keep each configuration in its own output folder. Preserve the completed folder for resuming. Measure peak device memory, throughput and actual token lengths before deciding what hardware to rent.

1. Check single-token labels at the actual prompt boundary and compare batch size one with batched inference. Confirm repeated same-order logits are stable. Inspect prompt formatting and truncation.
2. Before scaling, counterbalance the A/B label mapping and add independent four-shuffle and reversal-pair controls. The supplied starter currently uses a fixed mapping and compares HALF, PARITY and all eight orders.
3. Repeat on fresh support sets, other tasks and a second checkpoint family. Plan the primary test, uncertainty unit and stopping rule before reading results. A high-pass reference on a subset can test approximation error.
4. Keep the transfer question separate from the mechanism question. Running a frozen pretrained model evaluates transfer. A controlled distance-bias intervention requires a model where that change has a clear implementation and interpretation.
5. A null result against HALF is useful. Report score variance, prediction stability, accuracy and compute together. Recheck the proofs, novelty, dataset rights and AI assistance disclosures before any public release.

