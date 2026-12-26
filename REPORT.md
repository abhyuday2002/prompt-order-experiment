# Full report

Every study, result and caveat. For the short version, see the [README](README.md). For the code, see the [guide to the studies](experiments/README.md).

**Question.** When a model reads the same labeled examples in different orders, how should four passes be spent to estimate its average score?

**Answer so far.** Use a planned schedule instead of random shuffles, but don't expect one plan to be best everywhere.

| Setting | PARITY against HALF, relative variance reduction |
|---|---|
| Memory model, 128 facts | 31.7%, with 0.96 points higher accuracy |
| Small Transformers trained from scratch | About 9.3%, falling to 1.3-1.6% with an attention distance penalty |
| Pretrained Qwen2.5 on SST-2, 8 examples | 39.1% at 0.5B, a borderline 9.6% at 1.5B |
| Four pretrained models, three tasks, 16 examples | No difference on average, large differences in both directions |

Studies 01 to 08 are exploratory. Studies 09 and 10 had their main tests fixed before the data was collected.

**Contents:** [how the project developed](#how-the-project-developed) · [how to read the measurements](#how-to-read-the-measurements) · [what the evidence supports](#what-the-evidence-supports) · [limits](#limits) · [what's next](#whats-next)

## How the project developed

### 1. From a needle test to a controlled swap

The first idea was to compare attention with state-space models on needle-in-a-haystack retrieval, using only a CPU. A generic comparison would mix up many causes of failure, so we narrowed the question to a change with a known correct answer. Keep the same target, query and distractors. Change only the order in which the distractors arrive.

We worked with associative memory and a diagonal recurrence. No full Mamba/S6 training run or head-to-head pretrained long-context benchmark was completed. Early lengths count key–value writes. Later lengths count demonstration records or feature positions.

**First pilot.** An untrained memory had 64 key dimensions and 16 output classes. Each write added the outer product of a key and its residual prediction error. Two distractor keys were individually orthogonal to the query. A third key between them could still pass information from a distractor into the queried direction. We varied that bridge and checked an exact expression for the score difference. At length 128 the disconnected, random and aligned cases produced 0, 252 and 998 changed decisions respectively, each out of 5,000 matched pairs. See [retrieval_swap_results.csv](experiments/01_swaps/retrieval_swap_results.csv).

**Multi-hop check.** Ten seeds supplied 2,000 pairs per condition and background count. With 20 background writes, connected paths of one through four hops changed 2,019, 1,004, 448 and 227 answers out of 20,000 each. Both cut-path controls changed zero. Each added designed link multiplied the analytic score difference by −0.48. Background counts matched across hops, total lengths differed. The early effect was deliberately constructed, so its size is specific to that geometry.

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

### 6. PARITY against HALF on memories and text features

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

- **Synthetic banking requests** ([study 07](experiments/07_order_pilot)). Ten fresh GPT-6-luna calls classified the same 16 messages after eight demonstrations. The first eight orders produced some disagreement on queries 9, 11 and 13. A repeated 000 order changed no answers. A repeated 111 changed answers 11 and 13. HALF and PARITY gave the same majority answers. There were no gold labels.
- **Spanish software messages.** Eight further GPT-6-luna calls each classified 32 queries jointly after 16 labeled examples. Individual runs got 20–26 correct and 11 queries had some disagreement. HALF got 25 correct. PARITY had three ties and 24.5 expected correct under uniform tie breaking. The labels were W for Inkscape, Z for GLib, X for Thunar and Q for KIO. Answers and gold labels are in **experiments/08_transformers** as **gpt.txt** and **truth.txt**. The prompts are left out because they contain the applications' own messages.

These 416 individual label outputs came from 18 batched calls. They are correlated and subject to run-to-run variability. They do not provide model logits or a controlled causal estimate of ordering effects.

### 8. Training and testing Transformers on CPU

The next step tested whether the phenomenon extended beyond a small recurrent memory. We used the projected text features, randomly reassigned language labels in each episode, kept evaluation sources outside training, and masked queries from each other. Each query could read the support and itself. We implemented gradients in NumPy and checked them numerically, including a smaller finite-difference step for the large ReLU network. The independent variable in the intervention below is the attention distance penalty.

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

**Three estimates of one effect.** The early roughly 9% figure for the no-penalty model was a ratio of means. The main table gives 11.74% as a mean of within-seed ratios. A later 9.29% is from a separate direct replication with 32 starting orders. The three estimates are different summaries or draws. Use the last one for the matched bias intervention.

### 9. Holding the model fixed and changing the distance penalty

We took ten small causal checkpoints and tested distance multipliers 0, 1/16, 1/4, 1 and 4 with identical support, query and order draws within a pair. Multipliers 0 and 1 mean no penalty and the standard penalty. The initial two-draw estimates differed in precision when we used the direct variance estimator versus the eight-order identity. We therefore ran a post-hoc replication on 64 fresh sets per seed with 128 supports, 16 queries and **32 independent starting orders per set** at 0 and 1. For each schedule, we calculated ordinary sample variance of its averaged centered logits over the 32 starts and summed across classes.

| Training family | Penalty off | Penalty on | Paired decrease in advantage, points [95% interval] |
|---|---:|---:|---:|
| Trained without penalty | 9.29% | 1.61% | 7.68 [3.29, 12.08] |
| Trained with penalty | 9.27% | 1.28% | 7.99 [7.25, 8.72] |

All ten checkpoints showed a smaller relative variance advantage with the penalty enabled. In these four cells, the absolute mean accuracy gap between HALF and PARITY never exceeded 0.021 percentage points. The central observation concerns **score stability**. Toggling a bias can induce distribution shift. The same checkpoints and applications were reused, so the replication tests fresh draws rather than broad model transfer.

### 10. Compute and memory for studies 01 to 08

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

### 11. First test on pretrained language models

[Study 09](experiments/09_qwen_order) used frozen Qwen2.5 models on SST-2 film reviews, scoring the next-token logits of the two label words. The question counts, main comparison and decision rule were [fixed first](experiments/09_qwen_order/PROTOCOL.md).

| Model and prompt | PARITY's variance reduction against HALF | Against four random orders |
|---|---:|---:|
| 0.5B, 8 examples, primary | 39.1% [32.2, 45.6] | 59.0% [55.6, 62.4] |
| 1.5B, 8 examples, primary | 9.6% [0.1, 18.2] | 43.2% [38.7, 47.4] |
| 0.5B, 16 examples, secondary | 27.9% [18.5, 36.6] | 31.3% [24.5, 37.8] |
| 1.5B, 16 examples, secondary | 18.6% [12.1, 24.7] | 22.9% [14.9, 30.2] |

Intervals are 97.5% for the two primary comparisons with HALF and 95% elsewhere. The 1.5B primary result is borderline: its lower limit dips just below zero for some bootstrap seeds. Accuracy did not improve over HALF, and at 1.5B with 8 examples it was 0.56 points lower [0.06, 1.06]. PARITY showed no advantage over Recursive, a third planned schedule that differs from it at 16 examples.

### 12. Wider test: 35 schedules, four models, three tasks

[Study 10](experiments/10_schedule_landscape) asked whether any schedule is best in general. At 16 examples, HALF, PARITY and Recursive all belong to one family of 35 schedules built from the same sixteen orders. Sixteen passes per shuffle therefore score all 35 exactly. The two main tests were [fixed first](experiments/10_schedule_landscape/PROTOCOL.md), with one change to the machine plan before any result was seen.

Over seven model and task combinations and 1,725 questions:

| Comparison | PARITY's variance reduction |
|---|---:|
| Against HALF, primary | -0.2% [-5.5, 5.1], 97.5% |
| Against Recursive, primary | -0.7% [-3.9, 2.4], 97.5% |
| Against two mirrored pairs | 9.5% [4.8, 14.4], 95% |
| Against four random orders | 28.9% [25.9, 32.0], 95% |

- **The average hides opposite results.** Against HALF, PARITY ranged from 37.5% less variance (SmolLM2 360M on SST-2) to 119% more (the same model on SUBJ).
- **No fixed schedule transferred better.** The best schedule on six combinations was 5.4% worse than PARITY on the seventh, on average [0.9, 10.2].
- **Accuracy.** PARITY was 3.22 points better than a single order [2.60, 3.83] and level with HALF, +0.03 [-0.25, 0.33].

Two leads came from looking at the data afterwards and need fresh tests. HALF did better where more of the order effect flips sign when the examples are reversed. And choosing a schedule from about 20 calibration questions gave 10.7% less variance than PARITY on average, though that gain came from one combination.

The data has gaps. Qwen2.5 0.5B on TREC has 28 questions because its machine stalled, Qwen2.5 1.5B on TREC covers two of the four question types, and Qwen2.5 1.5B on SUBJ was not run. Leaving out either or both TREC sets does not change the main conclusion.

## How to read the measurements

- **Accuracy** measures correct answers. Average real-valued scores before argmax. A percentage-point change is an absolute difference in accuracy percentages.
- **Disagreement** measures whether the predicted class changes between independently randomized repeats of the same input. The early targeted swap test used a different perturbation and is labeled separately.
- **Centered score variance** measures the distance from the all-order average after subtracting each score vector’s mean across classes. With independent repeats Z and Z′, half the squared Euclidean distance between them estimates this variance. Absolute score scales can differ between models.
- **Relative reduction** is 100 × (1 − variance of PARITY / variance of baseline), calculated within each seed and then averaged for the main comparisons. Avoid ratios if the denominator is approximately zero.
- **Applicability** requires exchangeable examples, a resettable model, replay and a label that is unchanged by order. Preserve complete records. Do not reorder chronology, dialogue turns or overwrite sequences.

## What the evidence supports

- An exact identity shows which order effects a four-pass schedule cancels and which one it leaves. It holds for any fixed deterministic scorer.
- Planned schedules had lower variance than four random orders on average, at the same cost, in both the small order-sensitive Transformers and the pretrained models.
- Which planned schedule is best depends on the model and task. PARITY is not the best in general.
- The benefit is steadier scores. PARITY did not improve accuracy over HALF in the pretrained models.

The classical design, reversal and averaging over orders are established ideas. What this project adds is the nested construction, the surviving-interaction view, the cancellation result for delta-rule memory, and measurements of when the advantage appears. [References](REFERENCES.md) lists the closest work.

## Limits

- **The wider test is uneven.** One combination has only 28 questions because its machine stalled, and another covers two of its four
  answer types. Leaving either out does not change the conclusion.
- **Seven combinations is few**, and one of them (SmolLM2 360M on SUBJ) drives HALF's side of the tie. Without it, PARITY is 12% better
  on average.
- **The models are small**, 360 million to 1.7 billion parameters. I have not tested larger ones.
- **The README's "first test" figure averages two very different results**, a 39% and a 10% advantage over HALF.
- **Accuracy was not measured for four random orders**, so I can't say that planning improves accuracy over random shuffles.
- **The ingredients are not new.** Mirrored orders and this kind of balanced design are established, and others average over
  example orders too. See [related work](REFERENCES.md).
- **Only use this when order carries no meaning.** Don't shuffle a conversation or a timeline.

## What's next

1. Update the [paper draft](papers/Beyond_Reversal.pdf) with studies 08 to 10 and the narrower claim. The [Transformer supplement](papers/Transformer_Stress_Test.pdf) covers study 08 separately, and [Four passes through a set](papers/Four_Passes.pdf) is the earlier report on HALF.
2. Test the two leads from section 12 on fresh data.
3. Fill the gaps in study 10 and add larger models.
