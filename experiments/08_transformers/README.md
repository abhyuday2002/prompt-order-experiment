# Transformer stress test for Beyond Reversal

This is a new CPU experiment for an existing research draft. It measures sensitivity to the order of exchangeable demonstrations. It does not train a generative language model or compare throughput against a GPU. Run commands in an extracted working copy. The scripts that generate results replace files in that copy.

## Reproduction

Python 3.12.16 on Linux was used. No downloads, API keys or GPU are needed once the scientific Python dependencies in requirements.txt are installed. NumPy is the training engine. Use one BLAS thread per worker.

    export OPENBLAS_NUM_THREADS=1
    export OMP_NUM_THREADS=1
    python verify.py
    python analyze.py
    python interstats.py

To rerun inference from the supplied checkpoints, then regenerate the summaries, run

    python evaluate.py
    python split_eval.py
    python control.py
    python intervene.py split causal bias
    python analyze.py
    python interstats.py

To also retrain the models, run the following before inference. Both run finite differences and query isolation tests. The small model uses a step of 1e-6 in the finite difference check. The large model uses 1e-8 after a discrepancy at 1e-6 in a network with ReLUs. The tolerances are the same. Random number streams and kernels can differ across machines.

    python transformer.py --train
    python split.py --train

To repeat memory and timing measurements, run the commands below. The second is the single longest forward pass. Each measurement uses a fresh process and a single forward call. Timing includes attention masks and excludes loading. Peak Linux process RSS includes interpreter, weights and input. Local contention affects elapsed time. Run this separately from other jobs for throughput studies.

    python bench.py
    python longest.py

## Data and design

The earlier Beyond Reversal experiment provided projections.npz, catalogs.json, features.py and orders.py. The projections contain 8,075 aligned translation groups with eight languages per group. They are 96-dimensional, centered and normalized SVD projections of character 2–4 gram TF-IDF features. Features use GIMP and GTK properties for fitting. Test applications are Inkscape, GLib, Thunar and KIO. Locale indices are de, es, fr, it, nl, pl, pt_BR and sv. Tests reuse applications studied in the prior draft. They are held out from training here. There is no claim of an untouched benchmark. Normalized messages and keys are deduplicated across groups. Repeated episodes can reuse groups. A given episode uses disjoint source groups for demonstrations and queries.

Each episode assigns the eight languages to eight output indices under a uniform random permutation. Each support set contains an equal number of messages in each language. The query has no label input. Multiple queries are isolated by attention masks and share the support computation. Each query occupies the same logical position after support. Features are multiplied by 4, label and query indicators by 2. Cross-entropy on the query tokens trains all Transformer weights. No fixed query position identifies its answer. Both families use pre-normalization, ReLU, residual connections and Adam. Checkpoint JSON includes step losses, training accuracy, wall time and peak worker RSS.

- transformer.py trains five seeds each of an invariant model with bidirectional support attention, a causal model with no positional encoding and a causal model with per-head distance penalties. There are three layers, width 64, four heads and feed-forward width 128. A feature and its label share one record. All three modes have matched random streams. Each run trains on 1,800 batches of 16 episodes, with 24 examples and eight queries per episode.
- split.py trains five causal models with six layers, width 128, eight heads and feed-forward width 512. Two heads prefer a distance of one and two have no distance bias. Each training example is a feature token followed by a label token, always reordered as a pair. Each run uses 1,600 batches of eight episodes, with 16 examples and eight queries per episode. Size, features per token, training schedule and bias change together. This comparison cannot isolate parameter count.
- control.py preserves label counts but randomly permutes the labels among demonstrations. Test sets are fresh draws. The same queries and orders are used within a pair. This control tests dependence on the demonstration correspondence.
- bench.py computes exact causal attention in row blocks of 128 positions, skipping columns beyond the last row in a block. The largest attention array is proportional to the block height times context length. Arithmetic still grows quadratically with context length. longest.py reserves one entire Inkscape group for eight queries and uses the other 1,551 groups as examples.

## Order statistics

Start from a uniform base order of complete examples. The three switches exchange halves, exchange quarters within halves and reverse each quarter. Their bit values are 1, 2 and 4. The full cube contains eight orders. HALF uses 0, 1, 6 and 7. PARITY uses 0, 3, 5 and 6. Compare logits averaged over each schedule. Each order is marginally uniform. The two schedules share two orders. iid4 averages four independent orders. pairs uses two independent reversal pairs. one and reverse use one and two passes. Masks 1 to 5 complete the seven nontrivial sign contrasts, with HALF as mask 6 and PARITY as mask 7.

The main results use two independent base draws per episode, 12 forward evaluations per draw including independent comparators. A model's centered scores are the logits minus the mean across classes. Order variance is estimated as half the squared Euclidean distance between two independent centered score estimates. Disagreement is the fraction of queries with different predicted classes on the two repeats. Accuracy averages both repeats. Only score variance has a direct statistical guarantee from the contrast identity. Absolute logits have arbitrary scale across models.

results/ has one file per checkpoint. Each row summarizes 16 queries for one method and support set. An episode is indexed by model, seed, domain, length and episode. The small models have 32 sets per domain, seed and length. Split has 16. These yield 9,280 model-episodes, 148,480 query cases and 3,563,520 query-order scores. They are correlated, especially across methods and matched seeds. The sample size for intervals is five paired seed summaries. Do not count every score as an independent observation.

seeds.csv and averages.csv aggregate the main results. effects.csv reports the mean over five within-seed relative variance reductions, 100 times one minus PARITY divided by the baseline, and accuracy gains and disagreement reductions in percentage points. The intervals are descriptive, two-sided Student t intervals with four degrees of freedom. Seeds vary weights and draws together. Intervals do not quantify new-domain uncertainty. Comparisons are exploratory with no multiple-testing correction. The invariant control is excluded from ratios. Do not divide by numerical noise.

## Follow-up tests

intervene.py changes only the scale of the distance bias at inference for each frozen small causal checkpoint. At zero both models are causal without a distance penalty. At one the standard bias is applied. The same new draws and orders are used at every multiplier and in both families. Out-of-training settings can cause distribution shift. The separate split extension uses 512 examples, three support sets per app and seed, 32 isolated queries per set and two full eight-order cubes. It uses the tiled implementation at the trained bias. It has no independent-order comparator.

intervention/ holds episode results. For HALF and PARITY the full cube partitions into the schedule and its complement. Conditional on a uniform orbit, either has equal probability. The mean of the two schedule means equals the cube mean, and the two squared deviations are equal. Hence total variance equals variance of the cube mean across orbits plus the expected squared distance of a schedule mean from its cube mean. This is the law of total variance applied to centered logits. We estimate the first term by half the squared difference of the two cube means, the second by averaging two squared deviations. This removes sign noise from the contrast without changing the estimand. interstats.py reports this second estimator as total and retains the original two-repeat estimator as direct. Conclusions about the intervention use total. The analogous energy field in results/ for iid4 or pairs has no such interpretation.

## Spanish GPT pilot

prompts.py rebuilds the eight prompt bodies from the exact local catalogs identified by hash, using random seed 3317. The four source labels in order are W for Inkscape, Z for GLib, X for Thunar and Q for KIO. The task was to assign each query to one of four unnamed software sources from Spanish demonstrations, returning only the 32 ordered labels. Eight fresh gpt-6-luna agents at low reasoning effort each read one prompt body and classified the same query batch once. gpt.txt stores outputs in cube order and truth.txt stores gold labels. analyze.py generates pilot.csv using uniform random tie breaking in expectation. There are no logits, controlled decoding seeds or repeated same-order measurements. The model responses are archived observations, not deterministic executions. The pilot is a different task and cannot isolate an order effect. The prompt bodies are omitted to avoid distributing original catalog messages.

## Attribution and boundaries

Catalog translations belong to the respective project contributors. Catalog IDs and hashes appear in catalogs.json. Optional feature regeneration via features.py overwrites projections and metadata and requires the exact GNU gettext files. The supplied numerical arrays are sufficient for downstream replication. Check upstream rights before public distribution of derived data. Original projects include https://www.gimp.org/ , https://www.gtk.org/ , https://inkscape.org/ , https://docs.gtk.org/glib/ , https://docs.xfce.org/xfce/thunar/start and https://invent.kde.org/frameworks/kio .

AI-assisted exploratory research. Review code, protocols and attribution before submission. This package contains no external pretrained checkpoint. Its measured CPU timings should not be used as GPU throughput estimates.

## Repeated-order replication

Initial paired results depended in precision on the variance estimator. We therefore ran a post-hoc replication using 32 independent base orders per set at bias multipliers zero and one. We reused the ten frozen small causal checkpoints, held everything else fixed within a pair and drew 16 new sets per app and seed. Each has 128 supports and 16 queries. The same 32 cubes are used for both schedules, both weight families and both settings. repeat.py uses the ordinary sample variance with divisor 31 across averaged centered logits, summed across classes and averaged over queries. Disagreement averages all distinct pairs of draws. interaction_pp is the within-seed reduction with the penalty off minus the reduction with it on. Positive values mean PARITY has a larger relative advantage when the penalty is off. No new training seeds or new applications were introduced.

    python repeat.py
    python repeat.py --run

The first command recomputes summaries from repeat/ and the second reruns inference. The repeated-order study adds 5,242,880 correlated query-order evaluations. It is separate from the main study and from the follow-up using two base draws.
