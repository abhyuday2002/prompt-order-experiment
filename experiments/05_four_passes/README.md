# Four passes through a set

A reproducible study of order variance in delta-rule memory. The task is to predict a label from a set. Every item order must have the same correct answer.

**Finding.** With 128 facts, two independent forward/reverse pairs reached 83.07% accuracy. Taking a single random order, its reverse, a half-length rotation and that rotation's reverse reached 84.91% at the same four-pass cost. Across five larger checkpoints the paired mean reduction in score variance was 30.12%. The scalar counterexample in exact.py demonstrates why this cannot be a universal guarantee.

## Quick start

Use Python 3.12 from the extracted directory. All inputs are included or bundled with scikit-learn.

    python -m pip install -r requirements.txt
    python four_pass.py
    python verify.py

The demo uses one example. verify.py enumerates small permutation designs, checks analytic cancellation to second order, tests all checkpoint shapes, validates optimized readouts on small checkpoints, and recomputes the main statistics from the shipped tables. The larger experiment itself compares its optimized implementation against the original recurrence.

## Run the experiments

These commands regenerate CSV files in place. Run in a copy to preserve the shipped outputs. Five CPU workers are used. A GPU is unnecessary.

    export OPENBLAS_NUM_THREADS=1
    export OMP_NUM_THREADS=1
    python design.py
    python digits.py
    python summarize.py
    python diagnostics.py
    python stress.py
    python exact.py
    python holdout.py
    python verify.py

To retrain in a clean copy run python model.py before design.py and replace python holdout.py with python holdout.py --train. This overwrites corresponding weights. All models train on 10 facts with 1200 Adam steps of 128 examples and tied normalized key/query vectors. Initial learning rate 0.012 with linear decay to 0.0012, class logits scaled by 10. Models are trained on unique uniformly sampled keys with independent uniform labels and a random stored key as query. Changing library versions or hardware can affect floating-point results.

## Experiment map

- model.py contains the state updates, manual gradients, directional finite-difference check and training loop. delta0–4 and diag0–4 use 24-dimensional keys, 64 IDs and eight classes. delta51–55 use 48-dimensional keys, 128 IDs and 16 classes.
- design.py uses a backward read-vector computation equivalent to a forward memory scan. learned.csv has 20 batches of 500 sets per seed, length and method. Two independent schedule draws per set share the true label. All policies reuse the same examples. The main grid has 400,000 generated sets including both architectures. Holdout data are separate.
- digits.py uses the scikit-learn 1,797-image subset of UCI Optical Recognition of Handwritten Digits. Each fold contains 100 balanced support episodes for each shot count. Inputs are centered on the training split and unit-normalized. No label fitting outside the support set. Accuracy averages both schedule draws. Ridge regularization is 1. The nearest-neighbor baseline retains the support examples. The same held-out queries recur within folds.
- summarize.py produces learned_seeds, learned_means, digit_folds, digit_means and effects. Effects use percentage points for accuracy and disagreement, percent reduction for variance. Student t intervals over five paired seeds are exploratory. No multiple-testing adjustment.
- diagnostics.py evaluates nine offsets for lengths 32 and 64. shifts.csv contains means over 5,000 sets per seed per length. collision is the proportion of triples with unchanged middle.
- stress.py uses independent random unit keys, eight labels, 48 writes and five fixed gains. Each seed reuses the same 3,000 examples across conditions. The noisy query has cosine 0.8 to the target. orth4 constructs two reversal pairs from ranks of centered orthogonalized Gaussian vectors, a comparison inspired by orthogonal permutation sampling. This is not a reproduction of another paper's implementation.
- holdout.py evaluates five freshly trained larger models, 5,000 sets per seed and length. holdout.csv contains seed means. The new setting was selected after the initial experiments and is a replication with fresh seeds, not a preregistered test.

## Method names and metrics

single uses one order. iid2 and iid4 use independent orders. rev2 averages an order and its reverse. pairs4 and pairs8 average two or four independent reversal pairs. half4 uses a pair and the reversal pair after swapping halves. half8 averages two independent half4 groups. cyclic4 uses quarter rotations without reversals. quarters8 adds reversals to these rotations. Each pass starts at zero. Average scores before taking argmax. The optimized benchmark reuses pass scores across methods. Pass counts describe standalone algorithms, not measured wall time.

CSV accuracy and disagree are fractions. Disagreement is top-label mismatch across two independent groups for the same input set. Variance is half the squared Euclidean distance between their class-centered score vectors, averaged across sets. It estimates the trace of the within-set score covariance, not error rate or variance across training seeds. Compare variance only within a model and condition.

## Scope and attribution

The retrieval benchmark isolates a fixed-size memory, and direct lookup solves it trivially with an external dictionary. This is not a pretrained LLM benchmark. Never reorder chronology-dependent updates such as overwrites. The method needs replayable inputs. The mathematical result concerns triple coverage among reversal-pair designs. It does not establish that prediction variance is always minimized or that reversal is novel.

See Four_Passes.pdf for the proof, full source links and limitations. Key precedents include Janossy pooling (Murphy et al.), permutation sampling (Mitchell et al.), Goodman’s triangle bound, and bidirectional memory. Image source: Alpaydin & Kaynak (1998), Optical Recognition of Handwritten Digits, UCI Machine Learning Repository, https://doi.org/10.24432/C50P49. No image files are redistributed. This is an AI-assisted exploratory project, not peer-reviewed research.
