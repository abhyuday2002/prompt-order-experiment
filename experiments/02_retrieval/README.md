# Synthetic retrieval under distractor swaps

Python 3.12, numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0. Run from the extracted directory.
 
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python model.py
    python evaluate.py
    python robustness.py

Ten .npy checkpoints are included so training may be skipped. CPU multiprocess scripts use five workers. Training checks a directional derivative per seed against central differences. Each seed sees 1200 batches of 128 fresh length-10 sequences, Adam with linearly decreasing rate, softmax cross entropy scaled logits. Each sequence samples unique IDs from 64, random one-hot values from 8 classes and a uniformly selected stored key as query. No positional features. New sequences use the same vocabulary. Units are writes, not natural language tokens.

K is a learned normalized 24-vector per ID, shared for writing and querying. State S is 24 x 8. Delta learns one sigmoid gate per ID, adding g K (value - K^T S)^T. Diag multiplies each row by a learned per-ID sigmoid before adding K value^T. They share state size but have 1600 and 3072 parameters respectively. Neither is a full language model. A query reads K^T S.

metrics.csv has one row per model, seed, length and swap type. near=True swaps the two non-target keys with smallest absolute cosine to the query. False swaps two random non-targets. Items and associated values move together. The seeds are matched across models but near pairs can differ. Test n=12000 per row. Accuracy and flip fractions use all examples. Errors counts correct-to-wrong transitions and risk divides these by original correct. Overlap is mean absolute swapped-key query cosine.

Predictors are separately fitted per row on independent 8000 examples filtered to originally correct cases. Target is correct-to-wrong. Features are measured before swapping, assuming the proposed positions are known. Columns confidence, position, direct and geometry report AUROC for cumulative feature sets. Confidence includes top-two gap, max softmax and entropy. Position adds target and swap positions and separation. Direct adds both absolute query similarities. Geometry adds mutual similarity, sum/max/L2 of intermediate absolute overlap paths and overall similarity norm. Thus geometry gains cannot be uniquely attributed to indirect paths. Suffix _ap means average precision. Blank scores mean fewer than 10 training or 5 test failures. Aggregate only complete seed sets.

Exploratory _accuracy and _flip suffixes use common auxiliary orders and shared selection for both orientations, which can mechanically improve agreement. Prefer independent.csv for intervention conclusions. It uses fresh delta examples, independently selects each orientation below a margin threshold calibrated on 4000 examples, and averages original scores with three independent permutations. Rate is original routing fraction. after and after_flip use 12000 test pairs per row. This requires order-invariant ground truth and unique keys. The independent check is exploratory. Neither test evaluates real text or runtime speedups.
