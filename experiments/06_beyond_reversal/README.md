# Beyond Reversal

Research snapshot for the anonymous ACL-style draft. Everything runs on CPU. No external calls, cloud credentials or pretrained language model are needed.

## What changed from the earlier four-pass study?

The earlier half-turn schedule takes a base permutation, its reverse, a rotation by half the sequence and the reverse of that rotation. This is the half4 comparator here. The current block4 procedure samples a base order and uses three independent axis flips subject to even parity. Both are unbiased for the same mean across orders. The paper distinguishes estimators of this particular mean from classifiers optimized for raw accuracy.

A minimal use case in Python, for a resettable scorer and an unordered list of complete examples, is

    import numpy as np
    from orders import blocks
    base = np.random.default_rng(91).permutation(len(records))
    scores = np.mean([
        score_from_reset([records[i] for i in base[p]], query)
        for p in blocks(len(records))
    ], axis=0)

Use lengths divisible by four. Never shuffle records whose meaning depends on chronology. Each pass uses the identical query. Average real-valued scores before taking argmax.

## Reproduce

Use Python 3.12. From this directory in a fresh virtual environment run

    python -m pip install -r requirements.txt
    python verify.py
    python counter.py

The first script checks existing results and order identities. The second enumerates 40,320 orders in the counterexample. To regenerate the full suite, in a copy of this folder run

    python reproduce.py

Add --train to also retrain 20 models. The scripts overwrite result files in place. By default they load the shipped weights. The driver uses up to five processes and one BLAS thread per process. Reported accuracy, variance and disagreement are stored as fractions. Comparisons in contrasts.csv use percentage points for accuracy and disagreement, relative percentage reduction for variance. No access to raw text is needed to repeat the downstream experiments.

## File map

- model.py and train_large.py train the two sizes of delta memory plus the small diagonal recurrence. Seeds 0–4 and 51–55 identify the supplied checkpoints. model.py uses global dimensions, which must be set before running the large checkpoints. The supplied drivers set them explicitly.
- orders.py contains the design primitives. In particular blocks(n) is PARITY, rotations(n) is HALF. compare.py supplies the alternative designs, the shared cache and the synthetic study (raw/). design.py measures centered score variance as half the squared distance between independent repeats.
- iid4 uses independent permutations, pairs4 uses two independent reversal pairs, latin4 randomizes inside balanced quarters, ortho4 uses centered Gaussian ranks with two orthogonal directions and reversals, tree4 applies a repeating three-sign scheme to a binary tree. block8/16/32 and half8/16/32 repeat the respective group with a fresh random base. The 16- and 32-pass runs use the first eight of 20 batches at length 128.
- train_text.py fits language identification projections by differentiating through writes. neural_eval.py evaluates learned heads (neural/). text_eval.py evaluates fixed features (text/). source_eval.py evaluates component identification within each language (source/).
- spectrum.py checks all seven masks on fresh retrieval examples (spectra.csv). text_spectrum.py performs the corresponding text experiment (terms/). Bit weights A=1, B=2 and C=4. mask6 is HALF and mask7 is PARITY. Only mask rows measure the interaction energies used in the paper. p8/16/32 are deeper factorizations of one base permutation, while rep8 combines independent four-pass groups.
- reference.py evaluates an independent 256-pass reference (reference.csv). Its two 128-pass halves are dependent on that reference. Baseline estimators use different permutations. The centroid and ridge controls operate on different numerical scales, so their score errors should not be used as rankings of classification performance.
- summarize.py, stats.py and plots.py regenerate summaries and figures. Reference and mechanism studies use separate random seeds. Plots use PDF vector graphics. The text and LaTeX source are provided in the separate manuscript archive.
- proof.py checks the combinatorial claims numerically. verify.py also checks exact polynomial coefficients using floating-point arithmetic. counter.py evaluates the loss case.

## Data documentation

projections.npz contains numerical representations only. Each array has shape (source groups, 8, 96). Locale indices in order are de, es, fr, it, nl, pl, pt_BR and sv. features.py has the preprocessing code. It uses GNU gettext translation catalogs supplied by the respective software projects. Catalog project IDs and hashes are in catalogs.json. Catalog versions change, and regenerating features from arbitrary versions will produce different data. Use the supplied projections for downstream replication. Optional regeneration expects CATALOGS set to a locale directory with language/LC_MESSAGES/domain.mo files. It defaults to /usr/share/locale. Regeneration overwrites projections and metadata.

Training features use GIMP and GTK property messages. Test catalogs are Inkscape, GLib, Thunar and KIO. In each episode, support and test messages have disjoint normalized source IDs. Multiple episodes reuse items. Cross-catalog deduplication happens before feature fitting. Reuse the same projected space for source attribution, with new support distributions. Catalog translations are credited to the respective project contributors. The source applications are available at https://www.gimp.org/ , https://www.gtk.org/ , https://inkscape.org/ , https://docs.gtk.org/glib/ , https://docs.xfce.org/xfce/thunar/start and https://invent.kde.org/frameworks/kio . No verbatim messages or fitted vocabulary are included. Check upstream rights before public redistribution of derived features.

## Interpretation and provenance

The original ten small and five larger retrieval checkpoints were used in prior exploratory work. Pilot experiments motivated the new four-pass design. Main tables use new evaluation draws. The five text models are new. This is an AI-assisted research draft. The code and claims need human review before external submission. No causal language model, token-level prompt evaluator, latency benchmark, or published benchmark leaderboard result is implied.
