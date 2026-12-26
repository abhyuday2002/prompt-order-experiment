"""A four-pass score ensemble for permutation-invariant tasks."""
import numpy as np


def half_turn_orders(size, rng):
    """Sample one base permutation and return the four index arrays."""
    if size < 1:
        raise ValueError("A support set must have at least one item.")
    base = rng.permutation(size)
    rotated = np.roll(base, size // 2)
    return np.stack([base, base[::-1], rotated, rotated[::-1]])


def predict(support, query, score_fn, rng):
    """Average class scores, with a fresh memory for every call to score_fn.

    support is a sequence of complete records. score_fn(records, query)
    returns a one-dimensional score vector. Order must preserve ground truth.
    """
    scores = []
    for order in half_turn_orders(len(support), rng):
        records = [support[i] for i in order]
        scores.append(score_fn(records, query))
    return np.mean(scores, axis=0)


if __name__ == "__main__":
    from model import run, sample

    rng = np.random.default_rng(27)
    weights = np.load("delta51.npy")
    # The larger checkpoint uses different global sizes in model.py.
    import model
    model.D, model.N, model.C = 48, 128, 16
    keys, values, query = sample(rng, 1, 128)
    support = list(zip(keys[0], values[0]))

    def read(records, target):
        ids, labels = np.asarray(records).T
        return run(weights, (ids[None, :], labels[None, :], target))[0]

    scores = predict(support, query, read, rng)
    print("Prediction", scores.argmax(), "correct label", dict(support)[query[0]])
