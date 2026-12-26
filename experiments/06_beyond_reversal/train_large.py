"""Retrain the five 48-dimensional synthetic memories."""
from multiprocessing import Pool
import model

def train(seed):
    model.D, model.N, model.C = 48, 128, 16
    model.train(('delta', seed))

if __name__ == '__main__':
    with Pool(5) as pool:
        pool.map(train, range(51, 56))
