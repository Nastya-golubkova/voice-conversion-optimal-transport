import numpy as np


def groups(std):
    order = np.argsort(-np.asarray(std), kind="mergesort")
    return [[int(order[i]), int(order[i + 1])] for i in range(0, len(order) - 1, 2)]
