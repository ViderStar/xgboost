"""Train the models of `common/mod.rs` with the Python package, for `parity.rs`."""

# pylint: disable=missing-function-docstring

import sys
from pathlib import Path

import numpy as np
import scipy.sparse

import xgboost as xgb

ROWS, COLS, GROUP, ROUNDS = 200, 5, 10, 10


def feature(i: int, j: int) -> np.float32:
    return np.float32((i * 37 + j * 101 + i * j * 13) % 97) / np.float32(97.0)


def target(i: int) -> np.float32:
    return feature(i, 0) + np.float32(2.0) * feature(i, 1) - feature(i, 2)


def dense() -> np.ndarray:
    return np.array([[feature(i, j) for j in range(COLS)] for i in range(ROWS)])


def regression() -> tuple[xgb.DMatrix, list]:
    data = xgb.DMatrix(dense(), label=[target(i) for i in range(ROWS)])
    return data, [("objective", "reg:squarederror"), ("max_depth", 3)]


def binary() -> tuple[xgb.DMatrix, list]:
    indptr, indices, values = [0], [], []
    for i in range(ROWS):
        for j in (j for j in range(COLS) if (i + j) % 5 != 0):
            indices.append(j)
            values.append(feature(i, j))
        indptr.append(len(values))
    csr = scipy.sparse.csr_matrix(
        (np.array(values), indices, indptr), shape=(ROWS, COLS)
    )
    data = xgb.DMatrix(
        csr,
        label=[float(target(i) > 1.0) for i in range(ROWS)],
        weight=[1.0 + i % 3 for i in range(ROWS)],
    )
    params = [
        ("objective", "binary:logistic"),
        ("max_depth", 3),
        ("eval_metric", "logloss"),
        ("eval_metric", "auc"),
    ]
    return data, params


def ranking() -> tuple[xgb.DMatrix, list]:
    data = xgb.DMatrix(
        dense(),
        label=[min(int(max(target(i), 0.0)), 3) for i in range(ROWS)],
        group=[GROUP] * (ROWS // GROUP),
        weight=[1.0 + g % 2 for g in range(ROWS // GROUP)],
    )
    return data, [("objective", "rank:ndcg"), ("eval_metric", "ndcg@5")]


def main(out: Path) -> None:
    for case in (regression, binary, ranking):
        data, params = case()
        booster = xgb.train(params, data, num_boost_round=ROUNDS)
        name = case.__name__
        booster.save_model(out / f"{name}.ubj")
        booster.predict(data).astype("<f4").tofile(out / f"{name}.pred")
        line = booster.eval_set([(data, "train")], ROUNDS - 1)
        (out / f"{name}.eval").write_text(line)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
