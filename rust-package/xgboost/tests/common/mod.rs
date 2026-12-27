//! Small data sets shared by the tests.  `parity.py` builds the same ones.
// Each test binary uses its own part of this module.
#![allow(dead_code)]
use xgboost::{Booster, DMatrix};

pub const ROWS: usize = 200;
pub const COLS: usize = 5;
pub const GROUP: usize = 10;
pub const ROUNDS: i32 = 10;

fn feature(i: usize, j: usize) -> f32 {
    ((i * 37 + j * 101 + i * j * 13) % 97) as f32 / 97.0
}

fn target(i: usize) -> f32 {
    feature(i, 0) + 2.0 * feature(i, 1) - feature(i, 2)
}

fn dense() -> Vec<f32> {
    (0..ROWS * COLS)
        .map(|k| feature(k / COLS, k % COLS))
        .collect()
}

pub struct Case {
    pub name: &'static str,
    pub data: DMatrix,
    pub params: &'static [(&'static str, &'static str)],
}

pub fn regression() -> Case {
    let mut data = DMatrix::dense(&dense(), ROWS, COLS, f32::NAN).unwrap();
    let labels: Vec<f32> = (0..ROWS).map(target).collect();
    data.set_labels(&labels).unwrap();
    Case {
        name: "regression",
        data,
        params: &[("objective", "reg:squarederror"), ("max_depth", "3")],
    }
}

/// Sparse input, a fifth of the elements is absent.
pub fn binary() -> Case {
    let (mut indptr, mut indices, mut values) = (vec![0u64], Vec::new(), Vec::new());
    for i in 0..ROWS {
        for j in (0..COLS).filter(|j| (i + j) % 5 != 0) {
            indices.push(j as u32);
            values.push(feature(i, j));
        }
        indptr.push(values.len() as u64);
    }
    let mut data = DMatrix::csr(&indptr, &indices, &values, COLS).unwrap();
    let labels: Vec<f32> = (0..ROWS).map(|i| f32::from(target(i) > 1.0)).collect();
    let weights: Vec<f32> = (0..ROWS).map(|i| 1.0 + (i % 3) as f32).collect();
    data.set_labels(&labels).unwrap();
    data.set_weights(&weights).unwrap();
    Case {
        name: "binary",
        data,
        params: &[
            ("objective", "binary:logistic"),
            ("max_depth", "3"),
            ("eval_metric", "logloss"),
            ("eval_metric", "auc"),
        ],
    }
}

pub fn ranking() -> Case {
    let mut data = DMatrix::dense(&dense(), ROWS, COLS, f32::NAN).unwrap();
    let labels: Vec<f32> = (0..ROWS)
        .map(|i| (target(i).max(0.0) as u32).min(3) as f32)
        .collect();
    let weights: Vec<f32> = (0..ROWS / GROUP).map(|g| 1.0 + (g % 2) as f32).collect();
    data.set_labels(&labels).unwrap();
    data.set_group(&[GROUP as u32; ROWS / GROUP]).unwrap();
    data.set_weights(&weights).unwrap();
    Case {
        name: "ranking",
        data,
        params: &[("objective", "rank:ndcg"), ("eval_metric", "ndcg@5")],
    }
}

/// Train for `ROUNDS` rounds and return the evaluation line of the last one.
pub fn train(case: &Case) -> (Booster, String) {
    let mut booster = Booster::new().unwrap();
    booster.set_params(case.params).unwrap();
    for i in 0..ROUNDS {
        booster.update(&case.data, i).unwrap();
    }
    let eval = booster.eval(&[(&case.data, "train")], ROUNDS - 1).unwrap();
    (booster, eval)
}
