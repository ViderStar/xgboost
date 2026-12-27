mod common;

use common::{regression, train, COLS, ROWS};
use xgboost::{Booster, DMatrix, Error, ModelFormat, Result};

fn message<T>(result: Result<T>) -> String {
    match result {
        Ok(_) => panic!("expected an error"),
        Err(error) => Error::to_string(&error),
    }
}

#[test]
fn invalid_dense_input() {
    let err = message(DMatrix::dense(&[1.0; 3], 2, 2, f32::NAN));
    assert!(err.contains("2 x 2"), "{err}");
    let err = message(DMatrix::dense(&[], usize::MAX, 2, f32::NAN));
    assert!(err.contains("elements"), "{err}");
    let err = message(DMatrix::dense(&[f32::INFINITY], 1, 1, f32::NAN));
    assert!(err.contains("inf"), "{err}");
}

#[test]
fn invalid_csr_input() {
    let csr =
        |indptr: &[u64], indices: &[u32]| message(DMatrix::csr(indptr, indices, &[1.0, 2.0], 2));
    assert!(csr(&[0, 2], &[0]).contains("differ in length"));
    assert!(csr(&[], &[0, 1]).contains("start at 0"));
    assert!(csr(&[1, 2], &[0, 1]).contains("start at 0"));
    assert!(csr(&[0, 3], &[0, 1]).contains("end at"));
    assert!(csr(&[0, 3, 2], &[0, 1]).contains("decrease"));
    assert!(csr(&[0, 2], &[1, 0]).contains("increasing"));
    assert!(csr(&[0, 2], &[0, 0]).contains("increasing"));
    assert!(csr(&[0, 2], &[0, 2]).contains("out of range"));
}

#[test]
fn invalid_parameters() {
    let mut booster = Booster::new().unwrap();
    let err = message(booster.set_params(&[("max_depth", "-1")]));
    assert!(err.contains("max_depth"), "{err}");

    let mut booster = Booster::new().unwrap();
    let err = message(booster.set_params(&[("objective", "no:such\"\\\nobjective")]));
    assert!(err.contains("no:such"), "{err}");

    let err = message(booster.set_params(&[("objective", "a\0b")]));
    assert!(err.contains("NUL"), "{err}");
}

#[test]
fn invalid_training_data() {
    let mut data = DMatrix::dense(&[1.0; 4], 2, 2, f32::NAN).unwrap();
    let mut booster = Booster::new().unwrap();
    let err = message(booster.update(&data, 0));
    assert!(!err.is_empty());

    let err = message(data.set_labels(&[1.0]));
    assert!(err.contains("label"), "{err}");

    data.set_labels(&[1.0, 0.0]).unwrap();
    data.set_group(&[3]).unwrap();
    let mut booster = Booster::new().unwrap();
    booster.set_params(&[("objective", "rank:ndcg")]).unwrap();
    let err = message(booster.update(&data, 0));
    assert!(err.contains("group"), "{err}");

    let wider = DMatrix::dense(&[1.0; 2], 1, 2, f32::NAN).unwrap();
    let (mut booster, _) = train(&regression());
    let err = message(booster.update(&wider, 0));
    assert!(err.contains("columns"), "{err}");
}

#[test]
fn invalid_evaluation_data() {
    let case = regression();
    let (booster, _) = train(&case);
    let unlabeled = DMatrix::dense(&[1.0; COLS], 1, COLS, f32::NAN).unwrap();
    let err = message(booster.eval(&[(&unlabeled, "test")], 0));
    assert!(!err.is_empty());
}

#[test]
fn invalid_prediction() {
    let data = DMatrix::dense(&[1.0; 4], 2, 2, f32::NAN).unwrap();
    let booster = Booster::new().unwrap();
    message(booster.predict(&data));
    message(booster.save_to_buffer(ModelFormat::Json));

    let (booster, _) = train(&regression());
    let wide = DMatrix::dense(&[1.0; COLS + 1], 1, COLS + 1, f32::NAN).unwrap();
    let err = message(booster.predict(&wide));
    assert!(err.contains("columns"), "{err}");
    // The booster stays usable after an error.
    assert_eq!(booster.predict(&regression().data).unwrap().shape, [ROWS]);
}

#[test]
fn invalid_model() {
    message(Booster::load_model("/no/such/model.ubj"));
    message(Booster::load_from_buffer(b""));
    message(Booster::load_from_buffer(b"not a model"));

    let (booster, _) = train(&regression());
    let buffer = booster.save_to_buffer(ModelFormat::Json).unwrap();
    message(Booster::load_from_buffer(&buffer[..buffer.len() / 2]));
}
