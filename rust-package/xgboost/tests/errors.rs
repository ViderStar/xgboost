mod common;

use common::{regression, train, COLS, ROUNDS, ROWS};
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
fn invalid_shape() {
    for ncol in [0, usize::MAX] {
        let err = message(DMatrix::dense(&[], 0, ncol, f32::NAN));
        assert!(err.contains("columns"), "{err}");
        let err = message(DMatrix::csr(&[0], &[], &[], ncol));
        assert!(err.contains("columns"), "{err}");
    }
    let err = message(DMatrix::dense(&[], 1 << 33, 0, f32::NAN));
    assert!(err.contains("columns"), "{err}");
}

#[test]
fn invalid_metadata() {
    let mut data = DMatrix::dense(&[1.0; 4], 2, 2, f32::NAN).unwrap();
    assert!(message(data.set_labels(&[1.0; 4])).contains("expected 2"));
    assert!(message(data.set_labels(&[1.0, f32::NAN])).contains("finite"));
    assert!(message(data.set_weights(&[1.0])).contains("expected 2"));
    assert!(message(data.set_weights(&[1.0, -1.0])).contains("negative"));
    assert!(message(data.set_weights(&[1.0, f32::INFINITY])).contains("finite"));
    assert!(message(data.set_group(&[3])).contains("add up"));
    assert!(message(data.set_group(&[u32::MAX, 3])).contains("add up"));

    // Rejected values leave nothing behind.
    data.set_labels(&[1.0, 0.0]).unwrap();
    let mut booster = Booster::new().unwrap();
    booster.update(&data, 0).unwrap();

    data.set_group(&[2]).unwrap();
    assert!(message(data.set_weights(&[1.0, 1.0])).contains("expected 1"));
}

#[test]
fn unusable_after_error() {
    let case = regression();
    let mut booster = Booster::new().unwrap();
    message(booster.set_params(&[("num_parallel_tree", "0")]));
    assert!(message(booster.update(&case.data, ROUNDS)).contains("unusable"));
    assert!(message(booster.predict(&case.data)).contains("unusable"));
    assert!(message(booster.save_to_buffer(ModelFormat::Json)).contains("unusable"));

    let unlabeled = DMatrix::dense(&[1.0; 4], 2, 2, f32::NAN).unwrap();
    let mut booster = Booster::new().unwrap();
    message(booster.update(&unlabeled, 0));
    assert!(message(booster.set_params(&[])).contains("unusable"));

    let wider = DMatrix::dense(&[1.0; COLS + 1], 1, COLS + 1, f32::NAN).unwrap();
    let (mut booster, _) = train(&case);
    assert!(message(booster.update(&wider, ROUNDS)).contains("columns"));
    assert!(message(booster.predict(&case.data)).contains("unusable"));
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
    // SAFETY: none of these is a model, the parser rejects them.
    unsafe {
        message(Booster::load_model("/no/such/model.ubj"));
        message(Booster::load_from_buffer(b""));
        message(Booster::load_from_buffer(b"not a model"));
    }
}
