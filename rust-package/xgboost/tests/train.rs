mod common;

use std::cell::RefCell;
use std::path::PathBuf;

use common::{binary, ranking, regression, train, Case, COLS, ROUNDS, ROWS};
use xgboost::{Booster, DMatrix, ModelFormat, PredictOptions};

fn metric(eval: &str, name: &str) -> f64 {
    let field = eval.split('\t').find(|f| f.contains(name)).unwrap();
    field.rsplit(':').next().unwrap().parse().unwrap()
}

fn check_round_trips(case: Case) {
    let (booster, _) = train(&case);
    let expected = booster.predict(&case.data).unwrap();
    assert_eq!(expected.shape, [ROWS]);
    assert_eq!(booster.num_features().unwrap(), COLS);
    assert_eq!(booster.num_boosted_rounds().unwrap(), ROUNDS as usize);

    for format in [ModelFormat::Json, ModelFormat::Ubj] {
        let buffer = booster.save_to_buffer(format).unwrap();
        let loaded = unsafe { Booster::load_from_buffer(&buffer) }.unwrap();
        assert_eq!(loaded.predict(&case.data).unwrap(), expected);
    }
    for extension in ["json", "ubj"] {
        let path =
            PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("{}.{extension}", case.name));
        booster.save_model(&path).unwrap();
        let loaded = unsafe { Booster::load_model(&path) }.unwrap();
        assert_eq!(loaded.predict(&case.data).unwrap(), expected);
    }
}

#[test]
fn regression_model() {
    let case = regression();
    let (_, eval) = train(&case);
    // Predicting the mean would give about 0.7.
    assert!(metric(&eval, "train-rmse") < 0.3, "{eval}");
    check_round_trips(case);
}

#[test]
fn binary_model() {
    let case = binary();
    let (booster, eval) = train(&case);
    assert!(metric(&eval, "train-auc") > 0.9, "{eval}");
    assert!(metric(&eval, "train-logloss") < 0.5, "{eval}");

    let probability = booster.predict(&case.data).unwrap();
    let margin = booster
        .predict_with(
            &case.data,
            PredictOptions {
                output_margin: true,
                ..Default::default()
            },
        )
        .unwrap();
    for (p, m) in probability.values.iter().zip(&margin.values) {
        assert!((p - 1.0 / (1.0 + (-m).exp())).abs() < 1e-6);
    }
    check_round_trips(case);
}

#[test]
fn ranking_model() {
    let case = ranking();
    let (_, eval) = train(&case);
    assert!(metric(&eval, "train-ndcg@5") > 0.9, "{eval}");
    check_round_trips(case);
}

#[test]
fn prediction_options() {
    let case = regression();
    let (booster, _) = train(&case);
    let first = PredictOptions {
        iteration_range: (0, 1),
        strict_shape: true,
        ..Default::default()
    };
    let partial = booster.predict_with(&case.data, first).unwrap();
    assert_eq!(partial.shape, [ROWS, 1]);
    assert_ne!(partial.values, booster.predict(&case.data).unwrap().values);
}

#[test]
fn missing_value() {
    let case = regression();
    let (booster, _) = train(&case);
    let predict = |value: f32, missing: f32| {
        let data = DMatrix::dense(&[value, 0.5, 0.5, 0.5, 0.5], 1, COLS, missing).unwrap();
        booster.predict(&data).unwrap().values
    };
    let expected = predict(f32::NAN, f32::NAN);
    for missing in [0.0, -999.0, 1e30, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(predict(missing, missing), expected, "{missing}");
    }
}

#[test]
fn multi_class_shape() {
    let mut case = regression();
    let labels: Vec<f32> = (0..ROWS).map(|i| (i % 3) as f32).collect();
    case.data.set_labels(&labels).unwrap();
    case.params = &[("objective", "multi:softprob"), ("num_class", "3")];
    let (booster, _) = train(&case);
    let prediction = booster.predict(&case.data).unwrap();
    assert_eq!(prediction.shape, [ROWS, 3]);
    assert_eq!(prediction.values.len(), ROWS * 3);
}

#[test]
fn move_to_another_thread() {
    let case = regression();
    let (booster, _) = train(&case);
    let expected = booster.predict(&case.data).unwrap();
    let actual = std::thread::spawn(move || booster.predict(&case.data).unwrap())
        .join()
        .unwrap();
    assert_eq!(actual, expected);
}

/// The process must survive the thread exit, whatever was initialised first.
#[test]
fn stored_in_thread_local() {
    thread_local!(static STORED: RefCell<Option<(Booster, DMatrix)>> = const { RefCell::new(None) });
    let store = |booster: Booster| {
        let data = regression().data;
        booster.predict(&data).unwrap();
        STORED.with(|s| *s.borrow_mut() = Some((booster, data)));
    };
    std::thread::spawn(move || store(train(&regression()).0))
        .join()
        .unwrap();
    let (booster, _) = train(&regression());
    std::thread::spawn(move || store(booster)).join().unwrap();
}

#[test]
fn version_matches_crate() {
    let (major, minor, patch) = xgboost::version();
    assert!(env!("CARGO_PKG_VERSION").starts_with(&format!("{major}.{minor}.{patch}")));
}
