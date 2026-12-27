//! Compare with the Python package of the same source tree, which loads `lib/libxgboost`.
//! `XGBOOST_PYTHON` selects the interpreter, it needs NumPy and SciPy.
mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::{binary, ranking, regression, train};
use xgboost::Booster;

#[test]
#[ignore = "needs Python with NumPy and SciPy"]
fn python_parity() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("parity");
    std::fs::create_dir_all(&out).unwrap();

    let python = std::env::var_os("XGBOOST_PYTHON").unwrap_or_else(|| "python3".into());
    let status = Command::new(python)
        .arg(manifest.join("tests/parity.py"))
        .arg(&out)
        .env("PYTHONPATH", manifest.join("../../python-package"))
        .status()
        .unwrap();
    assert!(status.success());

    for case in [regression(), binary(), ranking()] {
        let read = |extension| std::fs::read(out.join(format!("{}.{extension}", case.name)));
        let expected: Vec<f32> = read("pred")
            .unwrap()
            .chunks(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();

        // Model trained in Python.
        let loaded = unsafe { Booster::load_from_buffer(&read("ubj").unwrap()) }.unwrap();
        assert_eq!(loaded.predict(&case.data).unwrap().values, expected);

        // Model trained here from the same data and parameters.
        let (booster, eval) = train(&case);
        assert_eq!(booster.predict(&case.data).unwrap().values, expected);
        assert_eq!(eval, String::from_utf8(read("eval").unwrap()).unwrap());
    }
}
