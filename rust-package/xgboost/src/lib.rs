//! Rust binding for [XGBoost](https://xgboost.readthedocs.io), built on the C API.
//!
//! ```no_run
//! use xgboost::{Booster, DMatrix};
//!
//! # fn main() -> Result<(), xgboost::Error> {
//! // 3 rows, 2 columns, row-major.
//! let mut dtrain = DMatrix::dense(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3, 2, f32::NAN)?;
//! dtrain.set_labels(&[0.0, 1.0, 1.0])?;
//!
//! let mut booster = Booster::new()?;
//! booster.set_params(&[("objective", "binary:logistic"), ("max_depth", "3")])?;
//! for i in 0..10 {
//!     booster.update(&dtrain, i)?;
//!     println!("{}", booster.eval(&[(&dtrain, "train")], i)?);
//! }
//!
//! let prediction = booster.predict(&dtrain)?;
//! assert_eq!(prediction.shape, [3]);
//! booster.save_model("model.ubj")?;
//! # Ok(())
//! # }
//! ```
//!
//! Parameters are described in the
//! [parameter reference](https://xgboost.readthedocs.io/en/stable/parameter.html).

mod booster;
mod dmatrix;
mod error;
mod thread_exit;

pub use booster::{Booster, ModelFormat, PredictOptions, Prediction};
pub use dmatrix::DMatrix;
pub use error::{Error, Result};

/// Version of the loaded libxgboost as `(major, minor, patch)`.
pub fn version() -> (i32, i32, i32) {
    let (mut major, mut minor, mut patch) = (0, 0, 0);
    // SAFETY: the pointers are valid for writes.
    unsafe { xgboost_sys::XGBoostVersion(&mut major, &mut minor, &mut patch) };
    (major, minor, patch)
}
