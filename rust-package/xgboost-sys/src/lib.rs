//! Raw bindings to the parts of the XGBoost C API used by the `xgboost` crate.
//!
//! See `include/xgboost/c_api.h` for the documentation of each function.
#![allow(non_camel_case_types, non_snake_case)]

mod bindings;

pub use bindings::*;
