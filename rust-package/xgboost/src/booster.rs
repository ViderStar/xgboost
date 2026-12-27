use std::ffi::{CStr, CString};
use std::path::Path;
use std::{ptr, slice};

use xgboost_sys as sys;

use crate::dmatrix::DMatrix;
use crate::error::{check, cstring, Error, Result};

/// Encoding of a serialized model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFormat {
    /// JSON.
    Json,
    /// Universal Binary JSON.
    Ubj,
}

/// Options of [`Booster::predict_with`].
#[derive(Debug, Clone, Copy, Default)]
pub struct PredictOptions {
    /// Return the untransformed margin instead of the transformed prediction.
    pub output_margin: bool,
    /// Boosting rounds `[begin, end)` to use.  An `end` of 0 means all rounds.
    pub iteration_range: (u32, u32),
    /// Return a shape that does not depend on the objective, see
    /// <https://xgboost.readthedocs.io/en/stable/prediction.html>.
    pub strict_shape: bool,
}

/// Output of prediction.
#[derive(Debug, Clone, PartialEq)]
pub struct Prediction {
    /// Values in row-major order.
    pub values: Vec<f32>,
    /// Dimensions of `values`.
    pub shape: Vec<usize>,
}

/// A gradient boosting model.
///
/// `Booster` is `Send` but not `Sync`: the library configures the model lazily, so even calls
/// taking `&self` may modify it.  To predict from several threads, give each thread its own
/// copy made with [`Booster::save_to_buffer`].
pub struct Booster {
    handle: sys::BoosterHandle,
}

// SAFETY: the handle is uniquely owned and the C++ object is not tied to the creating thread.
// Buffers returned by the C API are thread local and copied before the method returns.  The
// booster is created without cached matrices, so it never reads a `DMatrix` on its own.
unsafe impl Send for Booster {}

impl Booster {
    /// Create an untrained booster.
    pub fn new() -> Result<Self> {
        let mut handle = ptr::null_mut();
        // SAFETY: a length of 0 allows a null list of matrices.
        check(unsafe { sys::XGBoosterCreate(ptr::null(), 0, &mut handle) })?;
        Ok(Self { handle })
    }

    /// Load a model saved by [`Booster::save_model`] or by any other XGBoost binding.
    ///
    /// Only load models from a trusted source, XGBoost does not validate them thoroughly.
    pub fn load_model(path: impl AsRef<Path>) -> Result<Self> {
        let path = path_to_cstring(path.as_ref())?;
        let booster = Self::new()?;
        // SAFETY: the handle is valid and `path` is NUL-terminated.
        check(unsafe { sys::XGBoosterLoadModel(booster.handle, path.as_ptr()) })?;
        Ok(booster)
    }

    /// Load a model from memory, in either [`ModelFormat`].
    ///
    /// Only load models from a trusted source, XGBoost does not validate them thoroughly.
    pub fn load_from_buffer(buffer: &[u8]) -> Result<Self> {
        // XGBoost terminates the process on an empty buffer.
        if buffer.is_empty() {
            return Err(Error::new("model buffer is empty"));
        }
        let booster = Self::new()?;
        // SAFETY: the pointer and the length describe `buffer`.
        check(unsafe {
            sys::XGBoosterLoadModelFromBuffer(
                booster.handle,
                buffer.as_ptr().cast(),
                buffer.len() as sys::bst_ulong,
            )
        })?;
        Ok(booster)
    }

    /// Set parameters.  A name may be repeated, for example `eval_metric`.
    pub fn set_params(&mut self, params: &[(&str, &str)]) -> Result<()> {
        let pairs: Vec<String> = params
            .iter()
            .map(|(name, value)| format!("[{},{}]", json_string(name), json_string(value)))
            .collect();
        let config = cstring(format!(r#"{{"params":[{}]}}"#, pairs.join(",")))?;
        // SAFETY: the handle is valid and `config` is NUL-terminated.
        check(unsafe { sys::XGBoosterSetParams(self.handle, config.as_ptr()) })
    }

    /// Run one boosting round on `dtrain`.
    pub fn update(&mut self, dtrain: &DMatrix, iteration: i32) -> Result<()> {
        // SAFETY: both handles are valid.
        check(unsafe { sys::XGBoosterUpdateOneIter(self.handle, iteration, dtrain.handle()) })
    }

    /// Evaluate the configured metrics, returning a line like `[0]\ttrain-rmse:0.5`.
    pub fn eval(&self, data: &[(&DMatrix, &str)], iteration: i32) -> Result<String> {
        let mut handles: Vec<_> = data.iter().map(|(m, _)| m.handle()).collect();
        let names = data
            .iter()
            .map(|(_, name)| cstring(*name))
            .collect::<Result<Vec<CString>>>()?;
        let mut names: Vec<_> = names.iter().map(|n| n.as_ptr()).collect();
        let mut out = ptr::null();
        // SAFETY: `handles` and `names` both have `data.len()` valid elements.
        check(unsafe {
            sys::XGBoosterEvalOneIter(
                self.handle,
                iteration,
                handles.as_mut_ptr(),
                names.as_mut_ptr(),
                data.len() as sys::bst_ulong,
                &mut out,
            )
        })?;
        // SAFETY: on success `out` is a NUL-terminated string, copied before the next call.
        Ok(unsafe { CStr::from_ptr(out) }
            .to_string_lossy()
            .into_owned())
    }

    /// Predict with all boosting rounds.
    pub fn predict(&self, data: &DMatrix) -> Result<Prediction> {
        self.predict_with(data, PredictOptions::default())
    }

    /// Predict with options.
    pub fn predict_with(&self, data: &DMatrix, options: PredictOptions) -> Result<Prediction> {
        let config = cstring(format!(
            concat!(
                r#"{{"type":{},"training":false,"iteration_begin":{},"#,
                r#""iteration_end":{},"strict_shape":{}}}"#
            ),
            i32::from(options.output_margin),
            options.iteration_range.0,
            options.iteration_range.1,
            options.strict_shape,
        ))?;
        let mut shape = ptr::null();
        let mut dim = 0;
        let mut values = ptr::null();
        // SAFETY: both handles are valid and the output pointers are writable.
        check(unsafe {
            sys::XGBoosterPredictFromDMatrix(
                self.handle,
                data.handle(),
                config.as_ptr(),
                &mut shape,
                &mut dim,
                &mut values,
            )
        })?;
        // SAFETY: on success `shape` has `dim` elements and `values` has as many elements as the
        // product of the shape.  Both are copied before the next call.
        unsafe {
            let shape: Vec<usize> = copy(shape, dim as usize)
                .into_iter()
                .map(|d| d as usize)
                .collect();
            let values = copy(values, shape.iter().product());
            Ok(Prediction { values, shape })
        }
    }

    /// Save the model to a file.  A `.json` extension selects JSON, otherwise UBJSON is used.
    pub fn save_model(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path_to_cstring(path.as_ref())?;
        // SAFETY: the handle is valid and `path` is NUL-terminated.
        check(unsafe { sys::XGBoosterSaveModel(self.handle, path.as_ptr()) })
    }

    /// Serialize the model into memory.
    pub fn save_to_buffer(&self, format: ModelFormat) -> Result<Vec<u8>> {
        let config = match format {
            ModelFormat::Json => c"{\"format\":\"json\"}",
            ModelFormat::Ubj => c"{\"format\":\"ubj\"}",
        };
        let mut len = 0;
        let mut out = ptr::null();
        // SAFETY: the handle is valid and the output pointers are writable.
        check(unsafe {
            sys::XGBoosterSaveModelToBuffer(self.handle, config.as_ptr(), &mut len, &mut out)
        })?;
        // SAFETY: on success `out` has `len` bytes, copied before the next call.
        Ok(unsafe { copy(out.cast::<u8>(), len as usize) })
    }

    /// Number of boosting rounds in the model.
    pub fn num_boosted_rounds(&self) -> Result<usize> {
        let mut out = 0;
        // SAFETY: the handle is valid and `out` is writable.
        check(unsafe { sys::XGBoosterBoostedRounds(self.handle, &mut out) })?;
        Ok(out as usize)
    }

    /// Number of features the model expects.
    pub fn num_features(&self) -> Result<usize> {
        let mut out = 0;
        // SAFETY: the handle is valid and `out` is writable.
        check(unsafe { sys::XGBoosterGetNumFeature(self.handle, &mut out) })?;
        Ok(out as usize)
    }
}

impl Drop for Booster {
    fn drop(&mut self) {
        // SAFETY: the handle is valid and not used afterwards.  Errors cannot be reported here.
        unsafe { sys::XGBoosterFree(self.handle) };
    }
}

/// Like `slice::from_raw_parts(..).to_vec()`, but accepts a null pointer for an empty array.
///
/// # Safety
///
/// Unless `len` is 0, `data` must point to `len` initialized elements.
unsafe fn copy<T: Clone>(data: *const T, len: usize) -> Vec<T> {
    if len == 0 {
        Vec::new()
    } else {
        unsafe { slice::from_raw_parts(data, len) }.to_vec()
    }
}

fn path_to_cstring(path: &Path) -> Result<CString> {
    let path = path
        .to_str()
        .ok_or_else(|| Error::new("path is not valid UTF-8"))?;
    cstring(path)
}

/// Quote a string for XGBoost's JSON parser, which does not decode `\u` escapes.
fn json_string(value: &str) -> String {
    let mut out = String::from('"');
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
