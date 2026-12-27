use std::ffi::{CStr, CString};
use std::ptr;

use xgboost_sys as sys;

use crate::error::{check, cstring, Error, Result};

/// Data matrix used for training and prediction.  Input data is copied into XGBoost.
///
/// `DMatrix` is `Send` but not `Sync`: training and prediction build caches inside the matrix.
pub struct DMatrix {
    handle: sys::DMatrixHandle,
}

// SAFETY: the handle is uniquely owned and the C++ object is not tied to the creating thread.
// Buffers returned by the C API are thread local, but none of them outlives the method that
// requested it.
unsafe impl Send for DMatrix {}

impl DMatrix {
    /// Create a matrix from row-major dense data.  Elements equal to `missing` are treated as
    /// missing values, `f32::NAN` is the usual choice.
    pub fn dense(data: &[f32], nrow: usize, ncol: usize, missing: f32) -> Result<Self> {
        if nrow.checked_mul(ncol) != Some(data.len()) {
            return Err(Error::new(format!(
                "expected {nrow} x {ncol} elements, got {}",
                data.len()
            )));
        }
        let array = array_interface(data, &[nrow, ncol])?;
        let config = missing_config(missing)?;
        let mut handle = ptr::null_mut();
        // SAFETY: `array` describes `data`, which is alive and only read during the call.
        check(unsafe {
            sys::XGDMatrixCreateFromDense(array.as_ptr(), config.as_ptr(), &mut handle)
        })?;
        Ok(Self { handle })
    }

    /// Create a matrix from CSR data.  Column indices must be strictly increasing within each
    /// row.  Elements that are not stored are missing values, not zeros.
    pub fn csr(indptr: &[u64], indices: &[u32], data: &[f32], ncol: usize) -> Result<Self> {
        check_csr(indptr, indices, data.len(), ncol)?;
        let indptr = array_interface(indptr, &[indptr.len()])?;
        let indices = array_interface(indices, &[indices.len()])?;
        let values = array_interface(data, &[data.len()])?;
        let config = missing_config(f32::NAN)?;
        let mut handle = ptr::null_mut();
        // SAFETY: the arrays are alive during the call, and `check_csr` has verified that the
        // library stays inside their bounds.
        check(unsafe {
            sys::XGDMatrixCreateFromCSR(
                indptr.as_ptr(),
                indices.as_ptr(),
                values.as_ptr(),
                ncol as sys::bst_ulong,
                config.as_ptr(),
                &mut handle,
            )
        })?;
        Ok(Self { handle })
    }

    /// Set the labels, one per row.
    pub fn set_labels(&mut self, labels: &[f32]) -> Result<()> {
        self.set_info(c"label", labels)
    }

    /// Set the weights, one per row, or one per query group for ranking.
    pub fn set_weights(&mut self, weights: &[f32]) -> Result<()> {
        self.set_info(c"weight", weights)
    }

    /// Set the sizes of the query groups for ranking, they add up to the number of rows.  Rows of
    /// a group must be adjacent.
    pub fn set_group(&mut self, sizes: &[u32]) -> Result<()> {
        self.set_info(c"group", sizes)
    }

    /// Number of rows.
    pub fn num_rows(&self) -> Result<usize> {
        let mut out = 0;
        // SAFETY: the handle is valid and `out` is writable.
        check(unsafe { sys::XGDMatrixNumRow(self.handle, &mut out) })?;
        Ok(out as usize)
    }

    /// Number of columns.
    pub fn num_cols(&self) -> Result<usize> {
        let mut out = 0;
        // SAFETY: the handle is valid and `out` is writable.
        check(unsafe { sys::XGDMatrixNumCol(self.handle, &mut out) })?;
        Ok(out as usize)
    }

    pub(crate) fn handle(&self) -> sys::DMatrixHandle {
        self.handle
    }

    fn set_info<T: Element>(&mut self, field: &CStr, values: &[T]) -> Result<()> {
        let array = array_interface(values, &[values.len()])?;
        // SAFETY: `array` describes `values`, which the library copies during the call.
        check(unsafe {
            sys::XGDMatrixSetInfoFromInterface(self.handle, field.as_ptr(), array.as_ptr())
        })
    }
}

impl Drop for DMatrix {
    fn drop(&mut self) {
        // SAFETY: the handle is valid and not used afterwards.  Errors cannot be reported here.
        unsafe { sys::XGDMatrixFree(self.handle) };
    }
}

/// Element types accepted through the array interface.
trait Element {
    /// Type code without the byte order.
    const TYPE: &'static str;
}

impl Element for f32 {
    const TYPE: &'static str = "f4";
}

impl Element for u32 {
    const TYPE: &'static str = "u4";
}

impl Element for u64 {
    const TYPE: &'static str = "u8";
}

/// Encode a slice as <https://numpy.org/doc/stable/reference/arrays.interface.html> in JSON.
fn array_interface<T: Element>(data: &[T], shape: &[usize]) -> Result<CString> {
    let order = if cfg!(target_endian = "little") {
        '<'
    } else {
        '>'
    };
    let shape: Vec<String> = shape.iter().map(usize::to_string).collect();
    cstring(format!(
        r#"{{"data":[{},true],"shape":[{}],"typestr":"{order}{}","version":3}}"#,
        data.as_ptr() as usize,
        shape.join(","),
        T::TYPE,
    ))
}

fn missing_config(missing: f32) -> Result<CString> {
    // XGBoost's JSON parser accepts the same non-finite literals as Python.
    let missing = if missing.is_nan() {
        "NaN".to_string()
    } else if missing.is_infinite() {
        let sign = if missing < 0.0 { "-" } else { "" };
        format!("{sign}Infinity")
    } else {
        format!("{missing:e}")
    };
    cstring(format!(r#"{{"missing":{missing}}}"#))
}

/// The library trusts `indptr` and `indices`, invalid values would be read out of bounds.
fn check_csr(indptr: &[u64], indices: &[u32], nnz: usize, ncol: usize) -> Result<()> {
    if indices.len() != nnz {
        return Err(Error::new("`indices` and `data` differ in length"));
    }
    if indptr.first() != Some(&0) || indptr.last() != Some(&(nnz as u64)) {
        return Err(Error::new(
            "`indptr` must start at 0 and end at the number of elements",
        ));
    }
    if indptr.windows(2).any(|w| w[0] > w[1]) {
        return Err(Error::new("`indptr` must not decrease"));
    }
    for w in indptr.windows(2) {
        let row = &indices[w[0] as usize..w[1] as usize];
        if row.windows(2).any(|p| p[0] >= p[1]) {
            return Err(Error::new(
                "column indices must be strictly increasing within a row",
            ));
        }
        if row.last().is_some_and(|&last| last as usize >= ncol) {
            return Err(Error::new("column index out of range"));
        }
    }
    Ok(())
}
