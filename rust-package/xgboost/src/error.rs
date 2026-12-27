use std::ffi::{CStr, CString};
use std::fmt;

/// An error reported by libxgboost, or by argument checks in this crate.
#[derive(Debug)]
pub struct Error {
    message: String,
}

/// Result type of this crate.
pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

/// Turn the return code of a C API function into a `Result`.  Must be called on the thread
/// that made the call, the message is thread local.
pub(crate) fn check(code: i32) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    // SAFETY: `XGBGetLastError` returns a NUL-terminated string that stays valid until the next
    // failing call on this thread.  It is copied right away.
    let message = unsafe { CStr::from_ptr(xgboost_sys::XGBGetLastError()) };
    Err(Error::new(message.to_string_lossy()))
}

pub(crate) fn cstring(value: impl Into<Vec<u8>>) -> Result<CString> {
    CString::new(value).map_err(|_| Error::new("string contains a NUL byte"))
}
