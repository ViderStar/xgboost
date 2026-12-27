//! XGBoost keeps per-object state in C++ thread-locals and reads it when an object is freed.
//! A value stored in a `thread_local!` can be dropped after that state is already destroyed.
//! Rust does not specify the order of the two, so this module registers its own destructor
//! next to the C++ ones: registered later, it runs earlier.

use std::cell::Cell;

use crate::error::{Error, Result};

#[derive(Clone, Copy)]
enum State {
    Unused,
    Running,
    Exiting,
}

thread_local! {
    // Without a destructor, so it can be read at any point of the thread exit.
    static STATE: Cell<State> = const { Cell::new(State::Unused) };
}

/// Whether XGBoost can still be called on this thread.
pub(crate) fn alive() -> bool {
    match STATE.get() {
        State::Running => true,
        State::Exiting => false,
        State::Unused => {
            STATE.set(State::Running);
            register();
            true
        }
    }
}

pub(crate) fn check() -> Result<()> {
    if alive() {
        Ok(())
    } else {
        Err(Error::new("XGBoost cannot be used by an exiting thread"))
    }
}

#[cfg(any(target_vendor = "apple", all(target_os = "linux", target_env = "gnu")))]
fn register() {
    use std::ffi::c_void;
    use std::ptr;

    unsafe extern "C" fn exiting(_: *mut c_void) {
        STATE.set(State::Exiting);
    }

    // Creating and dropping the objects constructs the C++ thread-locals that `Drop` needs.
    drop(crate::Booster::new());
    drop(crate::DMatrix::dense(&[0.0], 1, 1, f32::NAN));

    #[cfg(target_vendor = "apple")]
    {
        extern "C" {
            fn _tlv_atexit(dtor: unsafe extern "C" fn(*mut c_void), object: *mut c_void);
        }
        // SAFETY: `exiting` ignores its argument.
        unsafe { _tlv_atexit(exiting, ptr::null_mut()) };
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        extern "C" {
            static __dso_handle: u8;
            fn __cxa_thread_atexit_impl(
                dtor: unsafe extern "C" fn(*mut c_void),
                object: *mut c_void,
                dso: *const u8,
            ) -> i32;
        }
        // SAFETY: `exiting` ignores its argument, and `__dso_handle` identifies this binary.
        unsafe { __cxa_thread_atexit_impl(exiting, ptr::null_mut(), ptr::addr_of!(__dso_handle)) };
    }
}

/// Not supported, see the documentation of `Booster`.
#[cfg(not(any(target_vendor = "apple", all(target_os = "linux", target_env = "gnu"))))]
fn register() {}
