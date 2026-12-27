# XGBoost for Rust

An experimental Rust binding, not published to crates.io.

- `xgboost-sys`: raw bindings to the [C API](../include/xgboost/c_api.h).
- `xgboost`: `DMatrix` (dense and CSR) and `Booster` (train, evaluate, predict, save and load).

## Build

The crates link to a shared libxgboost built from the same source tree, they do not build it.
From the root of the repository:

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(getconf _NPROCESSORS_ONLN)
cd rust-package
cargo test
```

On macOS add `-DUSE_OPENMP=OFF -DUSE_THREADPOOL=ON` to the first command.

Set `XGBOOST_LIB_DIR` to link to a library outside of `../lib`.  The tests of this package find
the library by themselves.  An application needs an rpath, or `LD_LIBRARY_PATH` (Linux),
`DYLD_LIBRARY_PATH` (macOS), `PATH` (Windows) set at run time.

## Comparing with the Python package

One test trains the same models with the Python package of this source tree and expects
identical results.  It needs an interpreter with NumPy and SciPy:

```bash
XGBOOST_PYTHON=python3 cargo test -- --include-ignored
```

## Regenerating the bindings

`xgboost-sys/src/bindings.rs` is committed, so building needs neither bindgen nor libclang.
Add new functions to `xgboost-sys/generate-bindings.sh` and run it.

## Loading models

`Booster::load_model` and `Booster::load_from_buffer` are `unsafe`: XGBoost does not sanitize
models, so only load models from a trusted source.  See the
[security page](https://xgboost.readthedocs.io/en/latest/security.html).
