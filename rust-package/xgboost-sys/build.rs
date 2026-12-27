//! Links to a prebuilt shared libxgboost, this script does not compile XGBoost.
use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=XGBOOST_LIB_DIR");

    let explicit = env::var_os("XGBOOST_LIB_DIR").map(PathBuf::from);
    // `lib/` at the root of the source tree is where the CMake build puts the library.
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let lib_dir = explicit
        .clone()
        .unwrap_or_else(|| manifest.join("../../lib"));
    // A directory that does not exist yet counts as changed, so the next build looks again.
    println!("cargo:rerun-if-changed={}", lib_dir.display());

    if explicit.is_some() {
        let has_library = std::fs::read_dir(&lib_dir).is_ok_and(|entries| {
            entries.flatten().any(|entry| {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                name.starts_with("libxgboost.") || name == "xgboost.lib"
            })
        });
        assert!(
            has_library,
            "XGBOOST_LIB_DIR={} does not contain libxgboost",
            lib_dir.display()
        );
    }

    // Without the directory, fall back to the default search path of the linker.
    if let Ok(lib_dir) = lib_dir.canonicalize() {
        println!("cargo:rustc-link-search=native={}", lib_dir.display());
        // Read by the build script of the `xgboost` crate as `DEP_XGBOOST_LIB_DIR`.
        println!("cargo:lib_dir={}", lib_dir.display());
    }
    println!("cargo:rustc-link-lib=dylib=xgboost");
}
