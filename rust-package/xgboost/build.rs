use std::env;

fn main() {
    // Lets the tests of this crate find libxgboost at run time.  Cargo does not pass link
    // arguments on to dependent crates, applications have to set their own rpath.
    let target_family = env::var("CARGO_CFG_TARGET_FAMILY").unwrap_or_default();
    if let (Some(dir), "unix") = (env::var_os("DEP_XGBOOST_LIB_DIR"), target_family.as_str()) {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.to_string_lossy());
    }
}
