fn main() {
    // On Windows the default 1 MiB main stack runs out in the debug CLI
    // before clap can even print --help. Reserve address space for this
    // binary only. Windows commits the pages on demand.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let stack = match std::env::var("CARGO_CFG_TARGET_ENV").as_deref() {
            Ok("msvc") => "/STACK:8388608",
            Ok("gnu") => "-Wl,--stack,8388608",
            _ => return,
        };
        println!("cargo:rustc-link-arg-bin=xrust3d={stack}");
    }
}
