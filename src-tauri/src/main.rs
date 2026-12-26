// Prevents additional console window on Windows in release, DO NOT REMOVE!!
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|s| s.as_str()) == Some("--sherpa-proxy") {
        eprintln!(
            "Obsolete Sherpa command. Open Tonic once to regenerate the router configuration."
        );
        std::process::exit(1);
    }
    if args.get(1).map(|s| s.as_str()) == Some("--start-router") {
        if let Err(err) = tonic_lib::run_start_router_detached() {
            eprintln!("[start-router] {}", err);
            std::process::exit(1);
        }
        return;
    }
    tonic_lib::run()
}
