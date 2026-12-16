//! `cargo xtask web` builds the frontend into crates/web/dist.
//! `cargo xtask run` builds it and starts the server.
//! `cargo xtask publish` builds the static site (frontend + pre-rendered maps) into `site/`.
//! `cargo xtask deploy` pushes `site/` to the `gh-pages` branch of the `origin` remote.
//!
//! Needs `rustup target add wasm32-unknown-unknown` and
//! `cargo install wasm-bindgen-cli --version 0.2.130` (must match crates/web/Cargo.toml).

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, exit},
};

fn run(cmd: &mut Command) {
    let ok = cmd.status().unwrap_or_else(|e| panic!("failed to start {cmd:?}: {e}")).success();
    if !ok {
        exit(1);
    }
}

fn build_web(root: &Path, release: bool) {
    let profile = if release { "release" } else { "debug" };
    let mut cargo = Command::new(env!("CARGO"));
    cargo.current_dir(root).args(["build", "-p", "web", "--target", "wasm32-unknown-unknown"]);
    if release {
        cargo.arg("--release");
    }
    run(&mut cargo);

    let web = root.join("crates/web");
    let dist = web.join("dist");
    let _ = fs::remove_dir_all(&dist);
    fs::create_dir_all(&dist).unwrap();
    let wasm = root.join(format!("target/wasm32-unknown-unknown/{profile}/web.wasm"));
    run(Command::new("wasm-bindgen")
        .args(["--target", "web", "--no-typescript", "--out-dir"])
        .arg(&dist)
        .arg(&wasm));
    for f in ["index.html", "style.css"] {
        fs::copy(web.join(f), dist.join(f)).unwrap();
    }
    println!("frontend built into {}", dist.display());
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    let args: Vec<String> = std::env::args().skip(1).collect();
    let release = args.iter().any(|a| a == "--release");
    match args.first().map(String::as_str) {
        Some("web") => build_web(&root, release),
        Some("run") => {
            build_web(&root, release);
            let mut cargo = Command::new(env!("CARGO"));
            cargo.current_dir(&root).args(["run", "-p", "server"]);
            if release {
                cargo.arg("--release");
            }
            run(&mut cargo);
        }
        Some("publish") => publish(&root),
        Some("deploy") => deploy(&root),
        _ => {
            eprintln!("usage: cargo xtask <web|run|publish|deploy> [--release]");
            exit(2);
        }
    }
}

/// Areas and historical basemaps included in the published site.
const PUBLISH_AREAS: &str = "vg-1935";
const PUBLISH_ORTHO: &str = "60,75,95,01,05";
/// Printed historical maps (`stitch histmap-tiles`).
const PUBLISH_HISTMAPS: &str = "ekokarta-1935";
/// The deployed `ortho-proxy` Cloudflare Worker.
const ORTHO_URL: &str = "https://historic-maps-ortho.historic-maps.workers.dev/{year}/{z}/{x}/{y}.jpg";

fn publish(root: &Path) {
    let site = root.join("site");
    build_web(root, true);
    // Maps, photo indexes and maps.json (the frontend's switch into static mode).
    run(Command::new(env!("CARGO")).current_dir(root).args([
        "run",
        "--release",
        "-p",
        "stitch",
        "--",
        "publish",
        "--areas",
        PUBLISH_AREAS,
        "--ortho",
        PUBLISH_ORTHO,
        // Served live at full resolution by the ortho-proxy worker.
        "--ortho-url",
        ORTHO_URL,
        "--histmaps",
        PUBLISH_HISTMAPS,
        "--out",
    ]).arg(&site));
    for entry in fs::read_dir(root.join("crates/web/dist")).unwrap() {
        let path = entry.unwrap().path();
        fs::copy(&path, site.join(path.file_name().unwrap())).unwrap();
    }
    fs::write(site.join(".nojekyll"), "").unwrap();
    println!("static site ready in {}", site.display());
}

/// Commits `site/` as a single fresh commit and force-pushes it to `gh-pages`, so old map
/// versions don't pile up in the repository's history.
fn deploy(root: &Path) {
    let site = root.join("site");
    assert!(site.join("maps.json").exists(), "run `cargo xtask publish` first");
    let remote = String::from_utf8(Command::new("git").current_dir(root).args(["remote", "get-url", "origin"]).output().unwrap().stdout).unwrap();
    let git = |args: &[&str]| {
        let mut c = Command::new("git");
        c.current_dir(&site).args(args);
        run(&mut c);
    };
    let _ = fs::remove_dir_all(site.join(".git"));
    git(&["init", "-q", "-b", "gh-pages"]);
    git(&["add", "-A"]);
    let message = std::env::var("DEPLOY_MESSAGE").unwrap_or_else(|_| "Publish site".into());
    git(&["commit", "-q", "-m", &message]);
    git(&["push", "-q", "--force", remote.trim(), "gh-pages"]);
    fs::remove_dir_all(site.join(".git")).unwrap();
    println!("pushed site/ to {} (gh-pages)", remote.trim());
}
