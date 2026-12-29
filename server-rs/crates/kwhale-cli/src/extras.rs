//! Helper commands carried over from `release/kwhale`: `apk`, `desktop`, `agent`, `env`.

use std::fs;
use std::path::Path;

use anyhow::{Result, bail};

use crate::config::write_file_atomic;

pub fn cmd_apk(project_dir: &Path) -> Result<()> {
    let apk = project_dir.join("android/kwhale-client.apk");
    if !apk.is_file() {
        bail!("APK not found: {}", apk.display());
    }
    println!("Android client (APK): {}", apk.display());
    println!("  Install: adb install \"{}\"", apk.display());
    Ok(())
}

pub fn cmd_desktop(project_dir: &Path) -> Result<()> {
    let flatpak = project_dir.join("desktop/kwhale-desktop.flatpak");
    if !flatpak.is_file() {
        bail!("Desktop Flatpak bundle not found: {}", flatpak.display());
    }
    println!("Desktop client (Flatpak, Slint UI): {}", flatpak.display());
    println!(
        "  Install: flatpak install --user \"{}\"",
        flatpak.display()
    );
    println!("  Run:     flatpak run org.dueattendant149.Kwhale");
    Ok(())
}

pub fn cmd_agent() {
    println!("Agent layer (agent/): portable LLM skills + playlist parsers + MCP");
    println!(
        "  Setup:  cd agent && python3 -m venv .venv && .venv/bin/pip install -e '.[dev,fallback]'"
    );
    println!("  Tests:  cd agent && .venv/bin/python -m pytest tests -q");
    println!("  MCP:    cd agent && .venv/bin/python -m kwhale_agent.mcp_server");
    println!(
        "  Skills: agent/skills/ (kwhale-api, kwhale-ops, kwhale-codebase, kwhale-connectors, kwhale-proxy)"
    );
}

pub fn cmd_env(project_dir: &Path) -> Result<()> {
    let env_path = project_dir.join(".env");
    if env_path.exists() {
        println!("{} already exists — not overwriting.", env_path.display());
        return Ok(());
    }
    let example = project_dir.join(".env.example");
    if !example.is_file() {
        bail!(
            "template not found: {} (use `kwhale init && kwhale apply` instead)",
            example.display()
        );
    }
    let body = fs::read_to_string(&example)?;
    write_file_atomic(&env_path, &body, true)?;
    println!(
        "Created {} (mode 0600) from {}",
        env_path.display(),
        example.display()
    );
    println!("Fill secrets (JWT_SECRET, ACCOUNTS_ENC_KEY, SEED_PASSWORD) before starting.");
    Ok(())
}
