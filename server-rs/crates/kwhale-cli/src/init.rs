//! `kwhale init` wizard (interactive and `--non-interactive`) creating `kwhale.toml`
//! and copy-paste snippets for user-managed external HTTP/API services.

use std::io::{self, Write};
use std::path::Path;

use anyhow::{Result, bail};

use crate::config::{DEFAULT_CONFIG_FILE, KwhaleConfig, write_file_atomic};
use crate::render::render_external_snippets;

/// Options accepted by `kwhale init`.
#[derive(Debug, Clone, Default)]
pub struct InitOptions {
    pub non_interactive: bool,
    pub force: bool,
    pub access_mode: Option<String>,
    pub public_url: Option<String>,
    pub admin_email: Option<String>,
    pub admin_username: Option<String>,
    pub admin_password: Option<String>,
    pub replacement: Option<bool>,
    pub embeddings_url: Option<String>,
    pub proxy_default: Option<String>,
    pub deepseek_api_key: Option<String>,
    pub stack: Option<String>,
}

fn prompt_line(label: &str, default: &str) -> Result<String> {
    if default.is_empty() {
        print!("{label}: ");
    } else {
        print!("{label} [{default}]: ");
    }
    io::stdout().flush()?;
    let mut buf = String::new();
    io::stdin().read_line(&mut buf)?;
    let trimmed = buf.trim();
    if trimmed.is_empty() {
        Ok(default.to_owned())
    } else {
        Ok(trimmed.to_owned())
    }
}

fn prompt_bool(label: &str, default: bool) -> Result<bool> {
    let hint = if default { "Y/n" } else { "y/N" };
    let raw = prompt_line(&format!("{label} ({hint})"), "")?;
    if raw.is_empty() {
        return Ok(default);
    }
    Ok(matches!(
        raw.to_ascii_lowercase().as_str(),
        "y" | "yes" | "1" | "true"
    ))
}

/// Run `kwhale init` inside `project_dir`.
pub fn cmd_init(project_dir: &Path, opts: &InitOptions) -> Result<()> {
    let config_path = project_dir.join(DEFAULT_CONFIG_FILE);
    if config_path.exists() && !opts.force {
        bail!(
            "{} already exists (pass --force to overwrite)",
            config_path.display()
        );
    }

    let mut cfg = KwhaleConfig::new_with_generated_secrets();
    let generated_admin_password = cfg.admin.password.clone();

    if let Some(stack) = &opts.stack {
        cfg.project.stack = stack.trim().to_ascii_lowercase();
    }

    if opts.non_interactive {
        if let Some(mode) = &opts.access_mode {
            cfg.access.mode = mode.trim().to_ascii_lowercase();
        }
        if let Some(url) = &opts.public_url {
            cfg.access.public_url = url.trim().trim_end_matches('/').to_owned();
        } else if cfg.access.mode == "domain" {
            cfg.access.public_url = "https://music.example.com".to_owned();
        } else {
            cfg.access.public_url = cfg.local_api_base_url();
        }
        if let Some(u) = &opts.admin_username {
            cfg.admin.username = u.trim().to_owned();
        }
        if let Some(e) = &opts.admin_email {
            cfg.admin.email = e.trim().to_owned();
        }
        if let Some(p) = &opts.admin_password
            && !p.trim().is_empty()
        {
            cfg.admin.password = p.trim().to_owned();
        }
        if let Some(rep) = opts.replacement {
            cfg.replacement.enabled = rep;
        }
        if let Some(emb) = &opts.embeddings_url {
            cfg.external.giga_embeddings_url = emb.trim().to_owned();
        }
        if let Some(px) = &opts.proxy_default {
            let trimmed = px.trim();
            cfg.proxies.default = trimmed.to_owned();
            cfg.proxies.enabled = !trimmed.is_empty() && trimmed != "direct";
        }
        if let Some(dk) = &opts.deepseek_api_key {
            cfg.external.deepseek_api_key = dk.trim().to_owned();
        }
    } else {
        println!("KWhale v3 setup wizard (creates {DEFAULT_CONFIG_FILE} with mode 0600)");
        println!(
            "External HTTP/API services (Caddy/TLS, embeddings, proxies, DeepSeek) remain user-managed;"
        );
        println!("copy-paste snippets will be written under generated/external/.\n");

        let mode_default = opts.access_mode.as_deref().unwrap_or("localhost");
        cfg.access.mode =
            prompt_line("Access mode (localhost/domain)", mode_default)?.to_ascii_lowercase();
        let url_default = if let Some(u) = &opts.public_url {
            u.clone()
        } else if cfg.access.mode == "domain" {
            "https://music.example.com".to_owned()
        } else {
            cfg.local_api_base_url()
        };
        cfg.access.public_url = prompt_line("Public URL", &url_default)?
            .trim_end_matches('/')
            .to_owned();

        cfg.admin.username = prompt_line(
            "Admin username",
            opts.admin_username.as_deref().unwrap_or("admin"),
        )?;
        cfg.admin.email = prompt_line(
            "Admin email",
            opts.admin_email.as_deref().unwrap_or("admin@example.com"),
        )?;
        let pw_input = prompt_line(
            "Admin password (leave empty to keep auto-generated secret)",
            opts.admin_password.as_deref().unwrap_or(""),
        )?;
        if !pw_input.is_empty() {
            cfg.admin.password = pw_input;
        }

        cfg.replacement.enabled = prompt_bool(
            "Enable replacement worker profile (slskd + GigaAM)",
            opts.replacement.unwrap_or(false),
        )?;
        cfg.external.giga_embeddings_url = prompt_line(
            "External embeddings URL (optional, e.g. http://127.0.0.1:8096/v1/embeddings)",
            opts.embeddings_url.as_deref().unwrap_or(""),
        )?;
        let proxy = prompt_line(
            "Default outbound proxy URL (optional, e.g. socks5h://127.0.0.1:2080)",
            opts.proxy_default.as_deref().unwrap_or(""),
        )?;
        cfg.proxies.default = proxy.clone();
        cfg.proxies.enabled = !proxy.is_empty() && proxy != "direct";
        cfg.external.deepseek_api_key = prompt_line(
            "DeepSeek API key (optional, for LLM prompt mixes)",
            opts.deepseek_api_key.as_deref().unwrap_or(""),
        )?;
    }

    cfg.validate()?;
    cfg.save_0600(&config_path)?;

    let snippets = render_external_snippets(&cfg);
    for (rel, body) in &snippets {
        write_file_atomic(&project_dir.join(rel), body, false)?;
    }

    println!("Created {} (mode 0600)", config_path.display());
    println!(
        "Wrote {} external integration snippet(s) under generated/external/",
        snippets.len()
    );
    if cfg.admin.password == generated_admin_password {
        println!(
            "Generated admin password stored in {} under [admin].password (keep it safe).",
            DEFAULT_CONFIG_FILE
        );
    }
    println!("\nNext steps:");
    println!("  1. Review {DEFAULT_CONFIG_FILE} and generated/external/README.md");
    println!("  2. Preview deployment plan: kwhale apply --dry-run");
    println!("  3. Apply configuration:     kwhale apply");
    println!("  4. Start stack & verify:    kwhale up && kwhale doctor");
    Ok(())
}
