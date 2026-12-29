//! Live subset of `app/services/soulseek_client.py` (per Q1):
//! safe local file discovery (no globbing) and log-only startup transfer reconcile.

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::Value;

const TERMINAL_TRANSFER_ERRORS: &[&str] = &[
    "Errored",
    "Cancelled",
    "Failed",
    "TimedOut",
    "Rejected",
    "Aborted",
];

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReconcileCounts {
    pub total: usize,
    pub succeeded: usize,
    pub failed: usize,
    pub active: usize,
}

fn collect_transfers<'a>(obj: &'a Value, out: &mut Vec<&'a Value>) {
    match obj {
        Value::Object(map) => {
            if map.contains_key("filename")
                && map.contains_key("state")
                && map.contains_key("username")
            {
                out.push(obj);
            }
            for v in map.values() {
                collect_transfers(v, out);
            }
        }
        Value::Array(arr) => {
            for item in arr {
                collect_transfers(item, out);
            }
        }
        _ => {}
    }
}

fn scan_dir(
    root: &Path,
    base: &str,
    base_low: &str,
    prefix_low: &str,
    size: Option<u64>,
) -> Vec<PathBuf> {
    if !root.is_dir() {
        return Vec::new();
    }
    let mut exact_name = Vec::new();
    let mut ci_name = Vec::new();
    let mut prefix_size = Vec::new();
    let mut stack = vec![root.to_path_buf()];

    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            if !path.is_file() {
                continue;
            }
            let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if fname == base {
                exact_name.push(path);
            } else {
                let flow = fname.to_lowercase();
                if flow == base_low {
                    ci_name.push(path);
                } else if let Some(target_sz) = size
                    && !prefix_low.is_empty()
                    && flow.starts_with(prefix_low)
                    && entry.metadata().is_ok_and(|m| m.len() == target_sz)
                {
                    prefix_size.push(path);
                }
            }
        }
    }

    if !exact_name.is_empty() {
        exact_name
    } else if !ci_name.is_empty() {
        ci_name
    } else {
        prefix_size
    }
}

/// Locate a completed slskd download on disk safely (handles `[` `]` `*` `?`).
///
/// Prefers `<downloads_dir>/<username>/`, then falls back to scanning `<downloads_dir>`.
pub fn locate_local_file(
    username: &str,
    filename: &str,
    size: Option<u64>,
    downloads_dir: &Path,
) -> Option<PathBuf> {
    if !downloads_dir.is_dir() {
        return None;
    }
    let norm_remote = filename.replace('\\', "/");
    let base = norm_remote.rsplit('/').next().unwrap_or("");
    let base_low = base.to_lowercase();
    let prefix_low = if base_low.chars().count() >= 40 {
        let end = base_low
            .char_indices()
            .nth(40)
            .map(|(i, _)| i)
            .unwrap_or(base_low.len());
        &base_low[..end]
    } else {
        ""
    };

    let mut candidates = if !username.is_empty() {
        let user_dir = downloads_dir.join(username);
        if user_dir.is_dir() {
            scan_dir(&user_dir, base, &base_low, prefix_low, size)
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    if candidates.is_empty() {
        candidates = scan_dir(downloads_dir, base, &base_low, prefix_low, size);
    }
    if candidates.is_empty() {
        return None;
    }

    if let Some(target) = size {
        for p in &candidates {
            if std::fs::metadata(p).is_ok_and(|m| m.len() == target) {
                return Some(p.clone());
            }
        }
        return candidates.into_iter().min_by_key(|p| {
            std::fs::metadata(p)
                .map(|m| m.len().abs_diff(target))
                .unwrap_or(u64::MAX)
        });
    }
    candidates.into_iter().next()
}

/// Log-only inspection of slskd download transfers on worker startup.
pub async fn reconcile_transfers(
    api_base_url: &str,
    api_key: &str,
    http: &reqwest::Client,
) -> ReconcileCounts {
    let base = api_base_url.trim_end_matches('/');
    if base.is_empty() {
        return ReconcileCounts::default();
    }
    let mut req = http
        .get(format!("{base}/transfers/downloads"))
        .timeout(Duration::from_secs(15));
    if !api_key.is_empty() {
        req = req.header("X-API-Key", api_key);
    }
    let Ok(resp) = req.send().await else {
        return ReconcileCounts::default();
    };
    if !resp.status().is_success() {
        return ReconcileCounts::default();
    }
    let Ok(data) = resp.json::<Value>().await else {
        return ReconcileCounts::default();
    };
    let mut transfers = Vec::new();
    collect_transfers(&data, &mut transfers);
    let mut counts = ReconcileCounts {
        total: transfers.len(),
        ..ReconcileCounts::default()
    };
    for tr in transfers {
        let state = tr.get("state").and_then(Value::as_str).unwrap_or("");
        if state.contains("Succeeded") {
            counts.succeeded += 1;
        } else if TERMINAL_TRANSFER_ERRORS.iter().any(|t| state.contains(t)) {
            counts.failed += 1;
        } else {
            counts.active += 1;
        }
    }
    tracing::info!(?counts, "slskd reconcile");
    counts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locate_local_file_handles_glob_metachars_and_size() {
        let root =
            std::env::temp_dir().join(format!("kwhale_slsk_loc_{}", uuid::Uuid::new_v4().simple()));
        let user_dir = root.join("alice").join("album [2025] *?");
        let other_dir = root.join("bob");
        std::fs::create_dir_all(&user_dir).unwrap();
        std::fs::create_dir_all(&other_dir).unwrap();

        let target_name = "01 - Track [Explicit]*?.flac";
        let f_alice = user_dir.join(target_name);
        let f_bob = other_dir.join(target_name);
        std::fs::write(&f_alice, vec![1_u8; 1200]).unwrap();
        std::fs::write(&f_bob, vec![2_u8; 800]).unwrap();

        let found = locate_local_file(
            "alice",
            &format!("Music\\album [2025] *?\\{target_name}"),
            Some(1200),
            &root,
        )
        .expect("must find alice file");
        assert_eq!(found, f_alice);

        // Fallback to global scan when user dir doesn't contain file.
        let found_fb = locate_local_file("charlie", target_name, Some(800), &root)
            .expect("must find fallback file");
        assert_eq!(found_fb, f_bob);

        let _ = std::fs::remove_dir_all(&root);
    }
}
