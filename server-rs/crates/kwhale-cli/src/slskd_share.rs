//! Native Rust port of `scripts/sync_slskd_share.py` (hardlinked FLAC showcase for slskd).

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::Serialize;

use crate::compose::{ComposeCmd, load_optional_cfg};

const SERVICE_DIRS: [&str; 5] = [
    "_incoming",
    "_orphaned",
    "_transcode",
    "_failed",
    "_dropbox",
];

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct SyncShareStats {
    pub selected: usize,
    pub linked: usize,
    pub existing: usize,
    pub skipped: usize,
}

#[cfg(unix)]
fn same_filesystem(a: &Path, b: &Path) -> Result<bool> {
    use std::os::unix::fs::MetadataExt;
    Ok(fs::metadata(a)?.dev() == fs::metadata(b)?.dev())
}

#[cfg(not(unix))]
fn same_filesystem(_a: &Path, _b: &Path) -> Result<bool> {
    Ok(true)
}

#[cfg(unix)]
fn same_inode(a: &Path, b: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    match (fs::metadata(a), fs::metadata(b)) {
        (Ok(ma), Ok(mb)) => ma.ino() == mb.ino(),
        _ => false,
    }
}

#[cfg(not(unix))]
fn same_inode(_a: &Path, _b: &Path) -> bool {
    false
}

fn collect_flac_from_fs(music_dir: &Path, limit: usize) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut stack = vec![music_dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        let mut children: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        children.sort();
        let mut subdirs = Vec::new();
        for p in children {
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            if p.is_dir() {
                if dir == music_dir && SERVICE_DIRS.contains(&name.as_str()) {
                    continue;
                }
                subdirs.push(p);
            } else if p.is_file()
                && p.extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("flac"))
            {
                found.push(p);
                if found.len() >= limit {
                    return found;
                }
            }
        }
        // Push reversed so popped order stays sorted ascending.
        subdirs.reverse();
        stack.extend(subdirs);
    }
    found
}

fn query_flac_from_db(project_dir: &Path, limit: usize) -> Result<Vec<String>> {
    let cfg = load_optional_cfg(project_dir);
    let compose = ComposeCmd::detect(project_dir, cfg.as_ref())?;
    let sql = format!(
        "SELECT ts.file_path \
         FROM track_quality tq \
         JOIN track_sources ts ON ts.track_id = tq.track_id AND ts.connector = 'local' AND ts.available = TRUE \
         WHERE tq.tier = 6 AND tq.codec = 'flac' AND tq.error IS NULL \
           AND lower(ts.file_path) LIKE '%.flac' \
           AND ts.file_path NOT LIKE '%/_incoming/%' \
           AND ts.file_path NOT LIKE '%/_orphaned/%' \
           AND ts.file_path NOT LIKE '%/_transcode/%' \
           AND ts.file_path NOT LIKE '%/_failed/%' \
           AND ts.file_path NOT LIKE '%/_dropbox/%' \
         ORDER BY tq.bitrate_kbps DESC NULLS LAST, md5(tq.track_id::text) \
         LIMIT {limit};"
    );
    let out = compose.exec_postgres_with_stdin(
        "psql -U \"${POSTGRES_USER:-kwhale}\" -d \"${POSTGRES_DB:-kwhale}\" -At",
        sql.as_bytes(),
    )?;
    if !out.status.success() {
        bail!(
            "psql query failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_owned)
        .collect())
}

/// Synchronize hardlinked FLAC files from `music_dir` to `share_dir`.
pub fn sync_share(
    project_dir: &Path,
    music_dir: &Path,
    share_dir: &Path,
    limit: usize,
    use_db: bool,
    dry_run: bool,
) -> Result<SyncShareStats> {
    let music_dir = fs::canonicalize(music_dir)
        .with_context(|| format!("music_dir does not exist: {}", music_dir.display()))?;
    fs::create_dir_all(share_dir)
        .with_context(|| format!("failed to create share_dir {}", share_dir.display()))?;
    let share_dir = fs::canonicalize(share_dir)?;

    if !same_filesystem(&music_dir, &share_dir)? {
        bail!(
            "music_dir ({}) and share_dir ({}) are on different filesystems; cannot create hardlinks",
            music_dir.display(),
            share_dir.display()
        );
    }

    let mut candidates = Vec::new();
    if use_db && let Ok(paths) = query_flac_from_db(project_dir, limit * 2) {
        for cpath in paths {
            let hp = if let Some(rel) = cpath.strip_prefix("/data/music/") {
                music_dir.join(rel)
            } else {
                PathBuf::from(cpath)
            };
            if hp.is_file()
                && hp
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("flac"))
            {
                candidates.push(hp);
            }
            if candidates.len() >= limit {
                break;
            }
        }
    }
    if candidates.is_empty() {
        candidates = collect_flac_from_fs(&music_dir, limit);
    }

    let mut stats = SyncShareStats {
        selected: candidates.len(),
        linked: 0,
        existing: 0,
        skipped: 0,
    };
    for src in candidates {
        let Ok(canon_src) = fs::canonicalize(&src) else {
            stats.skipped += 1;
            continue;
        };
        let Ok(rel) = canon_src.strip_prefix(&music_dir) else {
            stats.skipped += 1;
            continue;
        };
        if let Some(first) = rel.components().next()
            && SERVICE_DIRS.contains(&first.as_os_str().to_string_lossy().as_ref())
        {
            stats.skipped += 1;
            continue;
        }
        let dst = share_dir.join(rel);
        if dst.exists() {
            if same_inode(&canon_src, &dst) {
                stats.existing += 1;
            } else {
                stats.skipped += 1;
            }
            continue;
        }
        if !dry_run {
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::hard_link(&canon_src, &dst).with_context(|| {
                format!(
                    "failed to hardlink {} -> {}",
                    canon_src.display(),
                    dst.display()
                )
            })?;
        }
        stats.linked += 1;
    }

    Ok(stats)
}

pub fn cmd_sync_slskd_share(
    project_dir: &Path,
    music_dir: Option<&Path>,
    share_dir: Option<&Path>,
    limit: usize,
    no_db: bool,
    dry_run: bool,
) -> Result<()> {
    let cfg = load_optional_cfg(project_dir);
    let data_dir = project_dir.join(
        cfg.as_ref()
            .map(|c| c.project.data_dir.as_str())
            .unwrap_or("./data"),
    );
    let music = music_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(|| data_dir.join("music"));
    let share = share_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(|| data_dir.join("slskd-share"));
    let stats = sync_share(project_dir, &music, &share, limit, !no_db, dry_run)?;
    println!("slskd-share sync: {}", serde_json::to_string(&stats)?);
    Ok(())
}
