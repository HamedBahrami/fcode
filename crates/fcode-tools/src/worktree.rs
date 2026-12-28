// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Furkan Köykıran

//! Conflict-safe git worktree lifecycle.
//!
//! Repository discovery uses `gix`; creating/removing worktrees stays on the
//! system `git` CLI because it is a complex write with lock handling.

use std::ffi::{OsStr, OsString};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use sha2::{Digest, Sha256};

use crate::error::ToolsError;

/// Builtin diff drivers only: never execute `diff.external` or `diff.*.textconv`
/// commands from repository configuration when building a reviewable patch.
/// Rename detection is off so every new path in the patch carries its own
/// `new file mode` header: a metadata-only rename patch would otherwise hide
/// a symlink or submodule entry from the patch validator.
const DIFF_SAFETY: &[&str] = &[
    "--no-ext-diff",
    "--no-textconv",
    "--no-color",
    "--no-renames",
];

#[cfg(windows)]
const NULL_DEV: &str = "NUL";
#[cfg(not(windows))]
const NULL_DEV: &str = "/dev/null";

/// Lifecycle state reported for a listed worktree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorktreeState {
    /// Readable worktree on its branch.
    Ready,
    /// Readable worktree with a detached `HEAD`.
    Detached,
    /// Path is missing or pruned; only the branch or administrative entry remains.
    Stale,
    /// Worktree path exists but git cannot inspect it.
    Unreadable,
}

impl WorktreeState {
    /// Stable lowercase state name used in JSON output.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::Detached => "detached",
            Self::Stale => "stale",
            Self::Unreadable => "unreadable",
        }
    }

    /// Whether `git status` and `git rev-parse` succeeded for this state.
    #[must_use]
    pub fn is_readable(self) -> bool {
        matches!(self, Self::Ready | Self::Detached)
    }
}

/// One managed worktree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Worktree {
    /// Short name.
    pub name: String,
    /// Absolute path.
    pub path: PathBuf,
    /// Branch created for the worktree, or empty when detached.
    pub branch: String,
    /// Whether the worktree is on a detached `HEAD`.
    pub detached: bool,
}

/// Inspection result for one managed worktree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorktreeInspection {
    /// Short name.
    pub name: String,
    /// Absolute worktree path.
    pub path: PathBuf,
    /// `fcode/<name>` branch, or empty when detached.
    pub branch: String,
    /// Whether the worktree is on a detached `HEAD`.
    pub detached: bool,
    /// Lifecycle state of the worktree.
    pub state: WorktreeState,
    /// Inspection error for stale or unreadable entries.
    pub error: Option<String>,
    /// Whether staged, unstaged, or untracked changes exist.
    pub dirty: bool,
    /// Whether the index differs from `HEAD`.
    pub staged: bool,
    /// Whether the working tree differs from the index.
    pub unstaged: bool,
    /// Whether untracked files exist.
    pub untracked: bool,
    /// Porcelain paths reported by git status.
    pub changed_files: Vec<String>,
    /// Current short commit id.
    pub head: String,
}

/// Reviewable diff and patch for one managed worktree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorktreeDiff {
    /// Short name.
    pub name: String,
    /// Absolute worktree path.
    pub path: PathBuf,
    /// `fcode/<name>` branch, or empty when detached.
    pub branch: String,
    /// Base commit used for the comparison.
    pub base: String,
    /// Whether staged, unstaged, or untracked changes exist.
    pub dirty: bool,
    /// Whether the index differs from `HEAD`.
    pub staged: bool,
    /// Whether the working tree differs from the index.
    pub unstaged: bool,
    /// Whether untracked files exist.
    pub untracked: bool,
    /// Porcelain paths reported by git status.
    pub changed_files: Vec<String>,
    /// Untracked non-file entries skipped while building the patch.
    pub skipped_untracked: Vec<String>,
    /// Diffstat text.
    pub stat: String,
    /// Lossy UTF-8 patch text for display only.
    pub patch: String,
    /// Exact patch bytes, including untracked files.
    pub patch_bytes: Vec<u8>,
    /// Standard base64 encoding of [`Self::patch_bytes`].
    pub patch_base64: String,
    /// `sha256:<hex>` digest of [`Self::patch_bytes`], binding approval to this review.
    pub patch_digest: String,
}

/// Explicit human approval of one reviewed worktree patch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorktreeApproval<'a> {
    /// Whether the human reviewer explicitly approved applying the patch.
    pub approved: bool,
    /// Digest returned with the reviewed diff (`sha256:<hex>`).
    pub patch_digest: Option<&'a str>,
}

/// Result of applying an explicitly approved worktree patch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorktreeApplication {
    /// Short name.
    pub name: String,
    /// Worktree path that supplied the patch.
    pub path: PathBuf,
    /// Branch that supplied the patch.
    pub branch: String,
    /// Whether the patch was applied.
    pub applied: bool,
    /// Files touched by the patch.
    pub changed_files: Vec<String>,
}

/// Worktree lifecycle manager.
#[derive(Debug, Clone)]
pub struct WorktreeManager {
    root: PathBuf,
    base_dir: PathBuf,
}

impl WorktreeManager {
    /// Discover the repository containing `path`.
    ///
    /// # Errors
    ///
    /// Returns [`ToolsError::NotRepository`] when no worktree is found.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ToolsError> {
        let repository = gix::discover(path.as_ref())
            .map_err(|error| ToolsError::NotRepository(error.to_string()))?;
        let workdir = repository
            .workdir()
            .map(Path::to_path_buf)
            .ok_or_else(|| ToolsError::NotRepository("bare repository".to_string()))?;
        let common_dir = canonical_worktree_path(repository.common_dir())
            .unwrap_or_else(|_| repository.common_dir().to_path_buf());
        let root_dir = if common_dir.file_name().and_then(|name| name.to_str()) == Some(".git") {
            common_dir
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or(workdir)
        } else {
            workdir
        };
        let root = canonical_worktree_path(&root_dir)?;
        let base_dir = root
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(".fcode-worktrees");
        Ok(Self { root, base_dir })
    }

    /// Repository root.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Create a worktree on a new `fcode/<name>` branch.
    ///
    /// # Errors
    ///
    /// Returns [`ToolsError::WorktreeConflict`] when the path or branch already
    /// exists, and [`ToolsError::Git`] when git rejects the operation.
    pub fn create(&self, name: &str, base: &str) -> Result<Worktree, ToolsError> {
        validate_name(name)?;
        validate_revision(base)?;
        let path = self.base_dir.join(name);
        if path.exists() {
            return Err(ToolsError::WorktreeConflict(format!(
                "path `{}` is already in use in the shared `.fcode-worktrees` directory; choose another name",
                path.display()
            )));
        }
        let branch = format!("fcode/{name}");
        if self.branch_exists(&branch)? {
            return Err(ToolsError::WorktreeConflict(format!(
                "branch `{branch}` already exists; remove the stale branch or choose another name"
            )));
        }
        std::fs::create_dir_all(&self.base_dir)?;
        let output = git_command(&self.root)
            .args(["worktree", "add", "-b", &branch])
            .arg(&path)
            .arg(base)
            .output()?;
        if !output.status.success() {
            return Err(ToolsError::Git(
                String::from_utf8_lossy(&output.stderr).trim().to_string(),
            ));
        }
        let path = canonical_worktree_path(&path)?;
        Ok(Worktree {
            name: name.to_string(),
            path,
            branch,
            detached: false,
        })
    }

    /// List worktrees created by this manager.
    ///
    /// # Errors
    ///
    /// Returns [`ToolsError::Git`] when git fails.
    pub fn list(&self) -> Result<Vec<Worktree>, ToolsError> {
        let output = git_command(&self.root)
            .args(["worktree", "list", "--porcelain"])
            .output()?;
        if !output.status.success() {
            return Err(ToolsError::Git(
                String::from_utf8_lossy(&output.stderr).trim().to_string(),
            ));
        }
        let text = String::from_utf8_lossy(&output.stdout);
        let mut worktrees = Vec::new();
        let mut path = None;
        let mut branch = None;
        let mut detached = false;
        for line in text.lines().chain(std::iter::once("")) {
            if line.is_empty() {
                if let Some(raw_path) = path.take() {
                    let resolved_path = canonical_worktree_path(Path::new(&raw_path))
                        .unwrap_or_else(|_| PathBuf::from(&raw_path));
                    if let Some(name) = resolved_path.file_name().and_then(|name| name.to_str()) {
                        worktrees.push(Worktree {
                            name: name.to_string(),
                            path: resolved_path,
                            branch: branch.take().unwrap_or_default(),
                            detached,
                        });
                    }
                }
                branch = None;
                detached = false;
                continue;
            }
            if let Some(value) = line.strip_prefix("worktree ") {
                path = Some(value.to_string());
            } else if let Some(value) = line.strip_prefix("branch ") {
                // Strip exactly one `refs/heads/` prefix. A branch whose short
                // name itself starts with `refs/heads/` must stay distinct.
                branch = Some(
                    value
                        .strip_prefix("refs/heads/")
                        .unwrap_or(value)
                        .to_string(),
                );
            } else if line == "detached" {
                detached = true;
            }
        }
        // A pruned stale worktree leaves its `fcode/<name>` branch behind.
        // Keep it visible as a stale managed entry so it can still be removed.
        let branches = git_output(
            &self.root,
            &[
                OsStr::new("for-each-ref"),
                OsStr::new("--format=%(refname:short)"),
                OsStr::new("refs/heads/fcode/"),
            ],
        )
        .unwrap_or_default();
        for branch in branches.lines() {
            let Some(name) = branch.strip_prefix("fcode/") else {
                continue;
            };
            if validate_name(name).is_err() || worktrees.iter().any(|entry| entry.branch == branch)
            {
                continue;
            }
            let path = canonical_worktree_path(&self.base_dir.join(name))
                .unwrap_or_else(|_| self.base_dir.join(name));
            if path.exists() || worktrees.iter().any(|entry| entry.path == path) {
                continue;
            }
            worktrees.push(Worktree {
                name: name.to_string(),
                path,
                branch: branch.to_string(),
                detached: false,
            });
        }
        Ok(worktrees)
    }

    /// Inspect one managed worktree without changing its index.
    ///
    /// # Errors
    ///
    /// Returns [`ToolsError::WorktreeNotFound`] for unmanaged entries.
    pub fn inspect(&self, name: &str) -> Result<WorktreeInspection, ToolsError> {
        let worktree = self.find_managed(name)?;
        Ok(self.inspect_entry(&worktree))
    }

    /// Produce a reviewable diff and patch for one managed worktree.
    ///
    /// The comparison starts at the merge base between the repository root
    /// `HEAD` and the worktree branch, so committed and uncommitted changes
    /// both appear. Untracked files are appended as new-file patches.
    ///
    /// # Errors
    ///
    /// Returns [`ToolsError::WorktreeNotFound`] for unmanaged entries and
    /// [`ToolsError::Git`] when git diff fails.
    pub fn diff(&self, name: &str) -> Result<WorktreeDiff, ToolsError> {
        let worktree = self.find_managed(name)?;
        let inspection = self.inspect_entry(&worktree);
        match inspection.state {
            WorktreeState::Stale => {
                return Err(ToolsError::Git(format!(
                    "worktree `{name}` is stale: {} does not exist",
                    worktree.path.display()
                )));
            }
            WorktreeState::Unreadable => {
                return Err(ToolsError::WorktreeUnreadable(name.to_string()));
            }
            WorktreeState::Ready | WorktreeState::Detached => {}
        }
        let base = self.base_commit(&worktree)?;
        let mut stat_args = vec![OsString::from("diff"), OsString::from("--stat")];
        stat_args.extend(DIFF_SAFETY.iter().map(OsString::from));
        stat_args.extend([OsString::from(&base), OsString::from("--")]);
        let mut stat = git_output(&worktree.path, &os_refs(&stat_args))?;
        let mut patch_args = vec![OsString::from("diff"), OsString::from("--binary")];
        patch_args.extend(DIFF_SAFETY.iter().map(OsString::from));
        patch_args.extend([OsString::from(&base), OsString::from("--")]);
        let mut patch_bytes = git_bytes_output(&worktree.path, &os_refs(&patch_args))?.stdout;
        let untracked_raw = git_bytes_output(
            &worktree.path,
            &[
                OsStr::new("ls-files"),
                OsStr::new("-z"),
                OsStr::new("--others"),
                OsStr::new("--exclude-standard"),
            ],
        )?;
        let untracked: Vec<OsString> = untracked_raw
            .stdout
            .split(|byte| *byte == 0)
            .filter(|bytes| !bytes.is_empty())
            .map(os_string_from_bytes)
            .collect();
        let mut changed_files = {
            let mut args = vec![
                OsString::from("diff"),
                OsString::from("--name-only"),
                OsString::from("-z"),
            ];
            args.extend(DIFF_SAFETY.iter().map(OsString::from));
            args.extend([OsString::from(&base), OsString::from("--")]);
            let output = git_bytes_output(&worktree.path, &os_refs(&args))?;
            output
                .stdout
                .split(|byte| *byte == 0)
                .filter(|bytes| !bytes.is_empty())
                .map(|bytes| String::from_utf8_lossy(bytes).into_owned())
                .collect::<Vec<_>>()
        };
        let mut skipped_untracked = Vec::new();
        for file in &untracked {
            let path = worktree.path.join(file);
            let is_file = match std::fs::symlink_metadata(&path) {
                Ok(meta) if meta.file_type().is_file() => true,
                Ok(meta) if meta.file_type().is_symlink() => {
                    std::fs::metadata(&path).is_ok_and(|target| target.file_type().is_file())
                }
                _ => false,
            };
            if !is_file {
                skipped_untracked.push(file.to_string_lossy().into_owned());
                continue;
            }
            let mut file_stat_args = vec![
                OsString::from("diff"),
                OsString::from("--no-index"),
                OsString::from("--stat"),
            ];
            file_stat_args.extend(DIFF_SAFETY.iter().map(OsString::from));
            file_stat_args.extend([OsString::from("--"), OsString::from(NULL_DEV), file.clone()]);
            let file_stat = git_no_index_diff_output(&worktree.path, &os_refs(&file_stat_args))?;
            if !file_stat.is_empty() {
                stat.push_str(&file_stat);
                if !stat.ends_with('\n') {
                    stat.push('\n');
                }
            }
            let mut file_patch_args = vec![
                OsString::from("diff"),
                OsString::from("--no-index"),
                OsString::from("--binary"),
            ];
            file_patch_args.extend(DIFF_SAFETY.iter().map(OsString::from));
            file_patch_args.extend([OsString::from("--"), OsString::from(NULL_DEV), file.clone()]);
            let file_patch =
                git_no_index_diff_bytes_output(&worktree.path, &os_refs(&file_patch_args))?;
            if !file_patch.is_empty() {
                if !patch_bytes.is_empty() && !patch_bytes.ends_with(b"\n") {
                    patch_bytes.push(b'\n');
                }
                patch_bytes.extend_from_slice(&file_patch);
                if !patch_bytes.ends_with(b"\n") {
                    patch_bytes.push(b'\n');
                }
            }
            changed_files.push(file.to_string_lossy().into_owned());
        }
        changed_files.sort();
        changed_files.dedup();
        skipped_untracked.sort();
        skipped_untracked.dedup();
        let digest = format!("sha256:{:x}", Sha256::digest(&patch_bytes));
        let patch = String::from_utf8_lossy(&patch_bytes).into_owned();
        let patch_base64 = STANDARD.encode(&patch_bytes);
        Ok(WorktreeDiff {
            name: worktree.name,
            path: worktree.path,
            branch: worktree.branch,
            base,
            dirty: inspection.dirty,
            staged: inspection.staged,
            unstaged: inspection.unstaged,
            untracked: inspection.untracked,
            changed_files,
            skipped_untracked,
            stat,
            patch,
            patch_bytes,
            patch_base64,
            patch_digest: digest,
        })
    }

    /// Apply a reviewed worktree patch to the repository root.
    ///
    /// Applying never commits, merges, or force-updates branches. It requires
    /// explicit approval bound to the digest of the patch the human reviewed,
    /// refuses patches that changed since review, and refuses patches that do
    /// not apply cleanly.
    ///
    /// # Errors
    ///
    /// Returns [`ToolsError::WorktreeApprovalRequired`] without explicit
    /// approval or without a reviewed patch digest,
    /// [`ToolsError::WorktreePatchChanged`] when the digest no longer matches,
    /// and [`ToolsError::Git`] for empty or conflicting patches.
    pub fn apply(
        &self,
        name: &str,
        approval: WorktreeApproval<'_>,
    ) -> Result<WorktreeApplication, ToolsError> {
        if !approval.approved || approval.patch_digest.is_none() {
            return Err(ToolsError::WorktreeApprovalRequired(name.to_string()));
        }
        let diff = self.diff(name)?;
        if approval.patch_digest != Some(diff.patch_digest.as_str()) {
            return Err(ToolsError::WorktreePatchChanged(name.to_string()));
        }
        if diff.patch_bytes.is_empty() {
            return Err(ToolsError::Git(format!(
                "worktree `{name}` has no changes to apply"
            )));
        }
        reject_unsafe_patch_entries(&diff.patch_bytes, name)?;
        git_apply(&self.root, &diff.patch_bytes, true)?;
        git_apply(&self.root, &diff.patch_bytes, false)?;
        Ok(WorktreeApplication {
            name: diff.name,
            path: diff.path,
            branch: diff.branch,
            applied: true,
            changed_files: diff.changed_files,
        })
    }

    /// Inspect any listed worktree entry, including the main worktree.
    ///
    /// Missing paths are reported as stale and git failures as unreadable
    /// instead of failing the caller, so a listing stays complete.
    pub fn inspect_entry(&self, worktree: &Worktree) -> WorktreeInspection {
        let base = |state: WorktreeState, error: Option<String>| WorktreeInspection {
            name: worktree.name.clone(),
            path: worktree.path.clone(),
            branch: worktree.branch.clone(),
            detached: worktree.detached,
            state,
            error,
            dirty: false,
            staged: false,
            unstaged: false,
            untracked: false,
            changed_files: Vec::new(),
            head: String::new(),
        };
        if std::fs::symlink_metadata(&worktree.path)
            .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound)
        {
            return base(
                WorktreeState::Stale,
                Some(format!(
                    "worktree path `{}` does not exist",
                    worktree.path.display()
                )),
            );
        }
        let status = match git_output(
            &worktree.path,
            &[
                OsStr::new("status"),
                OsStr::new("--porcelain=v1"),
                OsStr::new("--untracked-files=all"),
            ],
        ) {
            Ok(status) => status,
            Err(error) => {
                return base(WorktreeState::Unreadable, Some(error.to_string()));
            }
        };
        let mut staged = false;
        let mut unstaged = false;
        let mut untracked = false;
        let mut changed_files = Vec::new();
        for line in status.lines() {
            if line.len() < 4 {
                continue;
            }
            let bytes = line.as_bytes();
            let index_status = bytes[0] as char;
            let worktree_status = bytes[1] as char;
            if index_status == '?' && worktree_status == '?' {
                untracked = true;
            } else {
                if index_status != ' ' {
                    staged = true;
                }
                if worktree_status != ' ' {
                    unstaged = true;
                }
            }
            let path = line.get(3..).unwrap_or("").to_string();
            if !path.is_empty() {
                changed_files.push(path);
            }
        }
        let head = git_output(
            &worktree.path,
            &[
                OsStr::new("rev-parse"),
                OsStr::new("--short"),
                OsStr::new("HEAD"),
            ],
        )
        .map(|value| value.trim().to_string())
        .unwrap_or_default();
        let state = if worktree.detached {
            WorktreeState::Detached
        } else {
            WorktreeState::Ready
        };
        WorktreeInspection {
            name: worktree.name.clone(),
            path: worktree.path.clone(),
            branch: worktree.branch.clone(),
            detached: worktree.detached,
            state,
            error: None,
            dirty: staged || unstaged || untracked,
            staged,
            unstaged,
            untracked,
            changed_files,
            head,
        }
    }

    fn find_managed(&self, name: &str) -> Result<Worktree, ToolsError> {
        validate_name(name)?;
        let expected_path = canonical_worktree_path(&self.base_dir.join(name))?;
        let expected_branch = format!("fcode/{name}");
        self.list()?
            .into_iter()
            .find(|worktree| {
                worktree.path == expected_path
                    && (worktree.branch == expected_branch
                        || (worktree.detached && worktree.branch.is_empty()))
            })
            .ok_or_else(|| ToolsError::WorktreeNotFound(name.to_string()))
    }

    fn base_commit(&self, worktree: &Worktree) -> Result<String, ToolsError> {
        let root_head = git_output(&self.root, &[OsStr::new("rev-parse"), OsStr::new("HEAD")])?
            .trim()
            .to_string();
        let worktree_head = git_output(
            &worktree.path,
            &[OsStr::new("rev-parse"), OsStr::new("HEAD")],
        )?
        .trim()
        .to_string();
        let output = git_command(&self.root)
            .args(["merge-base", &root_head, &worktree_head])
            .output()?;
        if output.status.success() {
            let merged = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if !merged.is_empty() {
                return Ok(merged);
            }
        }
        let detail = String::from_utf8_lossy(&output.stderr).trim().to_string();
        Err(ToolsError::Git(if detail.is_empty() {
            format!("no merge base between root HEAD {root_head} and worktree HEAD {worktree_head}")
        } else {
            format!(
                "no merge base between root HEAD {root_head} and worktree HEAD {worktree_head}: {detail}"
            )
        }))
    }

    /// Remove a managed worktree and delete its `fcode/<name>` branch.
    ///
    /// Only worktrees created by this manager are eligible: the path must be
    /// exactly `<base_dir>/<name>` and the branch must be exactly
    /// `fcode/<name>`. The main worktree, a nested repository, or a worktree
    /// that merely shares a basename is never removed.
    ///
    /// The branch is deleted with `git branch -d` so unmerged commits stop the
    /// deletion; `force` opts into `git branch -D` and `worktree remove
    /// --force`.
    ///
    /// A detached `HEAD` that is contained in no branch or tag is reachable
    /// only through this worktree, so removing it without `force` is refused:
    /// garbage collection would drop those commits.
    ///
    /// # Errors
    ///
    /// Returns [`ToolsError::WorktreeNotFound`] for unmanaged entries and
    /// [`ToolsError::Git`] when removal or branch deletion fails.
    pub fn remove(&self, name: &str, force: bool) -> Result<(), ToolsError> {
        let worktree = self.find_managed(name)?;
        let inspection = self.inspect_entry(&worktree);
        match inspection.state {
            WorktreeState::Stale => {}
            WorktreeState::Unreadable if !force => {
                return Err(ToolsError::WorktreeUnreadable(name.to_string()));
            }
            _ if inspection.dirty && !force => {
                return Err(ToolsError::WorktreeDirty(
                    name.to_string(),
                    inspection.changed_files.join(", "),
                ));
            }
            _ => {}
        }
        if inspection.state == WorktreeState::Detached
            && !force
            && let Some(head) = self.unreachable_detached_head(&worktree)?
        {
            return Err(ToolsError::WorktreeDetachedUnreachable(
                name.to_string(),
                head,
            ));
        }
        let branch = if worktree.branch.is_empty() {
            format!("fcode/{name}")
        } else {
            worktree.branch.clone()
        };
        let mut command = git_command(&self.root);
        command.args(["worktree", "remove"]);
        if force || inspection.state == WorktreeState::Stale {
            command.arg("--force");
        }
        let output = command.arg(&worktree.path).output()?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            match inspection.state {
                WorktreeState::Stale => {
                    // The worktree entry may already have been pruned while the
                    // branch survived; prune removes any remaining stale entry.
                    let prune = git_command(&self.root)
                        .args(["worktree", "prune"])
                        .output()?;
                    if !prune.status.success() {
                        return Err(ToolsError::Git(format!(
                            "failed to remove stale worktree `{name}`: {stderr}; prune failed: {}",
                            String::from_utf8_lossy(&prune.stderr).trim()
                        )));
                    }
                }
                WorktreeState::Unreadable if force => {
                    remove_path_force(&worktree.path)?;
                    let prune = git_command(&self.root)
                        .args(["worktree", "prune"])
                        .output()?;
                    if !prune.status.success() {
                        return Err(ToolsError::Git(format!(
                            "removed unreadable worktree `{name}` path but git worktree prune failed: {}",
                            String::from_utf8_lossy(&prune.stderr).trim()
                        )));
                    }
                }
                _ => return Err(ToolsError::Git(stderr)),
            }
        }
        if self.branch_exists(&branch)? {
            let output = git_command(&self.root)
                .args(["branch", if force { "-D" } else { "-d" }, &branch])
                .output()?;
            if !output.status.success() {
                return Err(ToolsError::Git(format!(
                    "worktree removed but branch `{branch}` was kept: {}",
                    String::from_utf8_lossy(&output.stderr).trim()
                )));
            }
        }
        Ok(())
    }

    /// Detached `HEAD` commit id when it is contained in no branch or tag.
    ///
    /// Such a commit is reachable only through this worktree's `HEAD`, so
    /// removing the worktree would let garbage collection drop it. A `HEAD`
    /// git cannot evaluate is treated as unreachable as well: the safe
    /// direction is always to require `force`.
    fn unreachable_detached_head(&self, worktree: &Worktree) -> Result<Option<String>, ToolsError> {
        let Ok(head) = git_output(
            &worktree.path,
            &[OsStr::new("rev-parse"), OsStr::new("HEAD")],
        ) else {
            return Ok(Some("unresolvable HEAD".to_string()));
        };
        let head = head.trim().to_string();
        if head.is_empty() {
            return Ok(Some("unresolvable HEAD".to_string()));
        }
        let output = git_command(&worktree.path)
            .args([
                "for-each-ref",
                &format!("--contains={head}"),
                "--format=%(refname)",
                "refs/heads",
                "refs/tags",
            ])
            .output()?;
        if !output.status.success() {
            return Ok(Some(head));
        }
        let contained = String::from_utf8_lossy(&output.stdout)
            .lines()
            .any(|line| !line.trim().is_empty());
        Ok(if contained { None } else { Some(head) })
    }

    /// Current commit id of a local branch, for rollback safety checks.
    ///
    /// # Errors
    ///
    /// Returns [`ToolsError::Git`] when the branch cannot be resolved.
    pub fn branch_tip(&self, branch: &str) -> Result<String, ToolsError> {
        let output = git_command(&self.root)
            .args(["rev-parse", "--verify", &format!("refs/heads/{branch}")])
            .output()?;
        if !output.status.success() {
            return Err(ToolsError::Git(
                String::from_utf8_lossy(&output.stderr).trim().to_string(),
            ));
        }
        Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
    }

    /// Delete a worktree branch only when its tip still equals `expected_tip`.
    ///
    /// This is for rolling back a just-created branch that has not received
    /// any commits since creation. A branch whose tip advanced is left intact.
    ///
    /// # Errors
    ///
    /// Returns [`ToolsError::Git`] when git rejects the deletion.
    pub fn delete_branch_if_unchanged(
        &self,
        branch: &str,
        expected_tip: &str,
    ) -> Result<bool, ToolsError> {
        if expected_tip.is_empty() || self.branch_tip(branch)? != expected_tip {
            return Ok(false);
        }
        let output = git_command(&self.root)
            .args(["branch", "-D", branch])
            .output()?;
        if !output.status.success() {
            return Err(ToolsError::Git(
                String::from_utf8_lossy(&output.stderr).trim().to_string(),
            ));
        }
        Ok(true)
    }

    fn branch_exists(&self, branch: &str) -> Result<bool, ToolsError> {
        let output = git_command(&self.root)
            .args([
                "show-ref",
                "--verify",
                "--quiet",
                &format!("refs/heads/{branch}"),
            ])
            .output()?;
        Ok(output.status.success())
    }
}

fn os_refs(args: &[OsString]) -> Vec<&OsStr> {
    args.iter().map(OsString::as_os_str).collect()
}

#[cfg(unix)]
fn os_string_from_bytes(bytes: &[u8]) -> OsString {
    use std::os::unix::ffi::OsStringExt;
    OsString::from_vec(bytes.to_vec())
}

#[cfg(not(unix))]
fn os_string_from_bytes(bytes: &[u8]) -> OsString {
    OsString::from(String::from_utf8_lossy(bytes).into_owned())
}

fn git_command(cwd: &Path) -> Command {
    let mut command = Command::new("git");
    command
        .arg("--no-pager")
        .args(["-c", "core.fsmonitor=false"])
        .args(["-c", &format!("core.hooksPath={NULL_DEV}")])
        .arg("-C")
        .arg(cwd)
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_PAGER", "cat")
        .env("PAGER", "cat");
    command
}

fn git_bytes_output(cwd: &Path, args: &[&OsStr]) -> Result<Output, ToolsError> {
    let output = git_command(cwd).args(args).output()?;
    if !output.status.success() {
        return Err(ToolsError::Git(
            String::from_utf8_lossy(&output.stderr).trim().to_string(),
        ));
    }
    Ok(output)
}

fn git_output(cwd: &Path, args: &[&OsStr]) -> Result<String, ToolsError> {
    Ok(String::from_utf8_lossy(&git_bytes_output(cwd, args)?.stdout).into_owned())
}

/// `git diff --no-index` returns status 1 for differences, but also for access
/// errors; an empty stdout with status 1 means git failed to read the file.
fn git_no_index_diff_bytes_output(cwd: &Path, args: &[&OsStr]) -> Result<Vec<u8>, ToolsError> {
    let output = git_command(cwd).args(args).output()?;
    if !output.status.success() && (output.status.code() != Some(1) || output.stdout.is_empty()) {
        return Err(ToolsError::Git(
            String::from_utf8_lossy(&output.stderr).trim().to_string(),
        ));
    }
    Ok(output.stdout)
}

fn git_no_index_diff_output(cwd: &Path, args: &[&OsStr]) -> Result<String, ToolsError> {
    Ok(String::from_utf8_lossy(&git_no_index_diff_bytes_output(cwd, args)?).into_owned())
}

fn git_apply(root: &Path, patch: &[u8], check_only: bool) -> Result<(), ToolsError> {
    let mut command = git_command(root);
    // `--whitespace=nowarn` disables the `apply.whitespace` configuration so
    // git applies exactly the reviewed bytes instead of "fixing" whitespace.
    // `--whitespace=nowarn` disables the `apply.whitespace` configuration so
    // git applies exactly the reviewed bytes instead of "fixing" whitespace.
    command.args(["apply", "--whitespace=nowarn"]);
    if check_only {
        command.arg("--check");
    }
    command
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command.spawn()?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(patch)?;
    }
    let output = child.wait_with_output()?;
    if !output.status.success() {
        return Err(ToolsError::Git(
            String::from_utf8_lossy(&output.stderr).trim().to_string(),
        ));
    }
    Ok(())
}

fn reject_unsafe_patch_entries(patch: &[u8], name: &str) -> Result<(), ToolsError> {
    for line in patch.split(|byte| *byte == b'\n') {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if let Some(mode) = line.strip_prefix(b"new file mode ") {
            let mode = String::from_utf8_lossy(mode);
            let mode = mode.trim();
            if mode == "120000" || mode == "160000" {
                return Err(ToolsError::Git(format!(
                    "refusing worktree `{name}` patch: new file mode {mode} creates a symlink or submodule"
                )));
            }
        }
    }
    Ok(())
}

fn remove_path_force(path: &Path) -> Result<(), ToolsError> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_dir() && !meta.file_type().is_symlink() => {
            std::fs::remove_dir_all(path)?;
        }
        Ok(_) => std::fs::remove_file(path)?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    Ok(())
}

fn canonical_worktree_path(path: &Path) -> Result<PathBuf, ToolsError> {
    let resolved = crate::policy::resolve_path(path)?;
    #[cfg(windows)]
    {
        let text = resolved.to_string_lossy();
        if let Some(stripped) = text.strip_prefix(r"\\?\") {
            return Ok(PathBuf::from(stripped));
        }
    }
    Ok(resolved)
}

fn validate_revision(revision: &str) -> Result<(), ToolsError> {
    let valid = !revision.is_empty()
        && revision.len() <= 128
        && !revision.starts_with('-')
        && !revision.contains("..")
        && !revision.chars().any(char::is_whitespace)
        && revision.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'/' | b'~' | b'^')
        });
    if valid {
        Ok(())
    } else {
        Err(ToolsError::InvalidRevision(revision.to_string()))
    }
}

fn validate_name(name: &str) -> Result<(), ToolsError> {
    if name.is_empty()
        || name.len() > 64
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return Err(ToolsError::InvalidWorktreeName(name.to_string()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn git(root: &Path, args: &[&str]) -> String {
        let output = Command::new("git")
            .arg("-C")
            .arg(root)
            .args(args)
            .env("GIT_AUTHOR_NAME", "fcode")
            .env("GIT_AUTHOR_EMAIL", "fcode@example.test")
            .env("GIT_COMMITTER_NAME", "fcode")
            .env("GIT_COMMITTER_EMAIL", "fcode@example.test")
            .output()
            .expect("git");
        assert!(
            output.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8_lossy(&output.stdout).into_owned()
    }

    fn repo_at(path: &Path) {
        git(path, &["init", "-q"]);
        std::fs::write(path.join("README.md"), "hello\n").expect("file");
        git(path, &["add", "."]);
        git(path, &["commit", "-q", "-m", "initial"]);
    }

    fn repo() -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("main-repo");
        std::fs::create_dir(&root).expect("repo dir");
        repo_at(&root);
        dir
    }

    #[test]
    fn create_list_and_remove_worktrees() {
        let dir = repo();
        let manager = WorktreeManager::open(dir.path().join("main-repo")).expect("manager");
        let worktree = manager.create("feature-a", "HEAD").expect("create");
        assert!(worktree.path.exists());
        assert_eq!(worktree.branch, "fcode/feature-a");
        let listed = manager.list().expect("list");
        assert!(
            listed
                .iter()
                .any(|entry| entry.name == "feature-a" && entry.path == worktree.path)
        );

        assert!(matches!(
            manager.create("feature-a", "HEAD"),
            Err(ToolsError::WorktreeConflict(_))
        ));
        manager.remove("feature-a", true).expect("remove");
        assert!(
            !manager
                .list()
                .expect("list")
                .iter()
                .any(|entry| entry.name == "feature-a")
        );
        assert!(matches!(
            manager.remove("missing", true),
            Err(ToolsError::WorktreeNotFound(_))
        ));
        assert!(matches!(
            manager.create("../escape", "HEAD"),
            Err(ToolsError::InvalidWorktreeName(_))
        ));
    }

    #[test]
    fn remove_never_touches_the_main_or_foreign_worktree() {
        let outer = tempfile::tempdir().expect("tempdir");
        let root = outer.path().join("main-repo");
        std::fs::create_dir(&root).expect("repo dir");
        repo_at(&root);
        let manager = WorktreeManager::open(&root).expect("manager");
        let main_name = "main-repo";
        let main_remove = manager.remove(main_name, true);
        assert!(
            matches!(main_remove, Err(ToolsError::WorktreeNotFound(_))),
            "unexpected main removal result: {main_remove:?}"
        );
        assert!(root.join("README.md").exists());

        let foreign = manager
            .root()
            .parent()
            .expect("parent")
            .join(".fcode-worktrees");
        std::fs::create_dir_all(&foreign).expect("base");
        let foreign_path = foreign.join("foreign");
        git(
            manager.root(),
            &[
                "worktree",
                "add",
                "-b",
                "foreign",
                foreign_path.to_str().expect("path"),
                "HEAD",
            ],
        );
        assert!(matches!(
            manager.remove("foreign", true),
            Err(ToolsError::WorktreeNotFound(_))
        ));
        assert!(foreign_path.exists());
    }

    #[test]
    fn branch_normalization_strips_exactly_one_refs_heads_prefix() {
        let outer = tempfile::tempdir().expect("tempdir");
        let root = outer.path().join("main-repo");
        std::fs::create_dir(&root).expect("repo dir");
        repo_at(&root);
        let manager = WorktreeManager::open(&root).expect("manager");
        let base = manager
            .root()
            .parent()
            .expect("parent")
            .join(".fcode-worktrees");
        std::fs::create_dir_all(&base).expect("base");
        git(&root, &["branch", "refs/heads/fcode/evil", "HEAD"]);
        let foreign = base.join("evil");
        git(
            &root,
            &[
                "worktree",
                "add",
                foreign.to_str().expect("path"),
                "refs/heads/fcode/evil",
            ],
        );
        let listed = manager.list().expect("list");
        let entry = listed
            .iter()
            .find(|entry| entry.path == foreign)
            .expect("foreign worktree listed");
        assert_eq!(
            entry.branch, "refs/heads/fcode/evil",
            "only one refs/heads prefix is stripped"
        );
        assert!(matches!(
            manager.remove("evil", true),
            Err(ToolsError::WorktreeNotFound(_))
        ));
        assert!(foreign.exists());
    }

    #[test]
    fn inspect_and_diff_show_tracked_and_untracked_changes() {
        let dir = repo();
        let manager = WorktreeManager::open(dir.path().join("main-repo")).expect("manager");
        let worktree = manager.create("review", "HEAD").expect("create");
        std::fs::write(worktree.path.join("README.md"), "hello\nupdated\n").expect("write");
        std::fs::write(worktree.path.join("new.txt"), "new file\n").expect("write");

        let inspection = manager.inspect("review").expect("inspect");
        assert!(inspection.dirty);
        assert!(!inspection.staged);
        assert!(inspection.unstaged);
        assert!(inspection.untracked);
        assert!(
            inspection
                .changed_files
                .iter()
                .any(|path| path == "README.md")
        );
        assert!(
            inspection
                .changed_files
                .iter()
                .any(|path| path == "new.txt")
        );

        let diff = manager.diff("review").expect("diff");
        assert!(diff.dirty);
        assert!(diff.patch.contains("updated"));
        assert!(diff.patch.contains("new file"));
        assert!(diff.stat.contains("README.md"));
        assert!(diff.stat.contains("new.txt"));
    }

    #[test]
    fn apply_requires_approval_and_never_merges_or_commits() {
        let dir = repo();
        let manager = WorktreeManager::open(dir.path().join("main-repo")).expect("manager");
        let head_before = git(manager.root(), &["rev-parse", "HEAD"]);
        let worktree = manager.create("apply-me", "HEAD").expect("create");
        std::fs::write(worktree.path.join("README.md"), "hello\nreviewed\n").expect("write");
        std::fs::write(worktree.path.join("untracked.txt"), "new\n").expect("write");
        let diff = manager.diff("apply-me").expect("diff");
        let digest = diff.patch_digest.as_str();

        assert!(matches!(
            manager.apply(
                "apply-me",
                WorktreeApproval {
                    approved: false,
                    patch_digest: Some(digest)
                }
            ),
            Err(ToolsError::WorktreeApprovalRequired(_))
        ));
        assert!(matches!(
            manager.apply(
                "apply-me",
                WorktreeApproval {
                    approved: true,
                    patch_digest: None
                }
            ),
            Err(ToolsError::WorktreeApprovalRequired(_))
        ));
        assert_eq!(
            std::fs::read_to_string(manager.root().join("README.md")).expect("read"),
            "hello\n"
        );

        let application = manager
            .apply(
                "apply-me",
                WorktreeApproval {
                    approved: true,
                    patch_digest: Some(digest),
                },
            )
            .expect("apply");
        assert!(application.applied);
        assert_eq!(
            std::fs::read_to_string(manager.root().join("README.md")).expect("read"),
            "hello\nreviewed\n"
        );
        assert_eq!(
            std::fs::read_to_string(manager.root().join("untracked.txt")).expect("read"),
            "new\n"
        );
        assert_eq!(git(manager.root(), &["rev-parse", "HEAD"]), head_before);
        assert!(git(manager.root(), &["status", "--porcelain"]).contains("README.md"));
    }

    #[test]
    fn teardown_guards_uncommitted_work_until_forced() {
        let dir = repo();
        let manager = WorktreeManager::open(dir.path().join("main-repo")).expect("manager");
        let worktree = manager.create("dirty", "HEAD").expect("create");
        std::fs::write(worktree.path.join("README.md"), "uncommitted\n").expect("write");

        let error = manager.remove("dirty", false).expect_err("dirty guard");
        assert!(matches!(error, ToolsError::WorktreeDirty(_, _)));
        assert!(
            worktree.path.join("README.md").exists(),
            "dirty worktree must survive refused teardown"
        );
        assert!(
            manager
                .list()
                .expect("list")
                .iter()
                .any(|entry| entry.name == "dirty")
        );
        manager.remove("dirty", true).expect("forced remove");
        assert!(!worktree.path.exists());
    }

    #[test]
    fn remove_requires_force_for_detached_head_on_no_branch_or_tag() {
        let dir = repo();
        let manager = WorktreeManager::open(dir.path().join("main-repo")).expect("manager");

        // Detached at a commit a branch still contains: safe without force.
        let saved = manager.create("saved-lane", "HEAD").expect("create");
        git(&saved.path, &["checkout", "-q", "--detach", "HEAD"]);
        manager
            .remove("saved-lane", false)
            .expect("reachable detached head removes without force");

        let stray = manager.create("stray-lane", "HEAD").expect("create");
        git(&stray.path, &["checkout", "-q", "--detach", "HEAD"]);
        std::fs::write(stray.path.join("work.txt"), "stray work\n").expect("write");
        git(&stray.path, &["add", "work.txt"]);
        git(
            &stray.path,
            &["commit", "-q", "-m", "commit on detached head"],
        );
        let head = git(&stray.path, &["rev-parse", "HEAD"]).trim().to_string();

        let error = manager
            .remove("stray-lane", false)
            .expect_err("unreachable detached head needs force");
        match &error {
            ToolsError::WorktreeDetachedUnreachable(name, at) => {
                assert_eq!(name, "stray-lane");
                assert_eq!(at, &head);
            }
            other => panic!("expected WorktreeDetachedUnreachable, got {other:?}"),
        }
        assert!(
            error.to_string().contains("force"),
            "message must name the force escape hatch: {error}"
        );
        assert!(
            stray.path.exists(),
            "refused removal must keep the unreachable work"
        );

        manager.remove("stray-lane", true).expect("forced remove");
        assert!(!stray.path.exists());
    }

    #[test]
    fn open_from_linked_worktree_resolves_main_repository_root() {
        let dir = repo();
        let manager = WorktreeManager::open(dir.path().join("main-repo")).expect("manager");
        let worktree = manager.create("linked", "HEAD").expect("create");
        let from_worktree = WorktreeManager::open(&worktree.path).expect("open linked");
        assert_eq!(from_worktree.root(), manager.root());
    }

    #[test]
    fn unmerged_branch_is_not_force_deleted_by_default() {
        let dir = repo();
        let manager = WorktreeManager::open(dir.path().join("main-repo")).expect("manager");
        let worktree = manager.create("unmerged", "HEAD").expect("create");
        std::fs::write(worktree.path.join("new.txt"), "new\n").expect("write");
        git(&worktree.path, &["add", "new.txt"]);
        git(&worktree.path, &["commit", "-q", "-m", "unmerged work"]);

        let error = manager.remove("unmerged", false).expect_err("safe delete");
        assert!(
            error
                .to_string()
                .contains("branch `fcode/unmerged` was kept"),
            "unexpected error: {error}"
        );
        let branches = git(manager.root(), &["branch", "--list", "fcode/unmerged"]);
        assert!(branches.contains("fcode/unmerged"));
    }

    #[test]
    fn apply_refuses_patch_changed_after_review() {
        let dir = repo();
        let manager = WorktreeManager::open(dir.path().join("main-repo")).expect("manager");
        let worktree = manager.create("stale", "HEAD").expect("create");
        std::fs::write(worktree.path.join("README.md"), "hello\nreviewed\n").expect("write");
        let reviewed = manager.diff("stale").expect("diff");
        let digest = reviewed.patch_digest.as_str();

        std::fs::write(
            worktree.path.join("README.md"),
            "hello\nchanged after review\n",
        )
        .expect("write");
        let error = manager
            .apply(
                "stale",
                WorktreeApproval {
                    approved: true,
                    patch_digest: Some(digest),
                },
            )
            .expect_err("stale approval must be refused");
        assert!(
            matches!(error, ToolsError::WorktreePatchChanged(_)),
            "{error}"
        );
        assert_eq!(
            std::fs::read_to_string(manager.root().join("README.md")).expect("read"),
            "hello\n"
        );

        let current = manager.diff("stale").expect("diff");
        assert_ne!(current.patch_digest, reviewed.patch_digest);
        manager
            .apply(
                "stale",
                WorktreeApproval {
                    approved: true,
                    patch_digest: Some(&current.patch_digest),
                },
            )
            .expect("fresh approval applies");
        assert_eq!(
            std::fs::read_to_string(manager.root().join("README.md")).expect("read"),
            "hello\nchanged after review\n"
        );
    }

    #[test]
    fn diff_generates_applicable_binary_patches_with_builtin_drivers_only() {
        let dir = repo();
        let root = dir.path().join("main-repo");
        std::fs::write(root.join(".gitattributes"), "*.bin diff=trackedbin\n").expect("attributes");
        git(&root, &["add", ".gitattributes"]);
        git(&root, &["commit", "-q", "-m", "diff driver attribute"]);
        let manager = WorktreeManager::open(&root).expect("manager");
        let worktree = manager.create("binary", "HEAD").expect("create");
        let bytes = [0u8, 1, 2, 0, 255];
        std::fs::write(worktree.path.join("tracked.bin"), bytes).expect("binary");
        git(&worktree.path, &["add", "tracked.bin"]);
        git(&worktree.path, &["commit", "-q", "-m", "binary commit"]);
        std::fs::write(worktree.path.join("untracked.bin"), bytes).expect("binary");
        git(
            &worktree.path,
            &["config", "diff.external", "fcode-nonexistent-diff-driver"],
        );
        git(
            &worktree.path,
            &[
                "config",
                "diff.trackedbin.textconv",
                "fcode-nonexistent-textconv",
            ],
        );

        let diff = manager.diff("binary").expect("diff");
        assert_eq!(
            diff.patch.matches("GIT binary patch").count(),
            2,
            "both committed and untracked binary files need literal patches: {}",
            diff.patch
        );
        git_apply(manager.root(), &diff.patch_bytes, true).expect("applicable binary patch");
        git_apply(manager.root(), &diff.patch_bytes, false).expect("apply binary patch");
        assert_eq!(
            std::fs::read(manager.root().join("tracked.bin")).expect("read tracked"),
            bytes
        );
        assert_eq!(
            std::fs::read(manager.root().join("untracked.bin")).expect("read untracked"),
            bytes
        );
    }

    #[test]
    fn diff_parses_untracked_unicode_filenames_and_reports_committed_paths() {
        let dir = repo();
        let manager = WorktreeManager::open(dir.path().join("main-repo")).expect("manager");
        let worktree = manager.create("unicode", "HEAD").expect("create");
        std::fs::write(worktree.path.join("committed.txt"), "committed\n").expect("write");
        git(&worktree.path, &["add", "committed.txt"]);
        git(
            &worktree.path,
            &["commit", "-q", "-m", "commit in worktree"],
        );
        std::fs::write(worktree.path.join("café.txt"), "unicode name\n").expect("write");

        let diff = manager.diff("unicode").expect("diff");
        assert!(
            diff.changed_files
                .iter()
                .any(|path| path == "committed.txt"),
            "committed paths must appear in changed_files: {:?}",
            diff.changed_files
        );
        assert!(
            diff.changed_files.iter().any(|path| path == "café.txt"),
            "untracked unicode paths must not be quoted or dropped: {:?}",
            diff.changed_files
        );
        git_apply(manager.root(), &diff.patch_bytes, true).expect("applicable unicode patch");
        git_apply(manager.root(), &diff.patch_bytes, false).expect("apply unicode patch");
        assert_eq!(
            std::fs::read_to_string(manager.root().join("café.txt")).expect("read unicode"),
            "unicode name\n"
        );
    }

    #[test]
    fn delete_branch_if_unchanged_preserves_advanced_branches() {
        let dir = repo();
        let manager = WorktreeManager::open(dir.path().join("main-repo")).expect("manager");
        let worktree = manager.create("tip", "HEAD").expect("create");
        let initial_tip = manager.branch_tip(&worktree.branch).expect("branch tip");
        std::fs::write(worktree.path.join("new.txt"), "new\n").expect("write");
        git(&worktree.path, &["add", "new.txt"]);
        git(&worktree.path, &["commit", "-q", "-m", "advanced"]);

        assert!(
            !manager
                .delete_branch_if_unchanged(&worktree.branch, &initial_tip)
                .expect("changed branch must be kept")
        );
        assert_eq!(
            manager
                .branch_tip(&worktree.branch)
                .expect("branch still exists"),
            git(&worktree.path, &["rev-parse", "HEAD"]).trim()
        );
    }
    #[test]
    fn apply_preserves_latin1_bytes_and_digests_exact_patch_bytes() {
        let dir = repo();
        let manager = WorktreeManager::open(dir.path().join("main-repo")).expect("manager");
        let worktree = manager.create("latin", "HEAD").expect("create");
        let latin = [b'c', b'a', b'f', 0xe9, b'\n'];
        std::fs::write(worktree.path.join("README.md"), latin).expect("tracked latin1");
        std::fs::write(worktree.path.join("untracked.txt"), latin).expect("untracked latin1");

        let diff = manager.diff("latin").expect("diff");
        assert_eq!(
            diff.patch_digest,
            format!("sha256:{:x}", Sha256::digest(&diff.patch_bytes))
        );
        assert_eq!(
            STANDARD.decode(&diff.patch_base64).expect("patch_base64"),
            diff.patch_bytes
        );

        manager
            .apply(
                "latin",
                WorktreeApproval {
                    approved: true,
                    patch_digest: Some(&diff.patch_digest),
                },
            )
            .expect("apply exact bytes");
        assert_eq!(
            std::fs::read(manager.root().join("README.md")).expect("read tracked"),
            latin
        );
        assert_eq!(
            std::fs::read(manager.root().join("untracked.txt")).expect("read untracked"),
            latin
        );
    }

    // Linux only: APFS on macOS rejects file names that are not valid UTF-8
    // (`Illegal byte sequence`), so this case cannot exist there.
    #[cfg(target_os = "linux")]
    #[test]
    fn apply_preserves_non_utf8_untracked_path() {
        use std::os::unix::ffi::OsStringExt;
        let dir = repo();
        let manager = WorktreeManager::open(dir.path().join("main-repo")).expect("manager");
        let worktree = manager.create("latinpath", "HEAD").expect("create");
        let name = OsString::from_vec(vec![b'c', b'a', b'f', 0xe9, b'.', b't', b'x', b't']);
        std::fs::write(worktree.path.join(&name), b"path bytes\n").expect("write");

        let diff = manager.diff("latinpath").expect("diff");
        manager
            .apply(
                "latinpath",
                WorktreeApproval {
                    approved: true,
                    patch_digest: Some(&diff.patch_digest),
                },
            )
            .expect("apply non utf8 path");
        assert_eq!(
            std::fs::read(manager.root().join(&name)).expect("read non utf8 path"),
            b"path bytes\n"
        );
    }

    #[test]
    fn diff_requires_a_merge_base() {
        let dir = repo();
        let manager = WorktreeManager::open(dir.path().join("main-repo")).expect("manager");
        let worktree = manager.create("orphan", "HEAD").expect("create");
        git(&worktree.path, &["checkout", "-q", "--orphan", "orphan"]);
        std::fs::write(worktree.path.join("orphan.txt"), "orphan\n").expect("write");
        git(&worktree.path, &["add", "orphan.txt"]);
        git(&worktree.path, &["commit", "-q", "-m", "unrelated root"]);
        git(&worktree.path, &["branch", "-M", "fcode/orphan"]);

        let error = manager.diff("orphan").expect_err("no merge base must fail");
        assert!(error.to_string().contains("merge base"), "{error}");
        assert!(manager.root().join("README.md").exists());
    }

    #[test]
    fn diff_skips_untracked_non_file_entries() {
        let dir = repo();
        let manager = WorktreeManager::open(dir.path().join("main-repo")).expect("manager");
        let worktree = manager.create("skip", "HEAD").expect("create");
        std::fs::write(worktree.path.join("normal.txt"), "normal\n").expect("write");
        let embedded = worktree.path.join("embedded");
        std::fs::create_dir(&embedded).expect("embedded dir");
        git(&embedded, &["init", "-q"]);
        std::fs::write(embedded.join("inner.txt"), "inner\n").expect("inner");
        #[cfg(unix)]
        std::os::unix::fs::symlink(manager.root(), worktree.path.join("dirlink"))
            .expect("dir symlink");

        let diff = manager.diff("skip").expect("diff");
        assert!(
            diff.changed_files.iter().any(|path| path == "normal.txt"),
            "{:?}",
            diff.changed_files
        );
        assert!(
            diff.skipped_untracked
                .iter()
                .any(|path| path.starts_with("embedded")),
            "{:?}",
            diff.skipped_untracked
        );
        #[cfg(unix)]
        assert!(
            diff.skipped_untracked.iter().any(|path| path == "dirlink"),
            "{:?}",
            diff.skipped_untracked
        );
        manager
            .apply(
                "skip",
                WorktreeApproval {
                    approved: true,
                    patch_digest: Some(&diff.patch_digest),
                },
            )
            .expect("apply regular files only");
        assert_eq!(
            std::fs::read_to_string(manager.root().join("normal.txt")).expect("normal"),
            "normal\n"
        );
        assert!(!manager.root().join("embedded").exists());
        #[cfg(unix)]
        assert!(!manager.root().join("dirlink").exists());
    }

    #[test]
    fn list_and_remove_handle_detached_stale_and_unreadable_worktrees() {
        let dir = repo();
        let manager = WorktreeManager::open(dir.path().join("main-repo")).expect("manager");

        let detached = manager
            .create("detached-lane", "HEAD")
            .expect("detached create");
        git(&detached.path, &["checkout", "-q", "--detach", "HEAD"]);
        let listed = manager.list().expect("list");
        let entry = listed
            .iter()
            .find(|worktree| worktree.name == "detached-lane")
            .expect("detached worktree must stay listed");
        assert!(entry.detached);
        assert!(entry.branch.is_empty());
        assert_eq!(
            manager.inspect("detached-lane").expect("inspect").state,
            WorktreeState::Detached
        );
        std::fs::write(detached.path.join("detached.txt"), "detached\n").expect("write");
        let diff = manager.diff("detached-lane").expect("diff detached");
        assert!(diff.patch.contains("detached.txt"));
        manager
            .remove("detached-lane", true)
            .expect("remove detached");
        assert!(!detached.path.exists());

        let stale = manager.create("stale-lane", "HEAD").expect("stale create");
        std::fs::remove_dir_all(&stale.path).expect("hand delete");
        assert!(
            manager
                .list()
                .expect("list")
                .iter()
                .any(|w| w.name == "stale-lane")
        );
        assert_eq!(
            manager.inspect("stale-lane").expect("inspect").state,
            WorktreeState::Stale
        );
        manager.remove("stale-lane", true).expect("remove stale");
        assert!(
            !manager
                .list()
                .expect("list")
                .iter()
                .any(|w| w.name == "stale-lane")
        );

        let pruned = manager
            .create("pruned-lane", "HEAD")
            .expect("pruned create");
        std::fs::remove_dir_all(&pruned.path).expect("hand delete");
        git(manager.root(), &["worktree", "prune"]);
        assert!(
            manager
                .list()
                .expect("list")
                .iter()
                .any(|w| w.name == "pruned-lane"),
            "pruned branch must remain visible as stale"
        );
        assert_eq!(
            manager.inspect("pruned-lane").expect("inspect").state,
            WorktreeState::Stale
        );
        manager
            .remove("pruned-lane", false)
            .expect("remove pruned stale branch");
        manager
            .create("pruned-lane", "HEAD")
            .expect("name reusable after stale removal");

        let unreadable = manager.create("unreadable-lane", "HEAD").expect("create");
        std::fs::write(unreadable.path.join(".git"), "not a gitdir\n").expect("corrupt gitfile");
        assert!(
            manager
                .list()
                .expect("list")
                .iter()
                .any(|w| w.name == "unreadable-lane")
        );
        assert_eq!(
            manager.inspect("unreadable-lane").expect("inspect").state,
            WorktreeState::Unreadable
        );
        assert!(matches!(
            manager.diff("unreadable-lane"),
            Err(ToolsError::WorktreeUnreadable(_))
        ));
        assert!(matches!(
            manager.remove("unreadable-lane", false),
            Err(ToolsError::WorktreeUnreadable(_))
        ));
        manager
            .remove("unreadable-lane", true)
            .expect("force remove unreadable");
        assert!(!unreadable.path.exists());
        assert!(
            !manager
                .list()
                .expect("list")
                .iter()
                .any(|w| w.name == "unreadable-lane")
        );
    }

    #[test]
    fn create_accepts_ancestry_revision_syntax() {
        let dir = repo();
        let root = dir.path().join("main-repo");
        std::fs::write(root.join("second.txt"), "second\n").expect("write");
        git(&root, &["add", "second.txt"]);
        git(&root, &["commit", "-q", "-m", "second"]);
        let manager = WorktreeManager::open(&root).expect("manager");
        let tilde = manager.create("tilde", "HEAD~1").expect("HEAD~1");
        let caret = manager.create("caret", "HEAD^").expect("HEAD^");
        assert!(tilde.path.exists());
        assert!(caret.path.exists());
    }

    #[test]
    fn cross_project_name_clash_is_a_clear_conflict() {
        let outer = tempfile::tempdir().expect("tempdir");
        let repo_a = outer.path().join("repo-a");
        std::fs::create_dir(&repo_a).expect("repo a");
        repo_at(&repo_a);
        let repo_b = outer.path().join("repo-b");
        std::fs::create_dir(&repo_b).expect("repo b");
        repo_at(&repo_b);
        let first = WorktreeManager::open(&repo_a).expect("first manager");
        let second = WorktreeManager::open(&repo_b).expect("second manager");
        first.create("shared", "HEAD").expect("first create");
        let error = second
            .create("shared", "HEAD")
            .expect_err("clashing path must conflict");
        assert!(matches!(error, ToolsError::WorktreeConflict(_)), "{error}");
        let text = error.to_string();
        assert!(text.contains(".fcode-worktrees"), "{text}");
        assert!(text.contains("choose another name"), "{text}");
    }

    #[cfg(unix)]
    #[test]
    fn apply_refuses_patch_that_creates_symlink_or_gitlink() {
        let dir = repo();
        let manager = WorktreeManager::open(dir.path().join("main-repo")).expect("manager");
        let worktree = manager.create("escape", "HEAD").expect("create");
        std::os::unix::fs::symlink("/etc/passwd", worktree.path.join("escape-link"))
            .expect("symlink");
        let diff = manager.diff("escape").expect("diff");
        assert!(
            diff.patch.contains("new file mode 120000"),
            "{}",
            diff.patch
        );
        let error = manager
            .apply(
                "escape",
                WorktreeApproval {
                    approved: true,
                    patch_digest: Some(&diff.patch_digest),
                },
            )
            .expect_err("symlink patch must be refused");
        assert!(error.to_string().contains("120000"), "{error}");
        assert!(!manager.root().join("escape-link").exists());

        let gitlink = b"diff --git a/sub b/sub\nnew file mode 160000\nindex 0000000..1111111\n--- /dev/null\n+++ b/sub\n@@ -0,0 +1 @@\n+Subproject commit 1111111111111111111111111111111111111111\n";
        let error = reject_unsafe_patch_entries(gitlink, "lane").expect_err("gitlink refused");
        assert!(error.to_string().contains("160000"), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn apply_refuses_renamed_tracked_symlink() {
        let dir = repo();
        let manager = WorktreeManager::open(dir.path().join("main-repo")).expect("manager");
        std::os::unix::fs::symlink("target.txt", manager.root().join("link.txt"))
            .expect("base symlink");
        git(manager.root(), &["add", "link.txt"]);
        git(manager.root(), &["commit", "-q", "-m", "tracked symlink"]);
        let worktree = manager.create("renamed-link", "HEAD").expect("create");
        git(&worktree.path, &["mv", "link.txt", "moved-link.txt"]);

        let diff = manager.diff("renamed-link").expect("diff");
        assert!(
            diff.patch.contains("new file mode 120000"),
            "rename detection must not hide the symlink mode: {}",
            diff.patch
        );
        let error = manager
            .apply(
                "renamed-link",
                WorktreeApproval {
                    approved: true,
                    patch_digest: Some(&diff.patch_digest),
                },
            )
            .expect_err("symlink rename must be refused");
        assert!(error.to_string().contains("120000"), "{error}");
        assert!(!manager.root().join("moved-link.txt").exists());
    }

    #[test]
    fn apply_preserves_trailing_whitespace_under_apply_whitespace_fix() {
        let dir = repo();
        let manager = WorktreeManager::open(dir.path().join("main-repo")).expect("manager");
        git(manager.root(), &["config", "apply.whitespace", "fix"]);
        let worktree = manager.create("space", "HEAD").expect("create");
        std::fs::write(worktree.path.join("padded.txt"), b"trailing \n").expect("write");

        let diff = manager.diff("space").expect("diff");
        manager
            .apply(
                "space",
                WorktreeApproval {
                    approved: true,
                    patch_digest: Some(&diff.patch_digest),
                },
            )
            .expect("apply exact bytes");
        assert_eq!(
            std::fs::read(manager.root().join("padded.txt")).expect("read padded"),
            b"trailing \n",
            "apply must keep exactly the reviewed bytes regardless of apply.whitespace"
        );
    }

    #[test]
    fn apply_conflict_leaves_root_untouched() {
        let dir = repo();
        let manager = WorktreeManager::open(dir.path().join("main-repo")).expect("manager");
        let worktree = manager.create("conflict", "HEAD").expect("create");
        std::fs::write(worktree.path.join("README.md"), "hello\nworktree\n").expect("write");
        std::fs::write(worktree.path.join("added.txt"), "added\n").expect("write");
        let diff = manager.diff("conflict").expect("diff");
        std::fs::write(manager.root().join("README.md"), "conflicting root\n").expect("root edit");
        let error = manager
            .apply(
                "conflict",
                WorktreeApproval {
                    approved: true,
                    patch_digest: Some(&diff.patch_digest),
                },
            )
            .expect_err("conflict must fail");
        assert!(!error.to_string().is_empty());
        assert_eq!(
            std::fs::read_to_string(manager.root().join("README.md")).expect("root"),
            "conflicting root\n"
        );
        assert!(!manager.root().join("added.txt").exists());
    }

    #[cfg(unix)]
    #[test]
    fn create_disables_repository_hooks() {
        use std::os::unix::fs::PermissionsExt;
        let dir = repo();
        let root = dir.path().join("main-repo");
        let hook = root.join(".git").join("hooks").join("post-checkout");
        std::fs::create_dir_all(hook.parent().expect("hooks dir")).expect("hooks");
        let marker = root.join("hook-ran");
        std::fs::write(
            &hook,
            format!("#!/bin/sh\ntouch '{}'\nexit 1\n", marker.display()),
        )
        .expect("hook");
        let mut permissions = std::fs::metadata(&hook).expect("hook meta").permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&hook, permissions).expect("chmod");
        let manager = WorktreeManager::open(&root).expect("manager");
        let worktree = manager
            .create("hookless", "HEAD")
            .expect("create must not run hooks");
        assert!(!marker.exists());
        assert!(worktree.path.exists());
    }
}
