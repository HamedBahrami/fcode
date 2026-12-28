# ADR 0020: Sandboxed managed worktree git commands

Status: accepted (v1.1.0)

## Context

The daemon runs managed worktree operations with its own privileges: worktree
creation and removal, inspection and status, reviewable patch generation, and
patch application. Repository-controlled `.git/config`, included configuration,
`config.worktree`, `.gitattributes`, and `info/attributes` can define clean,
smudge, and process filters, hooks, merge drivers, textconv or external diff
commands, fsmonitor hooks, pagers/editors, and credential/ssh/gpg helpers. A
sandboxed session can write those shared repository files, so treating them as
operator-owned is not a valid boundary. Running such commands with daemon
privileges crosses the session sandbox.

## Decision

1. **OS sandbox for managed git.** Every managed git invocation runs through
   `fcode-daemon sandbox-exec` with network disabled. `SandboxPolicy` supports
   additional scoped writable roots so the repository root and the managed
   `.fcode-worktrees` directory are writable while writes elsewhere (including
   marker files outside the workspace) are denied by Landlock, Seatbelt, or
   AppContainer. When the helper is unavailable, git-native hardening is still
   applied.
2. **Git-native command suppression.** Managed invocations clear inherited
   `GIT_*` variables, ignore system/global configuration and attributes, disable
   hooks, fsmonitor, pager, editor, ssh/gpg programs, credential helpers,
   aliases, submodule recursion and lazy fetch, and pass
   `--no-ext-diff --no-textconv --no-color --no-renames`. Filter, merge, diff,
   credential, alias, gpg, and submodule command definitions discovered in
   repository, included, and worktree configuration are overridden on the same
   command line, closing the check/use gap for those overrides.
3. **Filtered files fail closed.** Patch generation inspects changed and
   untracked paths with `git check-attr`; a path that requires a filter (such as
   Git LFS) is refused with a clear error instead of producing an unfiltered or
   wrong patch. Negative regression tests assert that clean, smudge, and process
   filter marker files never appear during diff, create, apply, or remove.

## Consequences

- Repository-defined commands cannot execute with daemon rights during managed
  worktree calls.
- Git LFS repositories are not patched automatically; users must convert
  filtered files outside managed worktree review before applying.
- The sandbox helper gains optional `--no-network` and `--rw <path>` arguments
  while preserving the existing `sandbox-exec <workspace> -- <program>` form.
