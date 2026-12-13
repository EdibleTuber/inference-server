# Packager Seat Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the opencode pipeline a seat that can stage and commit a finished task locally, without granting any agent a mutating git verb and without the ability to push.

**Architecture:** One enforcing script (`package.py`) owns every mutating git operation and refuses the known packaging failure modes with a distinct exit code each. One agent (`packager.md`) is allowlisted to run that script and read-only git, and nothing else — `git add`, `git commit`, `git push`, `git branch`, `git checkout`, `git merge` and `gh` appear in no allowlist. The agent supplies judgement (which paths belong together, what the message says); the script makes the dangerous mistakes impossible. This copies the shape of the existing `mutator` seat, which allowlists exactly one script plus read-only git.

**Tech Stack:** Python 3.12.3, stdlib only (no `yaml` — unlike `mutate.py`, nothing here needs it). Tests run under `/opt/llama/manager/venv/bin/python -m pytest` (9.0.2); the system `python3` has no pytest. opencode v2.0.18 agent markdown.

**Spec:** `docs/superpowers/specs/2026-12-02-packager-agent-design.md`

## Global Constraints

- Code and tests live in `~/.config/opencode/scripts/`, which is **not** a git repository. Accepted consequence, recorded in the spec: changes to the enforcing script cannot be reviewed as a diff.
- `package.py` is the security boundary and must not trust its arguments. `editor.md` records that opencode's `external_directory: deny` does **not** confine shell reads, so the script cannot rely on opencode permissions to constrain which repository it touches.
- The script contains no push, fetch, remote, or `gh` call. This is a property of the source, tested by inspecting the source.
- **Every git subprocess goes through one helper that scrubs the environment** (added after Task 1's review): it drops every `GIT_*` variable, then sets `GIT_LITERAL_PATHSPECS=1`, `GIT_CONFIG_NOSYSTEM=1`, `GIT_CONFIG_GLOBAL=/dev/null`, `GIT_CONFIG_SYSTEM=/dev/null`, `GIT_TERMINAL_PROMPT=0`. No task may add a git call that bypasses it. Without this, `GIT_WORK_TREE`+`GIT_DIR` defeats the repo allowlist from outside the process, and `GIT_CONFIG_GLOBAL`+`core.hooksPath` runs arbitrary code on commit.
- **Path validation is structural, not a denylist** (corrected after Task 1's review): `GIT_LITERAL_PATHSPECS=1` stops pathspec magic being interpreted, and each `--paths` entry must name an existing filesystem entry inside the repo or a path `git ls-files` knows. The four-token list (`-A`, `--all`, `.`, `:/`) survives only as a fast explicit refusal, not as the boundary — `git add -- '*'` stages the whole repo and bypasses it.
- Exit codes: `0` commit created; `2` usage error (matching `mutate.py`); `10` repo not allowlisted; `11` invalid or wholesale path; `12` unrelated dirty files; `13` default branch or detached HEAD; `14` secret-looking path; `15` commit failed or HEAD did not move; `16` repository mid-merge or mid-rebase.
- Every test runs against a repository the test itself creates in `tmp_path`. No test touches a real checkout.
- **No task commits `package.py` or its tests** — they live outside git, so the usual TDD commit step is unavailable for them. The two repo-side documents (spec and plan) are committed once, in Task 5's final step, after the seat has been verified working.
- Every rule's test must fail if that rule is deleted from the script. A test that passes against the pre-rule script proves nothing.
- Assert relationships, not literals: on refusal assert `head_before == head_after`; on success assert the staged set equals the `--paths` set. No fixed shas, no commit counts.

## Review Focus

1. **Porcelain quoting.** `git status --porcelain` quotes paths containing spaces, quotes or non-ASCII (`"a b.txt"`, octal escapes). A naive rule-3 parser reads the quoted form, fails to match the named set, and either refuses a legitimate commit or — worse — fails to notice a genuinely unrelated dirty file. This defeats the script's whole purpose. Test added to Task 3.
2. **Repo mid-merge or mid-rebase.** With `.git/MERGE_HEAD` or `.git/rebase-merge` present, a commit concludes an operation the agent did not start. Test added to Task 2.
3. **A named path that is not dirty.** Nothing to stage, so `git commit` either creates an empty commit or fails confusingly. Test added to Task 4.
4. **A path that is a symlink resolving outside the repo.** Staging it can pull in content from elsewhere in the filesystem. Test added to Task 1.
5. **An empty or whitespace-only message file.** Produces a commit with no message, or an opaque git error. Test added to Task 4.

---

### Task 1: Refusal machinery, repo allowlist, path validation

**Files:**
- Create: `~/.config/opencode/scripts/package.py`
- Create: `~/.config/opencode/scripts/tests/test_package.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `class Refusal(Exception)` with attributes `code: int` and `message: str`.
  - `ALLOWED_REPO_ROOTS: tuple[str, ...]` = `("/mnt/secondary/projects", "/mnt/secondary/inference-server")`.
  - `resolve_repo(repo: str) -> Path` — raises `Refusal(10, ...)` unless the resolved path is a git toplevel (`git -C <p> rev-parse --show-toplevel` equals it) **and** is either a direct child of `/mnt/secondary/projects` or has `/mnt/secondary/inference-server` as a path prefix (the prefix form covers worktrees, as `mutator.md`'s `external_directory` does).
  - `normalize_paths(repo: Path, paths: list[str]) -> list[str]` — returns repo-relative POSIX paths; raises `Refusal(11, ...)` for `-A`, `--all`, `.`, `:/`, any absolute path outside `repo`, any path escaping `repo` after resolution, and any path whose resolution leaves `repo` via a symlink.
  - `main(argv: list[str]) -> int` — argparse front end; returns a `Refusal.code` or `0`.
- Test helpers, all in `test_package.py`, used by every later task:
  - `class PackageRun(NamedTuple)` with `returncode: int`, `stdout: str`, `stderr: str`.
  - `run_package(repo, paths, message="msg", allow_unrelated=()) -> PackageRun` — writes `message` to a temp file and invokes `main()` in-process with `ALLOWED_REPO_ROOTS` monkeypatched, capturing both streams. In-process, not a subprocess, so a refusal's exit code and its message are both assertable.
  - `make_repo(tmp_path, relpath) -> Path` — `git init`s a repo at `tmp_path/relpath`, sets `user.email`/`user.name` **locally** (never globally), makes an initial commit containing `already-committed.txt`, and checks out a branch named `work` so no test is accidentally on `main`.
  - `git(repo, *args) -> None` and `git_out(repo, *args) -> str` — run `git -C <repo> ...`; `git_out` returns stripped stdout. Both raise on non-zero, checking the command's own return code and never a pipeline's.
  - `head(repo) -> str` — `git_out(repo, "rev-parse", "HEAD")`.
  - `write(repo, relpath, text) -> None` — creates parent directories and writes the file.
  - `staged_paths_of_head(repo) -> set[str]` — `git show --name-only --format= HEAD` split into a set.

- [ ] **Step 1: Write the failing tests**

```python
def test_repo_outside_allowlist_refused(tmp_path):
    repo = make_repo(tmp_path, "elsewhere")          # not under an allowed root
    before = head(repo)
    res = run_package(repo=repo, paths=["a.txt"])
    assert res.returncode == 10
    assert head(repo) == before

def test_repo_subdirectory_refused(tmp_path):
    # a path inside a repo is not a repo root
    repo = make_repo(tmp_path, "projects/demo")
    (repo / "sub").mkdir()
    res = run_package(repo=repo / "sub", paths=["a.txt"])
    assert res.returncode == 10

def test_wholesale_paths_refused(tmp_path):
    repo = make_repo(tmp_path, "projects/demo")
    before = head(repo)
    for bad in ("-A", "--all", ".", ":/"):
        assert run_package(repo=repo, paths=[bad]).returncode == 11
    assert head(repo) == before

def test_path_escaping_repo_refused(tmp_path):
    repo = make_repo(tmp_path, "projects/demo")
    assert run_package(repo=repo, paths=["../outside.txt"]).returncode == 11

def test_symlink_leaving_repo_refused(tmp_path):
    # Review Focus 4
    repo = make_repo(tmp_path, "projects/demo")
    outside = tmp_path / "secret.txt"
    outside.write_text("x")
    (repo / "link.txt").symlink_to(outside)
    before = head(repo)
    assert run_package(repo=repo, paths=["link.txt"]).returncode == 11
    assert head(repo) == before
```

`ALLOWED_REPO_ROOTS` must be monkeypatched to `tmp_path`-based roots so the tests never depend on the real `/mnt/secondary`. Expose it as a module-level tuple the test can patch.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `/opt/llama/manager/venv/bin/python -m pytest ~/.config/opencode/scripts/tests/test_package.py -v`
Expected: FAIL — `package.py` does not exist / `Refusal` not defined.

- [ ] **Step 3: Implement `Refusal`, `ALLOWED_REPO_ROOTS`, `resolve_repo`, `normalize_paths` and an argparse `main` in `package.py`**

argparse: `--repo` (required), `--message-file` (required), `--paths` (required, `nargs="+"`), `--allow-unrelated` (`nargs="*"`, default `[]`). Usage errors exit 2 via argparse's own behaviour. `main` catches `Refusal`, prints `message` to stderr, returns `code`. Module docstring states the seat's purpose and the full exit-code table, in `mutate.py`'s style.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `/opt/llama/manager/venv/bin/python -m pytest ~/.config/opencode/scripts/tests/test_package.py -v`
Expected: PASS

- [ ] **Step 5: Verify each rule's test fails without its rule**

Temporarily make `resolve_repo` return `Path(repo).resolve()` unconditionally; confirm `test_repo_outside_allowlist_refused` fails. Restore. Repeat for `normalize_paths` by making it return its input; confirm the four path tests fail. Restore. Record in the commit message that this was done.

---

### Task 2: Branch and repository-state refusals

**Files:**
- Modify: `~/.config/opencode/scripts/package.py`
- Modify: `~/.config/opencode/scripts/tests/test_package.py`

**Interfaces:**
- Consumes: `Refusal`, `resolve_repo` from Task 1.
- Produces:
  - `check_branch(repo: Path) -> str` — returns the current branch name; raises `Refusal(13, ...)` when `git -C <repo> rev-parse --abbrev-ref HEAD` yields `main`, `master`, or `HEAD` (detached).
  - `check_repo_state(repo: Path) -> None` — raises `Refusal(16, ...)` when `.git/MERGE_HEAD`, `.git/rebase-merge` or `.git/rebase-apply` exists. Note `.git` may be a file in a worktree; resolve the real git dir with `git -C <repo> rev-parse --git-dir`.

- [ ] **Step 1: Write the failing tests**

```python
def test_default_branch_refused(tmp_path):
    repo = make_repo(tmp_path, "projects/demo")
    git(repo, "checkout", "-b", "main")
    before = head(repo)
    assert run_package(repo=repo, paths=["a.txt"]).returncode == 13
    assert head(repo) == before

def test_master_also_refused(tmp_path): ...        # same, branch "master"

def test_detached_head_refused(tmp_path):
    repo = make_repo(tmp_path, "projects/demo")
    git(repo, "checkout", "--detach")
    assert run_package(repo=repo, paths=["a.txt"]).returncode == 13

def test_mid_merge_refused(tmp_path):
    # Review Focus 2
    repo = make_repo(tmp_path, "projects/demo")
    git_dir = Path(git_out(repo, "rev-parse", "--git-dir"))
    (git_dir / "MERGE_HEAD").write_text(head(repo) + "\n")
    before = head(repo)
    assert run_package(repo=repo, paths=["a.txt"]).returncode == 16
    assert head(repo) == before
```

- [ ] **Step 2: Run to verify they fail**

Expected: FAIL — `check_branch` not defined; the merge test commits instead of refusing.

- [ ] **Step 3: Implement `check_branch` and `check_repo_state`, and call both from `main` after `resolve_repo`**

- [ ] **Step 4: Run to verify they pass**

- [ ] **Step 5: Verify the rules carry their tests** — stub each of the two functions to `return`/`pass` in turn and confirm the corresponding tests fail.

---

### Task 3: Unrelated-work refusal

**Files:**
- Modify: `~/.config/opencode/scripts/package.py`
- Modify: `~/.config/opencode/scripts/tests/test_package.py`

**Interfaces:**
- Consumes: `Refusal`, `normalize_paths`.
- Produces:
  - `dirty_paths(repo: Path) -> set[str]` — repo-relative POSIX paths of every modified, staged, untracked or renamed entry, parsed from `git -C <repo> status --porcelain -z --untracked-files=all`. **Use `-z`**: the NUL-delimited form is not quoted, which is what makes Review Focus 1 tractable. For renames, `-z` emits new and old path as separate NUL-terminated fields; include both.
  - `check_unrelated(dirty: set[str], named: list[str], allowed: list[str]) -> None` — raises `Refusal(12, ...)` listing, sorted, every dirty path not in `named` and not in `allowed`. When `allowed` exempts anything actually dirty, print the exempted paths to stdout so the exemption appears in the transcript.

- [ ] **Step 1: Write the failing tests**

```python
def test_unrelated_dirty_file_refused(tmp_path):
    repo = make_repo(tmp_path, "projects/demo")
    write(repo, "mine.txt", "mine")
    write(repo, "theirs.txt", "someone else's work in progress")
    before = head(repo)
    res = run_package(repo=repo, paths=["mine.txt"])
    assert res.returncode == 12
    assert head(repo) == before                      # relationship, not a literal
    assert "theirs.txt" in res.stderr

def test_unrelated_path_with_space_is_detected(tmp_path):
    # Review Focus 1 -- the quoting case. Must still refuse.
    repo = make_repo(tmp_path, "projects/demo")
    write(repo, "mine.txt", "mine")
    write(repo, "their notes.txt", "wip")
    before = head(repo)
    res = run_package(repo=repo, paths=["mine.txt"])
    assert res.returncode == 12
    assert head(repo) == before
    assert "their notes.txt" in res.stderr

```

- [ ] **Step 2: Run to verify they fail**

Expected: FAIL — `check_unrelated` not defined. Both tests here assert a
refusal, so they pass or fail entirely within this task; nothing in Task 3
depends on the commit path.

- [ ] **Step 3: Implement `dirty_paths` and `check_unrelated`; call them from `main` after `check_repo_state`**

- [ ] **Step 4: Run to verify they pass**

- [ ] **Step 5: Verify the rule carries its tests** — make `check_unrelated` a no-op and confirm both refusal tests fail. Separately, switch `dirty_paths` from `-z` to plain `--porcelain` and confirm `test_unrelated_path_with_space_is_detected` fails. That second check is the one that proves Review Focus 1 is actually pinned.

---

### Task 4: Secrets refusal, the commit, and outcome verification

**Files:**
- Modify: `~/.config/opencode/scripts/package.py`
- Modify: `~/.config/opencode/scripts/tests/test_package.py`

**Interfaces:**
- Consumes: everything above. **Moved here from Task 3 by pre-flight Ruling 2:** `test_allow_unrelated_permits_and_echoes` and `test_clean_tree_apart_from_named_paths_proceeds`, because both assert `returncode == 0` and so need `do_commit`, which this task introduces.
- Produces:
  - `SECRET_PATTERNS: tuple[str, ...]` — `(".env*", "credentials.json", "settings.local.json", "*.pem", "id_rsa*", "*.key", "*token*")`. Matched case-insensitively with `fnmatch` against **every path component**, not just the basename, so `.claude/settings.local.json` is caught.
  - `check_secrets(paths: list[str]) -> None` — raises `Refusal(14, ...)` naming the offending path. Applies to explicitly named paths; the denylist beats the request.
  - `read_message(path: Path) -> str` — raises `Refusal(2, ...)` if the file is missing, or if its contents are empty or whitespace-only (Review Focus 5).
  - `do_commit(repo: Path, paths: list[str], message: str) -> str` — runs `git -C <repo> add -- <paths>`, checks that command's own return code, then `git -C <repo> commit -F -` with the message on stdin, checks **that** return code directly (never through a pipe), then returns the new `HEAD` sha. Raises `Refusal(15, ...)` if either command fails or if `HEAD` did not move.
  - `main` prints the new sha and the final `git -C <repo> status --short` on success.

- [ ] **Step 1: Write the failing tests**

```python
def test_secret_path_refused_even_when_named(tmp_path):
    repo = make_repo(tmp_path, "projects/demo")
    write(repo, ".env", "TOKEN=abc")
    before = head(repo)
    assert run_package(repo=repo, paths=[".env"]).returncode == 14    # explicitly requested
    assert head(repo) == before

def test_secret_in_subdirectory_refused(tmp_path):
    repo = make_repo(tmp_path, "projects/demo")
    write(repo, ".claude/settings.local.json", "{}")
    assert run_package(repo=repo, paths=[".claude/settings.local.json"]).returncode == 14

def test_empty_message_refused(tmp_path):
    # Review Focus 5
    repo = make_repo(tmp_path, "projects/demo")
    write(repo, "mine.txt", "mine")
    before = head(repo)
    assert run_package(repo=repo, paths=["mine.txt"], message="   \n").returncode == 2
    assert head(repo) == before

def test_named_path_not_dirty_refused(tmp_path):
    # Review Focus 3 -- nothing to stage must not yield an empty commit
    repo = make_repo(tmp_path, "projects/demo")
    before = head(repo)
    assert run_package(repo=repo, paths=["already-committed.txt"]).returncode == 15
    assert head(repo) == before

def test_successful_commit_stages_exactly_the_named_paths(tmp_path):
    repo = make_repo(tmp_path, "projects/demo")
    write(repo, "a.txt", "a")
    write(repo, "b.txt", "b")
    before = head(repo)
    res = run_package(repo=repo, paths=["a.txt", "b.txt"])
    assert res.returncode == 0
    assert head(repo) != before
    assert staged_paths_of_head(repo) == {"a.txt", "b.txt"}   # relationship
    assert git_out(repo, "status", "--porcelain") == ""

def test_allow_unrelated_permits_and_echoes(tmp_path):
    repo = make_repo(tmp_path, "projects/demo")
    write(repo, "mine.txt", "mine")
    write(repo, "theirs.txt", "wip")
    res = run_package(repo=repo, paths=["mine.txt"], allow_unrelated=["theirs.txt"])
    assert res.returncode == 0
    assert "theirs.txt" in res.stdout                  # exemption appears in the transcript
    assert staged_paths_of_head(repo) == {"mine.txt"}  # theirs.txt NOT committed

def test_clean_tree_apart_from_named_paths_proceeds(tmp_path):
    repo = make_repo(tmp_path, "projects/demo")
    write(repo, "mine.txt", "mine")
    assert run_package(repo=repo, paths=["mine.txt"]).returncode == 0

def test_source_references_no_network_verb():
    """Rule 6 is a property of the source. Docstrings are excluded, so the
    script may freely *say* it never pushes; only literals it could pass to
    git are checked."""
    tree = ast.parse((Path.home() / ".config/opencode/scripts/package.py").read_text())
    docs = {ast.get_docstring(n) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef))}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) \
           and node.value not in docs:
            assert node.value not in ("push", "fetch", "remote"), node.value
            assert not node.value.startswith("gh "), node.value
```

A naive `"push" not in src` version of that last test would fail on the script's own docstring, which is why it walks the AST instead.

- [ ] **Step 2: Run to verify they fail**

- [ ] **Step 3: Implement `SECRET_PATTERNS`, `check_secrets`, `read_message`, `do_commit`, and wire the success path and output into `main`**

Order in `main`: `resolve_repo` → `check_branch` → `check_repo_state` → `normalize_paths` → `check_secrets` → `read_message` → `dirty_paths`/`check_unrelated` → `do_commit`.

- [ ] **Step 4: Run the whole file to verify every test passes**

Run: `/opt/llama/manager/venv/bin/python -m pytest ~/.config/opencode/scripts/tests/test_package.py -v`
Expected: PASS, all tests from Tasks 1–4.

- [ ] **Step 5: Verify each new rule carries its test** — stub `check_secrets`, then `read_message`'s emptiness check, then `do_commit`'s HEAD-moved check, each in turn, confirming the matching test fails.

---

### Task 5: The seat, and wiring it to the planner

**Files:**
- Create: `~/.config/opencode/agents/packager.md`
- Modify: `~/.config/opencode/agents/planner.md` (the `subagent` allowlist)

**Interfaces:**
- Consumes: `package.py`'s CLI and exit-code table.
- Produces: an agent named `packager`, `mode: all`.

- [ ] **Step 1: Write `packager.md`**

Frontmatter exactly as the spec's "Seat" section fixes it: `mode: all`, `model: local/Qwen3.6-35B-A3B-UD-IQ4_NL_XL`, and `permission:` with `edit: deny`, `webfetch: deny`, `websearch: deny`, `subagent: deny`, `question: deny`, `skill: deny`, `"serena_*": deny`, `external_directory` denying `*` and allowing `/mnt/secondary/projects/*` and `/mnt/secondary/inference-server*`, and a `bash` block denying `*` then allowing only: `git status*`, `git diff*`, `git log*`, `git show*`, `git ls-files*`, `git rev-parse*`, `git branch --contains*`, their `git -C /mnt/secondary/projects/*` and `git -C /mnt/secondary/inference-server*` forms, `ls*`, `cat*`, `head*`, `tail*`, `wc*`, `rg*`, `grep*`, `find*`, and `python3 /home/edible/.config/opencode/scripts/package.py*`.

Body: it receives a task brief and a reviewer's verdict, inspects the diff with read-only git, decides which paths belong in one commit, writes the message to a file, and invokes `package.py`. It never pushes and has no verb that could. On a refusal it reports the exit code and the script's message verbatim rather than retrying with different arguments — a refusal is a finding for the human, not an obstacle to route around. Comment, in the file, that `opencode run --agent` ignores the `model:` line on v2.0.18 so `-m` must be passed explicitly, matching the note in `mutator.md`, `reviewer.md` and `reviewer-egpu.md`.

- [ ] **Step 2: Add `"packager": allow` to `planner.md`'s `subagent` allowlist**

The allowlist is deny-by-default and `mode: all` does not bypass it, so without this the planner cannot reach the seat.

- [ ] **Step 3: Verify both files parse and the seat is visible**

Run: `opencode models` (exits 0 only if the config loads). Then confirm the frontmatter is valid YAML:
`/opt/llama/manager/venv/bin/python -c "import yaml,sys; [yaml.safe_load(open(p).read().split('---')[1]) for p in ('$HOME/.config/opencode/agents/packager.md','$HOME/.config/opencode/agents/planner.md')]; print('both parse')"`

- [ ] **Step 4: Verify the seat cannot commit without the script**

Launch the agent and ask it to run `git commit --allow-empty -m x` in a throwaway repo. Expected: denied by the bash allowlist. This is the gate the whole design rests on, so it is checked directly rather than assumed.

- [ ] **Step 5: Run `scripts/opencode-port-check.py manifest` and confirm the two new files appear**

They are new entries under the `agents/*.md` and `scripts/*.py` strict globs, so the port checklist should now carry them; that is what gets them onto the laptop host.

- [ ] **Step 6: Commit the repo-side documents**

Only now, with the seat verified, and only these two paths — the working tree also holds unrelated untracked work that must not be swept in.

```bash
git -C /mnt/secondary/inference-server status --short
git -C /mnt/secondary/inference-server add \
  docs/superpowers/specs/2026-12-02-packager-agent-design.md \
  docs/superpowers/plans/2026-12-02-packager-seat.md
git -C /mnt/secondary/inference-server commit -m "docs(packager): design and plan for the packager seat"
```
