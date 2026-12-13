# A packager seat for the opencode pipeline — design

Status: **approved by the owner, 2026-12-02.** Open question 1 resolved:
`mode: all`. Open question 2 (version-controlling `~/.config/opencode`)
acknowledged and not blocking — see "Prerequisite, not a blocker" below.

## Intent and why

The opencode agent pipeline cannot finish a job. Measured on 2026-12-02 by
reading every agent definition in `~/.config/opencode/agents/`:

| agent | mutating git verbs allowed |
|---|---|
| delegate, editor, mutator, planner, plan-writer | none |
| reviewer, reviewer-egpu | none (`git branch --contains*` is read-only) |
| **build** | **all — it has no bash allowlist at all** |

So six deliberately-confined agents are read-only on git, and the only seat
that can commit is the stock `build`, which is unconfined because
`opencode.json` gives it nothing but
`external_directory: {"*": "ask", "/home/edible/.cache/opencode/*": "allow"}`.

This is the load-bearing cause of a problem measured the same day: `build` has
consumed ~573M input tokens across 77 sessions and orchestrates the whole
pipeline itself (`build -> editor` 43, `-> reviewer-egpu` 83, `-> mutator` 20,
`-> general` 29), while `planner` — the seat designed to orchestrate — has run
3 times, last on 2026-10-04. Publishing is one of the reasons every finished
task has to pass through the unconfined agent.

Two further facts shape the design:

- **`AGENTS.md` says nothing about git.** The git discipline rules (stage
  explicit paths, never `git add -A`, address the repo with `git -C`, branch
  before committing on the default branch, never commit secrets) live only in
  Claude Code's `CLAUDE.md`. Whatever `build` has committed, it did so without
  having been told any of them.
- **Those rules have already been violated in practice.** The recorded
  incident: an in-progress config change belonging to the user was swept into
  a docs-only commit, which merged and left `main` red for three later PRs.
  That is a packaging failure, not a judgement failure.

## Goals

- Give the pipeline a seat that can close out a task without visiting `build`.
- Make the known packaging failure modes impossible rather than discouraged.
- Keep the irreversible, outward-facing step (push, PR, merge) with the human.

## Non-goals

- Pushing, opening PRs, merging, or any network operation.
- Deciding *whether* work is ready to publish. The reviewer's report and the
  human's reading of it remain the gate.
- Replacing `build` for ad-hoc work.

## Anti-goals — what would make this a failure even if it worked

- A seat that can push. The standing rule is "commit or push only when the
  user asks"; an agent that pushes institutionalises the opposite.
- Discipline that lives only in a prompt. A model that forgets a prompt rule
  is not blocked by it, and that is exactly how the swept-in-commit happened.
- A script that trusts its arguments. `editor.md` records that
  `external_directory: deny` does **not** confine shell reads, so the script
  is the security boundary and must not rely on opencode's permissions to
  constrain which repository it acts on.

## Constraints

- `~/.config/opencode` is not a git repository; its `.bak-*` files are its
  only version history. Any new file there is unversioned.
- `opencode run --agent` ignores an agent file's `model:` line on v2.0.18
  (recorded in `mutator.md`, `reviewer.md`, `reviewer-egpu.md`) — pass `-m`
  explicitly when launching that way.
- Precedent to follow: `mutator` allowlists exactly one script
  (`python3 /home/edible/.config/opencode/scripts/mutate.py*`) plus read-only
  git, and nothing else. This design copies that shape.

## Approaches considered

1. **No new agent; leave publishing to `build`/human.** Rejected: the friction
   is the documented drift path back to `build`, and packaging errors continue
   to happen under an unconfined shell.
2. **`packager` agent with the discipline in its prompt only.** Rejected: see
   anti-goals — advisory rules do not block a model that forgets.
3. **Full `publisher` that commits, pushes and opens PRs.** Rejected: puts an
   irreversible outward action behind a local model whose own pipeline produced
   the work.
4. **Widen `planner`'s bash allowlist to include `git add`/`git commit`.**
   Rejected: `planner` carries `edit: deny` specifically so it never touches
   the tree; letting it commit partly undoes that separation.
5. **CHOSEN: `packager` subagent whose only mutating path is one enforcing
   script.** The agent supplies judgement (which paths belong together, what
   the message says); the script makes the known failure modes impossible and
   owns the repo allowlist.

## The design

### Seat: `~/.config/opencode/agents/packager.md`

- `mode: all` (owner's decision, 2026-12-02) — reachable both as the
  planner's subagent and directly, so it can package hand-written work too.
  `planner.md`'s `subagent` allowlist still gains `"packager"`, because that
  allowlist is deny-by-default and `mode: all` does not bypass it.
- `model: local/Qwen3.6-35B-A3B-UD-IQ4_NL_XL` (the P40 / egpu slot). Reading a
  diff and writing a message is light judgement, and this runs it on the idle
  card instead of queueing behind the planner on the main slot — the same
  argument `reviewer-egpu.md` makes for its seat. The
  "reviewer must not share a model with the author" rule does **not** apply
  here, because packaging does not judge correctness.
- Permissions, deny-by-default throughout:
  - `edit: deny` — it writes no files. The commit message reaches the script
    via a file the script is told to read, or via argument; it is not authored
    with the edit tool.
  - `webfetch: deny`, `websearch: deny`, `subagent: deny`, `question: deny`,
    `skill: deny`, `"serena_*": deny`.
  - `external_directory`: deny except the projects tree and the
    inference-server checkout, matching `mutator.md`.
  - `bash`: `"*": deny`, then read-only git (`status`, `diff`, `log`, `show`,
    `ls-files`, `rev-parse`, `branch --contains`, and their `git -C <root>`
    forms) plus exactly one mutating path:
    `"python3 /home/edible/.config/opencode/scripts/package.py*": allow`.
  - **`git add`, `git commit`, `git push`, `git branch`, `git checkout`,
    `git switch`, `git merge`, `git tag` and `gh` are NOT allowlisted.** The
    script is the only route to a mutating git operation.

### Enforcer: `~/.config/opencode/scripts/package.py`

Interface — exact, to be implemented against the real tree:

```
package.py --repo <abs-path> --message-file <abs-path> --paths <p> [<p> ...]
           [--allow-unrelated <p> ...]
```

Invariants it must enforce, each with its own exit code so the agent can
report precisely:

1. **Repo allowlist.** `--repo` must match a hardcoded list of permitted
   roots. Any other value is refused. The script does not infer the repo from
   the current directory.
2. **No wholesale staging.** CORRECTED 2026-12-02, after review: this
   invariant originally read "refuse if any `--paths` entry is `-A`, `--all`,
   `.`, `:/`" -- a four-token denylist. That was wrong, and it was caught only
   because a reviewer ran it: `git add -- '*'` stages every file in the repo,
   and `:(top)`, `:/*`, `:(glob)**` and `:!x` bypass the list too. Git pathspec
   magic is open-ended, so no denylist of it can be complete. This is the same
   failure mode `planner.md`'s Serena allowlist exists to avoid -- "a blocklist
   went stale on the first try".

   The rule is structural instead, and needs no list maintained:

   - every git subprocess runs with `GIT_LITERAL_PATHSPECS=1`, so pathspec
     magic is never interpreted; and
   - each `--paths` entry must name something real -- an existing filesystem
     entry inside `--repo`, or a path `git ls-files` knows (so staging a
     deletion still works). A wildcard satisfies neither.

   The four-token check is kept only as a fast, explicit refusal with a clear
   message. It is a convenience, not the boundary. Staging is always
   `git -C <repo> add -- <explicit paths>`.
3. **No silent absorption.** Compute the set of modified and untracked files
   in the tree. If any file outside `--paths` is dirty, refuse, listing them.
   `--allow-unrelated` may exempt named files, and the exemption is echoed in
   the output so it appears in the transcript.
4. **Not on the default branch.** Refuse if `HEAD` is on `main` or `master`.
5. **No secrets.** Refuse any path matching a denylist (`.env*`,
   `credentials.json`, `settings.local.json`, `*.pem`, `id_rsa*`, `*.key`,
   `*token*`) even when explicitly named. The denylist beats the request.
6. **No network.** The script contains no push, fetch, remote or `gh` call.

6a. **Scrubbed git environment.** ADDED 2026-12-02, after review: a missing
   invariant, not a wrong one. Every git subprocess inherited the caller's
   environment, so `GIT_WORK_TREE` plus `GIT_DIR` made
   `rev-parse --show-toplevel` return a directory containing no repository --
   defeating invariant 1 from outside -- and `GIT_CONFIG_GLOBAL` with
   `core.hooksPath` is arbitrary code execution on commit. Every git call goes
   through one helper that drops every `GIT_*` variable and then sets
   `GIT_LITERAL_PATHSPECS=1`, `GIT_CONFIG_NOSYSTEM=1`,
   `GIT_CONFIG_GLOBAL=/dev/null`, `GIT_CONFIG_SYSTEM=/dev/null` and
   `GIT_TERMINAL_PROMPT=0`. One helper rather than per-call scrubbing, so a
   later change cannot add an unscrubbed call by accident. Local repo hooks are
   left alone: they are the repo owner's own code, and the attack was injected
   global config.
7. **Report the outcome from the command, not from a pipeline.** Check the
   return code of `git commit` itself; then confirm `HEAD` actually moved and
   print the new sha. Print the final `git -C <repo> status --short`.

Exit code 0 only when a commit was created.

### What the tests must discriminate

Every refusal rule needs a test that **fails if that rule is deleted** — a
test that passes against the pre-rule script proves nothing. Specifically:

- Rule 3's test must put an unrelated dirty file in the tree and assert that
  **`HEAD` is unchanged**, not merely that the exit code was non-zero. An
  assertion only on the exit code passes vacuously if the script commits and
  then errors.
- Rule 5's test must name a secret-looking file *inside* `--paths`, proving
  the denylist overrides an explicit request rather than merely filtering
  what was not asked for.
- Rule 1's test must pass a `--repo` outside the allowlist and assert nothing
  was staged in either repository.
- Assert relationships, not literals: "HEAD before == HEAD after" on refusal,
  and "the staged set equals the `--paths` set" on success. No fixed shas, no
  commit counts.
- Each test runs against a throwaway repo created in the test, never against
  a real checkout.

## What is left to the builder

- The hardcoded repo allowlist's exact contents.
- The commit-message convention, if any beyond what the repo already uses.
- Whether `--allow-unrelated` is worth having at all, or whether refusing
  outright is better. It is included here because the alternative is the agent
  silently reverting to `build`, but it is the one rule a reviewer should
  push back on.
- The prompt body of `packager.md` — the frontmatter above is the contract.

## Prerequisite, not a blocker

`~/.config/opencode` is not a git repository, so `package.py` — a security
boundary — would live outside version control, with `.bak-pre-flashnext` and
`.fixbak-*` files as its only history. Putting that directory under git is
recommended and is the natural moment to do it, but it is a separate change
and is deliberately NOT folded into this one: `scripts/opencode-port-check.py`
already exists to verify that directory's contents landed correctly on another
host, and that is the acute need it was written for.

Consequence to accept if it stays unversioned: a change to `package.py` cannot
be reviewed as a diff, and a regression in it cannot be bisected. For an
enforcing script that is a real cost, not a theoretical one.

## What review changed in this document

Two of the seven invariants above were wrong or missing, and both were found
by running the code rather than reading it. Recorded here rather than silently
edited, because the plan that argued from this spec carried the same defects
and an implementer transcribed them faithfully -- which was the right thing for
the implementer to do.

- Invariant 2 specified a denylist where only a structural rule can work.
- Invariant 6a did not exist; the environment was simply not considered.

The lesson worth keeping: this document's anti-goals already said "a script
that trusts its arguments" was a failure mode, and the invariant list still
specified one. An anti-goal is not a safeguard.

## Resolved

- `mode: all` — owner, 2026-12-02.
- `--allow-unrelated` retained as specified. Flagged in the plan as the rule a
  reviewer should attack first; the owner accepted it "for now", so it ships
  with its own test proving the exemption is echoed into the transcript.
