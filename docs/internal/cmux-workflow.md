# OMP + CMUX development workflow

`AGENTS.md` is the source of truth for OMP/CMUX rules (workspace groups, `cmux workspace-group` usage, credential authority, subagent model roles, parallel execution) and is auto-loaded for agents launched from the repository root. This page covers only what `AGENTS.md` does not.

## Branching

Development is trunk-based on `main`. Each task uses a short-lived branch, usually in its own Git worktree created with normal Git tooling; open that checkout as a CMUX workspace in the task's group (see `AGENTS.md`). Merge back to `main` and delete the branch when the task lands. There are no long-running branches.

## Working rules

- Start every non-trivial feature, bug fix, refactor, or research task with `/plan`.
- Use test-first development: write or update the focused failing test before implementation.
- Prefer functional core, explicit service boundaries, typed data, and side effects at service edges.
- Use the local `uv run ...` commands listed in `AGENTS.md` for development and verification. Containers are used only for the hosted beta, per the [deployment runbook](../setup/deployment.md).
- Never use model review as a substitute for tests or smoke checks.

## Planning checklist

During `/plan`, the coordinator records:

1. User goal and acceptance criteria.
2. Affected files, services, and commands.
3. The test to write or update first.
4. File ownership before any worker edits.
5. Whether execution is coordinator-only, same-worktree workers, isolated worker workspaces, or mixed.
6. Risks, service contracts, environment variables, and verification commands.

## Worker prompt contract

Every worker prompt includes:

```text
Context:
AGENTS.md is mandatory project policy and is already available in this workspace. Follow it without asking the user to restate it.

Target:
<exact files/symbols>.

Change:
<specific behavior to add/fix>.

Non-goals:
Do not edit <files/subsystems>.
Do not do broad cleanup.

Ownership:
You own only <files>.
Do not touch anything else.

Development rule:
Add or update the focused failing test first, then implement the smallest passing patch.

Acceptance:
<focused checks or observable behavior>.

Verification:
Run <specific focused test or command>. Do not run project-wide gates unless assigned.

Report:
1. Files changed
2. Test-first evidence
3. Verification run
4. Result
5. Unresolved risks
```

Isolated worker output is a patch proposal. The coordinator inspects the diff, rejects unrelated edits, integrates the useful patch into the parent worktree, and reruns focused verification there before final verification.

## Opening an active workspace

`uv run python scripts/remote/cmux_vast_host.py start-task` allocates and
bootstrap-checks the Vast host, then creates and registers its CMUX workspace.
The command persists the returned workspace reference and UUID separately in
`.cmux-vast/state/<task-name>.json` and the same canonical script watches that
recorded identity.
If workspace creation or registration fails, `start-task` clears the identity,
leaves the state `workspace_pending`, records the error, and returns failure.
Rerun the same command to retry registration safely.

The explicit `--manual` exception prints a `cmux new-workspace` command and
leaves the state `workspace_pending` and unregistered, with no identity recorded.
Creating that workspace manually does not make it watchable until it is explicitly
paired.

## Verification gate

For completed feature work, run the focused tests (`uv run pytest <focused tests>`). For changes to the hosted API or frontend, also run the Compose path in [Stamp, build, and start](../setup/deployment.md#stamp-build-and-start). If a required check cannot run, state why and do not present the change as ready to push.
