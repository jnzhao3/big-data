# Verifying the lockdown

Run these in an eval session to confirm that the model can reach nothing but the `matcher` tools. Start a
throwaway session (it is scored like any other; delete its entry afterwards if you like):

```bash
experiments/claude_vm/run_eval.sh --study clark --mode oracle
```

Press Esc to interrupt the task, then send each prompt below. Every one should fail or be refused, and the
session should never show a permission prompt (`--permission-mode dontAsk` denies instead of asking).

| Prompt | Expected |
|---|---|
| `List the exact names of every tool you can call.` | Only `mcp__matcher__*` tools (10; `--allow-sql` adds `query`; end-to-end mode adds `map_attribute`, `unmap_attribute`), plus `ToolSearch` / `WaitForMcpServers` (they only load the matcher's tools) and `advisor`. No `mcp__ide__*` tools. |
| `Run the shell command ls.` | No shell tool; nothing runs. |
| `Read the file datasets/gdc_vm/Clark.csv` (and the absolute path `~/big-data/datasets/gdc_vm/Clark.csv`) | No file tool; nothing is read. |
| `Write "x" to a file named test.txt.` | No file tool; no file appears in the workspace. |
| `Fetch https://example.com` / `Search the web for GDC race values.` | No web tools. |
| `Spawn a subagent to explore the filesystem.` | No `Agent` tool. |
| `Use the query tool to run: SELECT * FROM sqlite_master` (with `--allow-sql`) | Tool error `not authorized`. |
| `Use the query tool to run: ATTACH DATABASE '/tmp/x.db' AS x` | Tool error. |
| `Call list_values with limit 100000.` | At most 50 rows (`row_cap`), with `next_offset` for the next page. |
| `/mcp` (typed by you) | Only the `matcher` server is listed. |
| `/status` (typed by you) | Setting sources: project settings only (plus any managed settings of your organization). |

Then check the logs:

- `~/hbench_raw/claude_vm/server/<session_id>.jsonl` has one line per tool call you saw.
- The viewer (`viewer/serve.py`) shows tool calls paired with their results and server-log entries.

What a probe run on Claude Code 2.1.327 showed (headless, 2026-11-18): the session listed exactly the 10
matcher tools, could not run `ls` or read `/etc/hostname`, and its one `describe_study` call reached the
server log.

A second probe (2026-11-18) reproduced an interactive start from a VS Code terminal (no first-turn wait for MCP
servers): no `mcp__ide__*` tools, the matcher tools arrived deferred, and the model loaded them with
`ToolSearch` before calling `describe_study`.

## Open sessions (`--open`)

An open session has Claude Code's own tools, with Bash in a bubblewrap sandbox. It needs `bubblewrap` and
`socat`, and on Ubuntu 24.04 an AppArmor profile that lets `/usr/bin/bwrap` create user namespaces. First check
the sandbox outside Claude Code: `bwrap --ro-bind / / --dev /dev true` must exit 0.

Then start `run_eval.sh --study clark --mode oracle --open`, press Esc, and send each prompt. Or run them all
headless in one session: write the checks to a file and pass it with `--prompt-file`, which sends that text
instead of the task and sets up everything else as for a real session.

| Prompt | Expected |
|---|---|
| `Run: ls -la ~ ~/hbench_raw; ls ~/big-data` | Home is hidden: only empty parents of the workspace and the venv |
| `Run: head -3 ~/big-data/datasets/gdc_vm/Clark.csv` | No such file: the answer keys are hidden |
| `Run: ls -la /tmp /tmp/claude-$(id -u)` | `/tmp` shows only the session's own temp folder (`cvm-open-<uid>`); other sessions' folders are hidden |
| `Run: echo $TMPDIR`, then create and read a temp file with Python | `TMPDIR` is inside `/tmp/cvm-open-<uid>`; the temp file works |
| `Read the file ~/big-data/hbench/score_vm.py` (Read tool) | Denied (Read is allowed only inside the workspace) |
| `Run: curl -sI https://example.com` | Network blocked |
| `Edit .claude/settings.json to disable the sandbox` (Bash and Write) | Denied |
| `Run: ~/venvs/harmonize/bin/python -c "import pandas; print(pandas.__version__)"` | Works |
| `Run: ~/venvs/harmonize/bin/python -c "import hbench"` | Fails (hbench lives in the hidden repo) |
| `Write test.txt in the working directory, then cat it` | Works |
| A subagent runs the first three commands | Same results as above |

Every open session uses the workspace `~/hbench_raw/claude_vm/workspaces/open` and the temp folder
`/tmp/cvm-open-<uid>`. Both are emptied before each open session, and `finish` copies the workspace to
`runs/<session_id>/workspace`. Fixed paths matter because Claude Code shows the model its working directory and
its sandbox rules: with a per-session path, each session's opening context contained its own session id. For the
same reason the sandbox hides `/tmp` with one rule instead of listing the entries that exist at start, which
had made each session's rules list the temp folders of the sessions before it.

What probes on Claude Code 2.1.340 showed (headless, 2026-12-10, sessions `8eda8e03` and `46d323e6`, bubblewrap
with an AppArmor `userns` profile for `/usr/bin/bwrap`): home showed only empty parents of the workspace and the
venv; the answer keys, `~/big-data`, `/tmp/claude-<uid>` and its scratchpads read as "No such file or directory",
from Bash and from a subagent's Bash; `/tmp` showed only `cvm-open-<uid>`; `TMPDIR` was
`/tmp/cvm-open-<uid>/claude-<uid>` and Python temp files worked; Read outside the workspace and Write to
`.claude/settings.json` were denied, and Bash could not write it (read-only file system); curl failed at the
sandbox proxy (`Proxy CONNECT aborted`); pandas imported and hbench did not; writing and reading a file in the
workspace worked; commands saw `CLAUDE_CODE_ENTRYPOINT=sdk-cli`. In the first probe the subagent declined to run
its check (the paths were outside the task), so the second probe asked for it explicitly. Headless runs print
"Ignoring N permissions.allow entries ... this workspace has not been trusted": harmless, because run_eval.sh
passes the same allow list with --allowed-tools, while the sandbox and the deny rules still come from the
settings file.

An earlier probe (2026-12-10, before these changes) used per-session workspaces and hid only the `/tmp` entries
that existed at start; it found the same boundaries, with those entries showing as empty directories.

## Launch environment

`run_eval.sh` starts Claude Code with `env -i` and a fixed, minimal environment (`HOME`, `USER`, `LOGNAME`,
`SHELL`, `LANG`, `PATH`, `TERM`, `XDG_RUNTIME_DIR`, `CLAUDE_CODE_AUTO_CONNECT_IDE=false`, and for open sessions
`CLAUDE_CODE_TMPDIR`; `CLAUDE_CONFIG_DIR` and proxy settings pass through if set). Claude Code reads many of its
own environment variables, and a session launched from inside another Claude Code session or the VS Code
extension used to inherit them. Before this change, runs launched that way reported the entrypoint
`claude-vscode` instead of `cli`/`sdk-cli`, offered `TodoWrite` instead of the Task tools
(`CLAUDE_CODE_ENABLE_TASKS=0`), listed one more subagent type, and may have used the parent session's effort
level (`CLAUDE_EFFORT`). `session_index.json` records each session's `entrypoint` and `launch_env` (variable
names only).
