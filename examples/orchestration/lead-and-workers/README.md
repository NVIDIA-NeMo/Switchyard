# Run a Codex lead and two workers through Switchyard

The lead defines an interface, assigns separate files to a builder and a tester,
and checks their work together. Codex starts the workers and shares the working
directory. Switchyard maps each role's model alias to an upstream model.

| Codex role | Route ID | Target | Default model |
| --- | --- | --- | --- |
| Lead | `lead` | `full` | `gpt-5.4` |
| Builder | `builder` | `small` | `gpt-5.4-mini` |
| Tester | `tester` | `small` | `gpt-5.4-mini` |

## Run the example

Use two terminals at the repository root. You need Cargo, Codex CLI with
custom agents, Python 3 and API access to the models in [switchyard.toml](switchyard.toml).
The example makes billable requests.

In the first terminal, set `OPENAI_API_KEY` and start the server on localhost.

```sh
log=$(mktemp)
cargo run --locked --bin switchyard-server -- \
  --config examples/orchestration/lead-and-workers/switchyard.toml \
  --routing-log-file "$log"
```

In the second terminal, give Codex a fresh home and an empty workspace.
The server supplies the API key.

```sh
example="$PWD/examples/orchestration/lead-and-workers"
run=$(mktemp -d "$HOME/sy-workers.XXXXXXXX")
cp -R "$example/codex" "$run/home"
mkdir "$run/work"
cd "$run/work"
env -u OPENAI_API_KEY CODEX_HOME="$run/home" \
  codex exec --skip-git-repo-check --sandbox workspace-write - < "$example/task.md"
python3 -m unittest -v
python3 duration.py 1m 15s 2m
```

The last command should print `195`. Codex may warn that a route alias
has no model metadata and use its defaults.

## Check the handoff

After Codex exits, stop the server with Ctrl+C in the first terminal.
Use `jq` to inspect the routes actually used.

```sh
jq -r '[.route_id, .agent_id, .model] | @tsv' "$log" | sort -u
```

Look for three distinct agent IDs across `lead`, `builder` and `tester`.
The [task prompt](task.md) asks the lead to spawn both workers. The log
shows whether it did. File ownership is an instruction, so review the diff
when adapting this to a shared repository.

To try a stronger tester, change `target` under `[routes.tester]` to
`"full"` and restart the server. Run the same prompt in a fresh workspace.
The lead and builder keep their original models.
