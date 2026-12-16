Build a Python command line tool that sums durations. Use only the standard
library. The command `python3 duration.py 1m 15s 2m` should print `195`.
Accept one or more nonnegative integer values suffixed with `m` or `s`.
For missing or malformed inputs, print a diagnostic to stderr and exit 2.

As lead, send this interface and the file assignments to two Codex agents
in parallel. Spawn both before waiting for either one.

- Use the `builder` agent type to implement `duration.py`.
- Use the `tester` agent type to write `test_duration.py` using unittest.

While they work, write usage examples in README.md. Once both report back,
review the changes, run `python3 -m unittest -v` and check the example above.
Resolve any discrepancies and report the results.
