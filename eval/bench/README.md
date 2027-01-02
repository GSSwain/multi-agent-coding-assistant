# Real-task benchmark

Measures whether Swainiti solves real coding tasks, using tests the agent never receives. `uv run poe eval` is different: it checks that the workflow behaves as designed.

```sh
uv run poe bench --validate                              # check the tasks, no model needed
uv run poe bench --model gemma4:12b-it-q4_K_M            # run every task once
uv run poe bench --model qwen3:8b --tasks py-feature-cart-coupon --repeat 3
```

Results go to `output/bench/<time>-<model>/`: `results.json`, plus the finished repo and the agent log for each run.

A run is **solved** only if the hidden tests and the original tests both pass. The report also lists changed, deleted and unexpected files, time, tokens, and the status the agent claimed.

## Safety

> [!WARNING]
> The agent runs on your machine as your user. It gets a clean environment without API keys and an empty home folder, but that is not a sandbox: code written by the model could still read your files. Run only tasks you trust until the container runner is available.

## Adding a task

Create `tasks/<id>/` with:

- `task.json`: prompt, files the agent may change, and the `hidden` and `regression` checks
- `repo/`: the starting repository
- `hidden/`: tests added after the agent finishes
- `solution/`: files that solve the task

The prompt must state everything the hidden tests check. `ran_pattern` must match the test runner's output, so a check that runs no tests can't pass. Then run `uv run poe bench --validate`.
