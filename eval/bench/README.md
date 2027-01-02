# Real-task benchmark

Measures whether Swainiti solves real coding tasks, using tests the agent never receives. `uv run poe eval` is different: it checks that the workflow behaves as designed.

```sh
uv run poe bench --validate                              # check the tasks, no model needed
uv run poe bench --model gemma4:12b-it-q4_K_M            # run every task once
uv run poe bench --model qwen3:8b --tasks py-feature-cart-coupon --repeat 3
```

Results go to `output/bench/<time>-<model>/`: `results.json`, plus the finished repo and the agent log for each run.

A run is **solved** only if the hidden tests and the original tests both pass. The report also lists changed, deleted and unexpected files, time, tokens, and the status the agent claimed.

## Containers

Running a model needs Docker or Podman. Check your setup first. This needs Ollama running, but no model:

```sh
uv run poe bench --check-container
```

It builds the image, checks that the agent's container is isolated, and ends with `PASS` or `FAIL`. Results go to `output/bench/<time>-container-check-<engine>/`.

- **Agent container:** sees only the starting repository. It has no network, no API keys and nothing from your home folder.
- **Gateway container:** the agent's only way out. It forwards the Ollama calls Swainiti needs, connects to the language's package registries, and refuses everything else.
- **Grading container:** runs the hidden tests after the agent's container is gone, with no network.

Everything except the image is removed afterwards. `--validate` runs only the checked-in tasks, directly on your machine. The TypeScript tasks need Node.js 22.18 or later there. Without it, `uv run poe test` skips them.

On Linux, Ollama accepts only local connections by default, so containers can't reach it. Find the address it must listen on with:

```sh
uv run poe bench-address
```

It lets a container connect to your machine, prints the address the connection arrived on, and shows the `OLLAMA_HOST` and `--ollama-url` settings to use. The benchmark shows the same steps when containers can't reach Ollama.

## Adding a task

Create `tasks/<id>/` with:

- `task.json`: prompt, difficulty (`easy`, `medium` or `hard`), files the agent may change, and the `hidden` and `regression` checks
- `repo/`: the starting repository
- `hidden/`: tests added after the agent finishes
- `solution/`: files that solve the task

The prompt must state everything the hidden tests check. `ran_pattern` must match the test runner's output, so a check that runs no tests can't pass. Then run `uv run poe bench --validate`.

TypeScript tasks use no packages, because the grading container has no network. Node.js runs the files directly and doesn't check types, so hidden tests must check behaviour.
