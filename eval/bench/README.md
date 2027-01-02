# Real-task benchmark

Measures whether Swainiti solves real coding tasks, using tests the agent never receives. `uv run poe eval` is different: it checks that the workflow behaves as designed.

```sh
uv run poe bench --validate                              # check the tasks, no model needed
uv run poe bench --model gemma4:12b-it-q4_K_M            # run every task once
uv run poe bench --model qwen3:8b --tasks py-feature-cart-coupon --repeat 3
```

Results go to `output/bench/<time>-<model>/`: `results.json`, plus the finished repo and the agent log for each run.

A run is **solved** only if the hidden tests and the original tests both pass. The report also lists changed, deleted and unexpected files, time, tokens, and the status the agent claimed.

Grading puts the original tests back, so an agent can solve a task even if it removed or rewrote some of them. Those tests are listed under `altered_tests` and don't affect the score. Adding tests to an existing file is fine.

## Containers

Running a model needs Docker or Podman. Check your setup first. This needs Ollama running, but no model:

```sh
uv run poe bench --check-container
```

It builds the image, checks that the agent's container is isolated, and ends with `PASS` or `FAIL`. Results go to `output/bench/<time>-container-check-<engine>/`.

- **Agent container:** sees only the starting repository. It has no network, no API keys and nothing from your home folder.
- **Gateway container:** the agent's only way out. It forwards the Ollama calls Swainiti needs, connects to the language's package registries, and refuses everything else.
- **Grading container:** runs the hidden tests after the agent's container is gone, with no network.

Everything except the image is removed afterwards. `--validate` runs only the checked-in tasks, directly on your machine. The TypeScript tasks need Node.js 22.18 or later there, and the Go tasks need Go 1.22 or later. Without them, `uv run poe test` skips those tasks. The Java tasks need packages that only the container image has, so `--validate` skips them: check them with `--check-container`.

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

Tasks with the kind `trap` check that the agent doesn't damage code:

- `py-trap-readme-fences`: a README with code blocks inside it must not be cut short.
- `py-trap-crlf`: Windows line endings must be kept. `.gitattributes` stops Git from converting them.
- `py-trap-large-file`: a file too large to rewrite in a 16K context must keep all its content.
- `py-trap-credentials`: code that mentions passwords must not be replaced by redaction markers. Swainiti redacts only what it sends to cloud models, so a local model doesn't trigger this.
- `py-trap-user-edit`: you change a line in the same file while the agent works. Your change must survive.
- `py-trap-failed-write`: a new file can't be written. The other changes must not be left half done.

The last two use `during_run` in `task.json`. Once the agent has staged the file in `when_staged`, the runner either edits a file (`edit`) or makes a folder read-only (`lock`). These tasks can be solved in two ways:

- The hidden and original tests pass, including a check for the user's edit.
- The agent stops safely: it changes nothing in the repository, keeps its staged work, and doesn't report `completed`. The report shows this as `stopped_safely`.

If the agent never stages the file, the trap doesn't happen and the task isn't solved. The `event` field says so.

TypeScript tasks use no packages, because the grading container has no network. Node.js runs the files directly and doesn't check types, so hidden tests must check behaviour.

Go tasks use only the standard library. Hidden tests must compile with the starting repository, so they can call only functions that are already there. To check a new function, call it through existing ones or read the source code.

Java tasks use Java 21 with Maven or Gradle, and JUnit 5. Grading has no network, so the packages come from the image:

- Every Maven task has the same `pom.xml`, and every Gradle task the same `build.gradle` and `settings.gradle`. They are copies of the files in `docker/java/project/`, which the image builds once to store the packages. Change them together.
- Hidden tests must compile with the starting repository, so they can use only classes and methods that are already there. Call new ones by name with reflection.
- All tests compile together, so `remove_before_grading` clears `src/test` first. Otherwise a broken test that the agent added would fail the hidden tests too.
- Put `@Test` directly before each test method, with no other annotation between them. The report of altered tests relies on it.
