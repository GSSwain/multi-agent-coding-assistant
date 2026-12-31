"""Go language & standard library net/http skill module."""

from swainiti.tech_skills.base import TechSkill

GO_SKILL = TechSkill(
    skill_id="go",
    display_name="Go",
    languages=("go", "golang"),
    frameworks=("net/http", "gin", "echo", "fiber", "chi"),
    build_tools=("go",),
    file_extensions=(".go",),
    marker_files=("go.mod", "go.sum"),
    task_keywords=("golang", "go.mod", "net/http", "servemux", "goroutine"),
    role_instructions={
        "planner": (
            "- Include `go.mod` (matching the target Go version), idiomatic package files (flat root or "
            "`cmd/` + `internal/`), `*_test.go` unit/HTTP tests, and optional `Makefile`."
        ),
        "spec": (
            "- Specify the exact module path in `go.mod`, package layout, struct JSON tags, `sync.RWMutex` "
            "synchronization for shared in-memory stores, and `http.NewServeMux()` route registration "
            '(Go 1.22+ method + path patterns like `GET /tasks/{id}` with `r.PathValue("id")`).\n'
            "- Expose a reusable router constructor (e.g., `NewRouter(store)` or `RegisterRoutes(mux, h)`) "
            "so `httptest` handler tests exercise real `http.ServeMux` routing and path parameters."
        ),
        "coder": (
            "- Generate a valid `go.mod` matching the target Go version and keep package declarations "
            "consistent across sibling `.go` files in the same directory.\n"
            '- When using Go 1.22+ `http.ServeMux` path parameters (`r.PathValue("id")`), register routes '
            "in a testable router helper (`NewMux()` / `RegisterRoutes(mux)`) and ALWAYS test handlers "
            'either through that `mux.ServeHTTP(rr, req)` or by setting `req.SetPathValue("id", ...)` '
            "on `httptest.NewRequest` — calling a handler directly without `ServeMux` or `SetPathValue` "
            'leaves `r.PathValue("id")` empty.\n'
            "- Protect shared maps with `sync.RWMutex` and ensure every `*_test.go` file defines real "
            "`func Test*(t *testing.T)` functions."
        ),
        "verifier": (
            "- Verify `go.mod`, all planned `.go` source files, and `*_test.go` files with `func Test*` "
            "tests are present and compile cleanly with `go build ./...`."
        ),
        "qa_test_plan": (
            "- Use Go's stdlib `testing` and `net/http/httptest` packages with `Test command: `go test -v ./...``.\n"
            "- Require a testable `http.ServeMux` setup (or `req.SetPathValue(...)` in `httptest`) for "
            "Go 1.22+ `r.PathValue(...)` routes and concurrency tests for `sync.RWMutex`-guarded stores."
        ),
        "qa_test_gen": (
            "- Write standard Go `func Test*(t *testing.T)` tests using `testing` and `net/http/httptest`.\n"
            '- CRITICAL for Go 1.22+ `r.PathValue("id")`: NEVER invoke a handler directly on a raw '
            '`httptest.NewRequest("GET", "/tasks/123", nil)` without either routing through '
            "`mux.ServeHTTP(rr, req)` (registered with `GET /tasks/{id}`) OR calling "
            '`req.SetPathValue("id", "123")` first; otherwise `r.PathValue("id")` is `""` and returns HTTP 400.'
        ),
        "qa_diagnose": (
            "- Always inspect BOTH the `*_test.go` file AND the sibling `.go` handler/store files in the same package.\n"
            '- CRITICAL Go `net/http` check: If a handler ALREADY reads `r.PathValue("id")` and returns 400 when empty, '
            "but `*_test.go` calls `h.HandleGetTask(rr, req)` directly on `httptest.NewRequest(...)` WITHOUT routing "
            'through `http.ServeMux` or calling `req.SetPathValue("id", ...)`, that is a **QA** test-setup bug '
            "(fix `*_test.go` to route via `mux.ServeHTTP` or call `req.SetPathValue`), NOT a `CODER` bug."
        ),
        "reviewer": (
            "- Verify `go.mod`, clean error handling, `sync.RWMutex` thread safety on shared maps, and "
            "that `httptest` tests exercise real `ServeMux` routing or `req.SetPathValue` for `{id}` routes."
        ),
    },
)
