"""Rust / Cargo skill module."""

from maca.tech_skills.base import TechSkill

RUST_SKILL = TechSkill(
    skill_id="rust",
    display_name="Rust",
    languages=("rust", "rs"),
    frameworks=("actix", "actix-web", "axum", "rocket", "tokio"),
    build_tools=("cargo",),
    file_extensions=(".rs",),
    marker_files=("Cargo.toml", "Cargo.lock", "rust-toolchain.toml"),
    task_keywords=("rust", "cargo.toml", "actix", "axum", "tokio"),
    role_instructions={
        "planner": "- Include `Cargo.toml`, `src/lib.rs`/`src/main.rs`, and unit/integration tests under `tests/`.",
        "spec": "- Specify `Cargo.toml` edition and dependencies, module tree (`mod`/`pub use`), and error types.",
        "coder": "- Generate valid `Cargo.toml` and idiomatic Rust modules using `Result`/`Option` without `.unwrap()` in production paths.",
        "verifier": "- Verify `Cargo.toml`, `src/` modules, and `#[test]` / `tests/` files compile under `cargo test`.",
        "qa_test_plan": "- Use `Test command: `cargo test`` with unit tests (`#[cfg(test)]`) and integration tests under `tests/`.",
        "qa_test_gen": "- Write deterministic `#[test]` functions covering happy paths, error variants, and edge cases.",
        "reviewer": "- Verify `Cargo.toml`, idiomatic ownership/error handling, and passing `cargo test` coverage.",
    },
)
