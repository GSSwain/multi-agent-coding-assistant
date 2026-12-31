"""JavaScript / TypeScript / Node.js skill module."""

from swainiti.tech_skills.base import TechSkill

NODE_TS_SKILL = TechSkill(
    skill_id="node_ts",
    display_name="Node.js / TypeScript",
    languages=("javascript", "typescript", "js", "ts", "node", "nodejs"),
    frameworks=(
        "react",
        "nextjs",
        "next.js",
        "express",
        "nestjs",
        "vue",
        "angular",
        "svelte",
        "vite",
    ),
    build_tools=("npm", "pnpm", "yarn", "vitest", "jest"),
    file_extensions=(".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"),
    marker_files=("package.json", "tsconfig.json"),
    task_keywords=(
        "typescript",
        "javascript",
        "node.js",
        "nodejs",
        "package.json",
        "react",
        "next.js",
        "express",
        "nestjs",
    ),
    role_instructions={
        "planner": (
            "- Include `package.json` (with `scripts`, `engines`, dependencies), `tsconfig.json` "
            "(for TypeScript), framework config, and `*.test.*`/`*.spec.*` test files."
        ),
        "spec": (
            "- Specify `package.json` scripts (`build`, `test`), module format (ESM vs CJS consistently), "
            "`tsconfig.json` compiler options when using TypeScript, and test runner configuration."
        ),
        "coder": (
            '- Keep ESM/CJS imports and `package.json` `"type"` consistent across all source and test files, '
            "and include `package.json` (plus `tsconfig.json` for TypeScript)."
        ),
        "verifier": (
            "- Verify `package.json` (and `tsconfig.json` for TypeScript), entrypoint modules, and test files exist."
        ),
        "qa_test_plan": (
            "- Specify `Test command: `npm test`` (or `node --test` / `vitest` / `jest` matching `package.json`)."
        ),
        "qa_test_gen": (
            "- Match the project's configured test runner and module format (ESM vs CJS) cleanly."
        ),
        "reviewer": (
            "- Verify `package.json` scripts, TypeScript strictness (`tsconfig.json`), consistent module imports, "
            "and meaningful automated tests."
        ),
    },
)
