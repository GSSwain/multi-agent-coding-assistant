# Security Policy

Thank you for helping keep **Swainiti** (formerly MACA / `multi-agent-coding-assistant`) and its users safe.

## Supported Versions

> [!WARNING]
> **Swainiti is still in active Alpha development (`1.0.0a*`).** Expect breaking changes and unfinished features. Security fixes are applied on a best-effort basis to the latest `main` branch.

| Version | Supported |
| :--- | :--- |
| `main` / latest `1.0.0a*` (Alpha) | Yes (best-effort) |
| Older commits / tags | No |

## Reporting a Vulnerability

Please **do not** disclose security vulnerabilities in public GitHub issues, discussions, or pull requests.

Instead, report vulnerabilities privately through **[GitHub Private Vulnerability Reporting](https://github.com/GSSwain/multi-agent-coding-assistant/security/advisories/new)**.

When submitting a report, please include:
- A clear description of the vulnerability and potential impact.
- Steps to reproduce or a minimal proof of concept.
- The affected commit, version, or component (e.g., CLI, Dev Container scripts, web access tool, agent sandbox).
- Any suggested remediation, if known.

## Response Expectations

- We aim to acknowledge new reports within **3 business days**.
- We will provide a status update or remediation plan once the issue has been triaged.
- After a fix is merged and released, we will coordinate disclosure details with the reporter.

## Security Architecture

For details on Swainiti's runtime guardrails, sandboxing, supply-chain controls, and alignment with the OWASP Top 10 for LLM Applications (2026), see [docs/security.md](docs/security.md).
