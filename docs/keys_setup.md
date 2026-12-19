# Secure Key Setup Guide for MACA

MACA reads `GEMINI_API_KEY` and `CLAUDE_API_KEY` from the process environment. Use your OS keyring/credential store rather than plain-text shell files.

## 1. Acquire Keys
- **Google Gemini:** [Google AI Studio](https://aistudio.google.com/) → **Get API key** → **Create API key** (also enables Gemini Google Search grounding for `ResearcherAgent` official-docs discovery).
- **Anthropic Claude:** [Anthropic Console](https://console.anthropic.com/) → **API Keys** → **Create Key**.
- **Google Programmable Search (Optional, for `ResearcherAgent` official docs search):** Create a [Programmable Search Engine](https://programmablesearchengine.google.com/) (`GOOGLE_SEARCH_CX`) and a [Custom Search JSON API key](https://developers.google.com/custom-search/v1/introduction) (`GOOGLE_SEARCH_API_KEY`). If unset, `ResearcherAgent` automatically falls back to Gemini Google Search grounding when `GEMINI_API_KEY` is configured.

## 2. Linux (`secret-tool` / GNOME Keyring)
1. Install `secret-tool` (`sudo apt install libsecret-tools` or `sudo dnf install libsecret`).
2. Store keys:
   ```bash
   secret-tool store --label="MACA Gemini API Key" service maca key GEMINI_API_KEY
   secret-tool store --label="MACA Claude API Key" service maca key CLAUDE_API_KEY
   ```
3. Load in `~/.bashrc` (or `~/.zshrc`):
   ```bash
   cat <<'EOF' >> ~/.bashrc
   export GEMINI_API_KEY="$(secret-tool lookup service maca key GEMINI_API_KEY 2>/dev/null)"
   export CLAUDE_API_KEY="$(secret-tool lookup service maca key CLAUDE_API_KEY 2>/dev/null)"
   EOF
   source ~/.bashrc
   ```
4. Headless/CI fallback: `export GEMINI_API_KEY="..." CLAUDE_API_KEY="..."`.

## 3. Windows (PowerShell)
- **Windows Credential Manager (Recommended):**
  ```powershell
  Install-Module -Name CredentialManager -Scope CurrentUser
  New-StoredCredential -Target "GEMINI_API_KEY" -UserName "$env:USERNAME" -Password "YOUR_GEMINI_API_KEY" -Persist LocalMachine
  New-StoredCredential -Target "CLAUDE_API_KEY" -UserName "$env:USERNAME" -Password "YOUR_CLAUDE_API_KEY" -Persist LocalMachine

  if (!(Test-Path -Path $PROFILE)) { New-Item -ItemType File -Path $PROFILE -Force | Out-Null }
  Add-Content -Path $PROFILE -Value @'
  $g = Get-StoredCredential -Target "GEMINI_API_KEY"; if ($g) { $env:GEMINI_API_KEY = $g.GetNetworkCredential().Password }
  $c = Get-StoredCredential -Target "CLAUDE_API_KEY"; if ($c) { $env:CLAUDE_API_KEY = $c.GetNetworkCredential().Password }
  '@
  . $PROFILE
  ```
- **Session / User Env Alternatives:**
  ```powershell
  # Current session
  $env:GEMINI_API_KEY="YOUR_GEMINI_API_KEY"; $env:CLAUDE_API_KEY="YOUR_CLAUDE_API_KEY"
  # Persistent user env (restart terminal)
  setx GEMINI_API_KEY "YOUR_GEMINI_API_KEY"; setx CLAUDE_API_KEY "YOUR_CLAUDE_API_KEY"
  ```

## 4. macOS (Keychain + `~/.zshenv`)
```bash
security add-generic-password -a "$USER" -s "GEMINI_API_KEY" -w "YOUR_GEMINI_API_KEY"
security add-generic-password -a "$USER" -s "CLAUDE_API_KEY" -w "YOUR_CLAUDE_API_KEY"

printf "%s\n" "export GEMINI_API_KEY=\"\$(security find-generic-password -a \"\$USER\" -s \"GEMINI_API_KEY\" -w 2>/dev/null)\"" >> ~/.zshenv
printf "%s\n" "export CLAUDE_API_KEY=\"\$(security find-generic-password -a \"\$USER\" -s \"CLAUDE_API_KEY\" -w 2>/dev/null)\"" >> ~/.zshenv
source ~/.zshenv
```

## 5. Dev Containers & GitHub Codespaces
OS keyrings (`secret-tool`, macOS Keychain, Windows Credential Manager) are not available inside headless Linux containers. Inject keys via environment forwarding or platform secrets instead of committing `.env` files:

- **VS Code / JetBrains / DevPod (`.devcontainer/devcontainer.json`):** Export `GEMINI_API_KEY` and `CLAUDE_API_KEY` in your host shell (loaded from your host keyring as shown above) before opening the devcontainer. The repository's `.devcontainer/devcontainer.json` forwards them automatically via `remoteEnv`:
  ```json
  "remoteEnv": {
    "GEMINI_API_KEY": "${localEnv:GEMINI_API_KEY}",
    "CLAUDE_API_KEY": "${localEnv:CLAUDE_API_KEY}",
    "GOOGLE_SEARCH_API_KEY": "${localEnv:GOOGLE_SEARCH_API_KEY}",
    "GOOGLE_SEARCH_CX": "${localEnv:GOOGLE_SEARCH_CX}"
  }
  ```
- **GitHub Codespaces:** Add `GEMINI_API_KEY` and `CLAUDE_API_KEY` under **Settings → Codespaces → Secrets** (or repository Codespaces secrets); they are injected directly into the container environment.
- **Persistent `~/.maca/` state:** Mount a named volume to `/home/<user>/.maca` (configured by default in `.devcontainer/devcontainer.json`) so `~/.maca/permissions.json`, `~/.maca/local_model.env`, and `~/.maca/knowledge/` persist across container rebuilds.

## 6. Verify
- **Linux:** `secret-tool lookup service maca key GEMINI_API_KEY >/dev/null && echo "OK (${#GEMINI_API_KEY} chars)"`
- **Windows:** `(Get-StoredCredential -Target "GEMINI_API_KEY") -ne $null; "Len: $($env:GEMINI_API_KEY.Length)"`
- **macOS:** `security find-generic-password -a "$USER" -s "GEMINI_API_KEY" -w >/dev/null && echo "OK (${#GEMINI_API_KEY} chars)"`
- **Dev Container / Codespaces:** `[ -n "$GEMINI_API_KEY" ] && echo "OK (${#GEMINI_API_KEY} chars)"`
