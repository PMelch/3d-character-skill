# Portable Agent Skills: as of December 18, 2026

This research records the primary documentation available on **December 18,
2026**. It makes no claims about developments after that date.

## Shared format

The open Agent Skills standard defines a directory containing `SKILL.md`, YAML
frontmatter (`name`, `description`), and optional scripts, references, and assets.
The name must match the skill directory. `license`, `compatibility`, and
`metadata` are optional; `allowed-tools` is experimental. The format standardizes
content, not the provision of GPUs, shells, accounts, or tool permissions.
[Specification](https://agentskills.io/specification)

Portable skills load details when needed, bundle reusable scripts, and keep
product-specific extensions out of the shared workflow. Copying a prompt alone
does not replace runtime validation. This separation informs the repository's
structure.
[Best practices](https://agentskills.io/skill-creation/best-practices)

## Client discovery locations

| Client / surface | Project | User |
| --- | --- | --- |
| Codex | `.agents/skills` | `~/.agents/skills` |
| Claude Code | `.claude/skills` | `~/.claude/skills` |
| Gemini CLI | `.agents/skills` or `.gemini/skills` | Corresponding directories under `~` |
| Cursor / Grok Build Agents Window | `.agents/skills` or `.cursor/skills` | Corresponding directories under `~` |
| Grok Terminal UI | `.grok/skills` | `~/.grok/skills` or `~/.agents/skills` |

Codex supports symlinks; skills sharing a name are not merged. The optional
`agents/openai.yaml` remains an extension. OpenAI's current documentation also
distinguishes local skills from plugins as distribution packages. A direct skill
directory is sufficient here for one local skill with its own CLI tools.
[OpenAI: Build skills](https://learn.chatgpt.com/docs/build-skills)

Claude Code supports `SKILL.md`, direct `/skill-name` invocation, and symlinked
directories. Claude-specific frontmatter extensions and dynamic shell injection
are outside this portable core. Personal local skills are not automatically
available in cloud or Cowork sessions.
[Claude Code: Skills](https://code.claude.com/docs/en/skills)

Gemini CLI documents native Agent Skills, `.agents/skills` as an alias, and CLI
commands for installing, linking, and reloading skills. Within a scope, that alias
takes precedence over `.gemini/skills`.
[Gemini CLI: Agent Skills](https://geminicli.com/docs/cli/skills/)

The former Cursor skills URL redirected to Grok Build documentation when checked.
That documentation explicitly distinguishes Agents Window from Terminal UI.
Project skills support versioned team workflows; personal directories and cloud
synchronization follow different rules.
[Cursor/Grok: Agent skills](https://docs.grok.com/build/agents-window/skills)

## Repository implementation

- One source lives under `skills/game-character-workflow`. Installed copies include
  all required scripts and references, without an MCP or ChatGPT tool dependency.
- The installer offers `.agent/skills`, `.claude/skills`, or `.config/ai-skills`.
  **`.agent` is a selected storage location, distinct from `.agents`.** Discovery
  links register that location with the selected clients.
- Copying requires no symlink privileges; discovery links fall back to copies when
  needed. Conflicts are checked before changes, and updates retain backups.
- Humans perform logins and access approvals locally. An account on computer A
  does not authenticate computer B; the skill carries no tokens.
- Python/GPU environments, Blender, model weights, and reference images stay
  outside the repository. Backend identities remain pinned.
- Client portability and model platform support are checked separately: local
  file registration does not establish working inference.

The available local Codex validator did not yet accept the standard's optional
`compatibility` field. Runtime requirements therefore live in Markdown, and the
shipped frontmatter uses name, description, and license. This is an observed
validator difference, not a change to the open specification.

## Research and testing limits

Discovery locations are documented; each client release's behavior must still
be confirmed in its skill menu after installation. This repository automates
file installation and runtime checks. It does not treat simulated agent
conversations as evidence of identical results. Native Windows inference is not
qualified; use WSL2/Linux for reconstruction. GPU and download permissions depend
on the destination machine.
