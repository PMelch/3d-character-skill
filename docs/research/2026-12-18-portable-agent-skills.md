# Portable Agent Skills: Stand 18. Dezember 2026

Diese Recherche beschreibt den am **18.12.2026** zugänglichen Stand der
Primärdokumentation. Sie behauptet keine Entwicklungen nach diesem Datum.

## Gemeinsames Format

Der offene Agent-Skills-Standard definiert einen Ordner mit `SKILL.md`,
YAML-Frontmatter (`name`, `description`) und optionalen Skripten, Referenzen und
Assets. Der Name muss zum Skill-Ordner passen. `license`, `compatibility` und
`metadata` sind optionale Felder; `allowed-tools` ist experimentell. Das Format
standardisiert Inhalte, nicht die Bereitstellung von GPU, Shell, Konten oder
Werkzeugberechtigungen. [Spezifikation](https://agentskills.io/specification)

Gute portable Skills laden Details erst bei Bedarf, bündeln tatsächlich
wiederverwendbare Hilfsskripte und halten produktspezifische Erweiterungen aus
dem gemeinsamen Ablauf heraus. Ein Kopieren des Prompts allein ersetzt keine
Laufzeitprüfung. Diese Trennung bestimmt die Struktur dieses Repositories.
[Best Practices](https://agentskills.io/skill-creation/best-practices)

## Wo die Clients suchen

| Client / Oberfläche | Projekt | Benutzer |
| --- | --- | --- |
| Codex | `.agents/skills` | `~/.agents/skills` |
| Claude Code | `.claude/skills` | `~/.claude/skills` |
| Gemini CLI | `.agents/skills` oder `.gemini/skills` | entsprechende Verzeichnisse unter `~` |
| Cursor / Grok Build Agents Window | `.agents/skills` oder `.cursor/skills` | entsprechende Verzeichnisse unter `~` |
| Grok Terminal UI | `.grok/skills` | `~/.grok/skills` oder `~/.agents/skills` |

Codex unterstützt Symlinks; mehrere gleichnamige Skills werden nicht
zusammengeführt. Die optionale `agents/openai.yaml` bleibt eine Erweiterung.
Die aktuelle OpenAI-Dokumentation unterscheidet außerdem lokale Skills von
Plugins als Distributionspaket. Für einen einzigen lokalen Skill mit eigenen
CLI-Werkzeugen genügt hier der direkte Skill-Ordner.
[OpenAI: Build skills](https://learn.chatgpt.com/docs/build-skills)

Claude Code unterstützt `SKILL.md`, direkte `/skill-name`-Aufrufe und
Symlink-Ordner. Claude-spezifische Frontmatter-Erweiterungen oder dynamische
Shell-Injektion sind nicht Teil unseres portablen Kerns. Persönliche lokale
Skills sind nicht automatisch in Cloud-/Cowork-Sitzungen vorhanden.
[Claude Code: Skills](https://code.claude.com/docs/en/skills)

Gemini CLI dokumentiert native Agent Skills und `.agents/skills` als Alias,
sowie Installieren, Verlinken und Neuladen per CLI. Der Alias hat innerhalb
einer Scope-Stufe Vorrang vor `.gemini/skills`.
[Gemini CLI: Agent Skills](https://geminicli.com/docs/cli/skills/)

Die bisherige Cursor-Skills-URL leitet beim Abruf auf die Grok-Build-Dokumentation
weiter. Dort werden Agents Window und Terminal UI ausdrücklich unterschieden.
Projekt-Skills eignen sich für versionierte Team-Nutzung; persönliche
Verzeichnisse und Cloud-Synchronisation haben unterschiedliche Regeln.
[Cursor/Grok: Agent skills](https://docs.grok.com/build/agents-window/skills)

## Umsetzung in diesem Repo

- Eine Quelle unter `skills/game-character-workflow`; installierte Kopien enthalten
  alle benötigten Skripte und Referenzen. Keine MCP- oder ChatGPT-Toolbindung.
- Der Installer fragt nach `.agent/skills`, `.claude/skills` oder
  `.config/ai-skills`. **`.agent` ist eine gewählte Ablage, nicht `.agents`.**
  Zusätzliche Erkennungslinks registrieren die Ablage bei den ausgewählten Clients.
- Kopieren funktioniert ohne Symlink-Rechte; Erkennungslinks fallen bei Bedarf
  auf Kopien zurück. Konflikte werden vor Änderungen geprüft, Updates behalten Backups.
- Login/Freigaben werden vom Menschen lokal erledigt. Ein Konto auf Rechner A
  gewährt Rechner B keine Anmeldung; ein Skill transportiert keine Tokens.
- Python-/GPU-Umgebungen, Blender, Modellgewichte und Referenzbilder bleiben
  außerhalb des Repositories. Backend-Identitäten bleiben gepinnt.
- Client-Portabilität und Modell-Plattformunterstützung werden getrennt geprüft:
  lokale Dateiregistrierung ist kein Nachweis funktionierender Inferenz.

Der hier verfügbare lokale Codex-Validator akzeptierte das standardkonforme
optionale `compatibility`-Feld noch nicht. Deshalb stehen Laufzeitvoraussetzungen
im Markdown; das ausgelieferte Frontmatter bleibt bei Name, Beschreibung und
Lizenz. Das ist eine konkret beobachtete Validator-Differenz, keine Änderung
der offenen Spezifikation.

## Grenzen der Recherche und Tests

Die Kompatibilität der Ablageorte ist dokumentiert; das tatsächliche Verhalten
jedes Client-Releases muss nach Installation im jeweiligen Skill-Menü bestätigt
werden. Dieses Repository automatisiert Dateierzeugung und Laufzeitprüfungen,
aber simuliert keine Agenten-Gespräche als Beweis für identische Ergebnisse.
Native Windows-Inferenz ist nicht qualifiziert; Windows-Nutzer verwenden für
Rekonstruktion WSL2/Linux. GPU- und Downloadrechte bleiben Sache des Zielrechners.
