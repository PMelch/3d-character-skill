# 3D Character Skill

Ein portabler Agent Skill für die Erstellung von 3D-Spielcharakteren: von
Referenzbildern und Rekonstruktion über Texturen, Rigging und Animation bis zur
Prüfung des tatsächlich exportierten Assets. Für **Codex, Claude Code, Gemini CLI
und Cursor/Grok Build**.

Das Repo enthält den Workflow und die eigenen Werkzeuge — keine Modellgewichte,
Python-Umgebungen, Blender-Installation, Konten oder privaten Projekt-Assets.

## Auf dem anderen Rechner starten

```sh
git clone https://github.com/PMelch/3d-character-skill.git
cd 3d-character-skill
python3 scripts/install_skill.py
```

Der Installer fragt, wohin der Skill soll:

1. `.agent/skills`
2. `.claude/skills`
3. `.config/ai-skills`

Standardmäßig beziehen sich diese Pfade auf dein Benutzerverzeichnis. Für ein
Projekt: `python3 scripts/install_skill.py --scope project --project /pfad/zum/spiel`.
Zusätzliche Erkennungslinks sorgen dafür, dass die Clients den gewählten
Ablageort finden. `.agent/skills` ist dabei absichtlich nicht das offizielle
`.agents/skills`. Ohne Symlink-Rechte werden Kopien verwendet. Bestehende,
abweichende Skills werden nicht still überschrieben; `--update` behält Backups.

Danach den Agenten neu laden und im Skill-Menü nach `game-character-workflow`
suchen. Ein geeigneter erster Auftrag:

> Nutze game-character-workflow. Lies zuerst references/setup.md, prüfe diesen
> Rechner und richte die passenden Tools ein. Frage mich, wenn ein lokaler Login
> oder eine Modellfreigabe erforderlich ist. Erstelle noch keinen Charakter.

Für einen nichtinteraktiven Agenten, beispielsweise:

```sh
python3 scripts/install_skill.py --layout ai-skills --register codex claude gemini cursor grok
```

Beim optionalen `--mode symlink` muss der Checkout am selben Ort bleiben.
Die Standardkopie ist vom Checkout unabhängig.

Weitere Optionen: `--target /eigener/skills-ordner`, `--register none`,
`--register grok-cli`, `--mode symlink`. `--target` bezeichnet den übergeordneten
Skills-Ordner; der Installer hängt `game-character-workflow` an.

## Was enthalten ist

| Werkzeug / Backend | Zweck | Laufzeit |
| --- | --- | --- |
| Hunyuan3D-2mv | Rekonstruktion aus vier Ansichten | PyTorch, MPS / CUDA / CPU |
| Hunyuan3D 2.1 Shape | Geometrie aus einem Bild | PyTorch, MPS / CUDA / CPU |
| TRELLIS.2 MLX | Native Apple-Rekonstruktion und PBR-Export | Apple Silicon, MLX/Metal |
| TRELLIS.2 CUDA | Offizielle Microsoft-Pipeline | Linux, NVIDIA CUDA |
| Paint 2.1 Adapter | Separate Texturierung eines statischen Meshes | Apple Silicon, MPS; experimentell |
| Blender-Skripte | Retopologie, Projektion, Atlas und Budget-Export | Native Blender-Installation |
| Benchmark-Runner | Wiederholbare Objekt-/Modellvergleiche | Getrennte Prozesse und Modellumgebungen |

Der Skill beschreibt Rigging, Gesicht, Animation und Engine-Abnahme. Die
Rekonstruktionsskripte erzeugen **statische Ausgangsmodelle**; ein automatisch
fertig geriggter Spielecharakter wird dadurch nicht versprochen.

## Tools einrichten

Python 3.10+ zum Starten, Git und [uv](https://docs.astral.sh/uv/getting-started/installation/)
werden benötigt; die Installer richten eigene Python-Versionen pro Backend ein.
Für Rekonstruktion unter Windows bitte WSL2/Linux verwenden. Eine lokale
Skill-Installation allein installiert noch keine Modelle.

```sh
SKILL="$PWD/skills/game-character-workflow"
python3 "$SKILL/scripts/setup_environment.py" doctor

# Apple Silicon: zuerst nur Laufzeit, ohne große Downloads
python3 "$SKILL/scripts/setup_environment.py" install --backend trellis2mlx --runtime-only

# Login im eigenen Terminal, Token nur dort eingeben
python3 "$SKILL/scripts/setup_environment.py" auth --backend trellis2mlx --interactive
python3 "$SKILL/scripts/setup_environment.py" auth --backend trellis2mlx

# Erst nach Modellfreigabe: Gewichte herunterladen und prüfen
python3 "$SKILL/scripts/setup_environment.py" install --backend trellis2mlx
python3 "$SKILL/scripts/setup_environment.py" verify-weights --backend trellis2mlx --online-checksums
python3 "$SKILL/scripts/setup_environment.py" probe --backend trellis2mlx
```

Die Beispiele gelten für eine POSIX-Shell. `SKILL` kann stattdessen auf die
installierte Kopie zeigen. Standardablage der Laufzeiten:
`~/.local/share/3d-character-skill`; `CHARACTER_TOOL_ROOT` oder `--tool-root`
ändert sie. Jede Modellumgebung bleibt getrennt.

TRELLIS benötigt die Freigabe für exakt
[facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m).
Ein Read-Token reicht für Downloads, ersetzt aber nicht die Modellfreigabe.
Anträge können auf Prüfung warten. Accounts und Tokens werden nicht zwischen
Rechnern übertragen. Details und Befehle für Linux, Blender, andere Backends und
Paint stehen in der [Setup-Anleitung für Agenten und Menschen](skills/game-character-workflow/references/setup.md).

## Benchmarks und echte Abnahme

Die [Suite-Vorlage](skills/game-character-workflow/assets/benchmark-suite.example.json)
enthält bewusst keine Bilder. Trage eigene, bereits freigestellte Referenzen und
die tatsächlichen Tool-Pfade ein. Ein Vorabplan führt keine Inferenz aus:

```sh
python3 "$SKILL/scripts/benchmark_reconstruction.py" \
  --suite meine-suite.json --output results/plan --preflight
# Mit vorhandenen Eingaben und einem frischen Ausgabeordner:
python3 "$SKILL/scripts/benchmark_reconstruction.py" \
  --suite meine-suite.json --output results/vergleich-01 --execute
```

Einzelbild- und Mehransichtsverfahren sowie Shape-only- und PBR-Laufzeiten
bleiben getrennt. Berichte enthalten Einstellungen, Hashes, Geometrie und Fehler;
visuelle Qualität und Engine-Verhalten brauchen echte Render-/Importprüfungen.
[Benchmark-Details](skills/game-character-workflow/references/model-benchmarks.md).

## Für Mitwirkende und andere Agenten

- [AGENTS.md](AGENTS.md): Repository pflegen und einen neuen Rechner einrichten.
- [Recherche: portable Skills, Stand 18.12.2026](docs/research/2026-12-18-portable-agent-skills.md): Primärquellen und Kompatibilitätsentscheidungen.
- [Validierung](docs/VALIDATION.md): Was geprüft wird und was offen bleibt.
- [Drittanbieter](THIRD_PARTY.md): Modell-/Toolquellen und getrennte Lizenzen.

```sh
python3 scripts/check_repository.py
python3 -m unittest discover -s tests -v
```

MIT für den eigenen Code und die Dokumentation. Heruntergeladene Tools und
Modelle behalten ihre jeweiligen Lizenzen. Private Deploy-Keys und Tokens gehören
nicht in dieses Repo; zum Klonen des öffentlichen Repos ist kein GitHub-Login nötig.
