# Notes for AI tools

This repo is a skill that builds ships for the game Avorion.

- **Build or change a ship:** read and follow `skills/avorion-ship-builder/SKILL.md`.
- **Work on the skill itself:** read on.

## Structure

| Place | Content |
|---|---|
| `skills/avorion-ship-builder/` | the whole skill, works on its own: guide, Python code, measurements |
| `…/src/avogen/model/` | basic shapes (`parts.py`), pictures (`picture.py`), 3D view (`viewer.*`) |
| `…/src/avogen/build/` | block types, checks, turret bases, turret designs |
| `…/src/avogen/interior/` | armor, interior, values, targets |
| `…/src/avogen/calibration/` | measurements and test on the game's server |
| `.claude/skills/`, `.agents/skills/` | only pointers to the skill, for work in this repo |
| `tests/` | tests |

## Rules

- Tools via mise: `mise run setup`, `mise run test`, `mise run test-game` (needs Avorion).
- Changes go through a feature branch and a pull request; `main` is protected.
- All blocks touch exactly and never overlap; `check_ship` must stay empty.
- New ships get a windowless hull, no smart hull.
- Never change the game folder or existing ships. Only stop servers you started yourself.
- Do not commit built ships and template pictures (`ships/`).
- Do not commit textures, pictures or other files of the game, nor a `view.html`: there is no license for
  them. The only picture is our own `.claude-plugin/icon.png`; `tests/test_viewer.py` checks this.
- Everything in the repo is in English. The skill answers in the language of the user.
- When a command or setting changes, also update `SKILL.md`, `references/` and `README.md`.
- Files of the skill stay below 256 KiB and are plain text; larger ones hold up the review of the plugin.
