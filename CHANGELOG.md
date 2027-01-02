# Changes

## 2.1.0 (2 January 2027)

- `material` also takes a list, such as `["Iron", "Titanium"]`: the first is used for most of the ship,
  turret bases are always made of the highest. The guide has advice for starter ships, and `build` names
  the amount of each material.
- Turrets avoid places with hull in their line of fire to the bow; `preview` and `build` name those
  that have some.
- Cargo becomes one large block where there is room, instead of many small ones: it holds more.
- Without a shield (iron, titanium) the interior has fewer, larger blocks.
- Less blocky shapes: `box(round=..., flat=...)` and `rounded()` for outlines; own designs are curved.

## 2.0.0 (31 December 2026)

- The skill is now called `avorion-ship-builder`; guide, commands, settings and output are in English. It
  still answers in the language of the user.
- **Old scripts need changes:** `schiff` → `ship`, `vorlagen` → `templates`, English names of materials
  and views. Commands: `neu` → `new`, `ansehen` → `preview`, `bauen` → `build`, `testen` → `test`,
  `zeigen` → `show`, `uebernehmen` → `save`, `umgebung` → `check`, `installieren` → `install`.
- The README says what the skill runs, reads and writes; commands use the locked dependencies.

## 1.1.0 (31 December 2026)

- `zeigen`: 3D view in the browser with the textures of the installed game and a cut through the interior.

## 1.0.0 (31 December 2026)

- The app has become a skill: the AI models the shape itself from basic shapes.
- Works with Claude Code, Codex, Gemini CLI, Cursor, GitHub Copilot and others that read `SKILL.md`.
- Removed: web interface, shapes and pictures from local AI models. The old state is commit `ddfaa6d`.
