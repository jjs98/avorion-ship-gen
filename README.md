# Avorion Ship Builder

A skill for AI tools: you show pictures or describe a ship, the AI models it, fits it out for
[Avorion](https://store.steampowered.com/app/445220/Avorion/) and puts it into your ship folder.
It talks to you in your language.

- **Shape** from spheres, tubes, rounded boxes, plates and slopes, after your templates or freely designed
- **Interior** by class: engines, gyros, power, quarters, shield, cargo, armor
- **Turrets** with their own designs in the colours of the ship
- **Targets** for cost, system slots, speed, agility, torpedoes and fighters
- **Test** on a separate server of the game, without touching your saves

## Requirements

- [uv](https://docs.astral.sh/uv/) (also via [mise](https://mise.jdx.dev)); it sets up the rest on the first start
- an AI tool that can look at pictures and run commands
- Avorion, only for the test and for flying. It is found through Steam, otherwise set `AVORION_DIR`.

You need neither a graphics card nor local AI models.

## Install

**Claude Code**, as a plugin:

```
/plugin marketplace add jjs98/avorion-ship-gen
/plugin install avorion-ship-builder@avorion-ship-builder
```

**Claude app:** Customize → Plugins → Add → Add marketplace, enter `jjs98/avorion-ship-gen`, then add the
plugin. The skill needs a session that can run commands on your computer.

**All tools**, by copying the skill for all your projects:

```
git clone https://github.com/jjs98/avorion-ship-gen
cd avorion-ship-gen
uv run --locked --project skills/avorion-ship-builder avorion-ship-builder install
```

| Tool | Folder | only this one |
|---|---|---|
| Claude Code | `~/.claude/skills` | `--tools claude` |
| Codex, Gemini CLI, Cursor, GitHub Copilot and others | `~/.agents/skills` | `--tools others` |

`--project <folder>` installs it for one project only. Repeat the command after an update.

For tools without skills, tell the AI to read and follow `skills/avorion-ship-builder/SKILL.md`.
If you work directly in this repo, there is nothing to install.

## Use

Type `/avorion-ship-builder` in Claude Code, or just say what you want:

> Build me an Avorion ship after these pictures: freighter, 80 m, at most 500,000 credits.

The AI asks for what is missing, shows you pictures and changes what you do not like. Straight views from
the front, the side and the top work best. At the end a 3D view opens that you can turn, with the textures
of your game and a cut through the interior. The working files are in `ships/<name>/`; with `ship.py` a
ship can be changed again later.

## What a ship costs

Three test runs (31 December 2026), each from the first question to the server test, without later changes:

| Ship | Model | newly read | output | from the cache | time |
|---|---|---|---|---|---|
| Space fighter after 5 pictures | Claude Opus 5.6 | 126,000 | 22,000 | 1.7 m | 15 min |
| Freighter after 5 pictures | Claude Opus 5.6 | 120,000 | 25,000 | 1.6 m | 12 min |
| Mining barge after a description | Claude Sonnet 5.6 | 82,000 | 10,000 | 1.3 m | 9 min |

"Newly read" includes about 48,000 tokens the tool itself needs at the start. "From the cache" is the same
conversation read again in each of the roughly 20 steps and only counts for a fraction. Your computer does
the building and testing itself; that costs no tokens.

## Commands

The AI calls them itself, but they also work by hand (`uv run --locked --project
skills/avorion-ship-builder avorion-ship-builder …`, or `mise run ship -- …` in this repo):

| Command | Purpose |
|---|---|
| `new <folder>` | create an empty script |
| `preview <ship.py>` | picture of the hull next to the templates |
| `build <ship.py>` | interior and turrets, writes `ship.xml` and `ship.png` |
| `test <ship.xml>` | load it on the game's server and compare the values |
| `show <ship.xml>` | 3D view with the textures of the game in the browser, writes `view.html` |
| `save <ship.xml> <name>` | put it into the ship folder, never overwrites |
| `check` | shows whether the game and the ship folder are found |
| `install` | set up the skill for AI tools |

All settings of a ship: [settings.md](skills/avorion-ship-builder/references/settings.md).

## What it runs, reads and writes

- **Runs** the Python code in this repo through `uv`, including the script `ship.py` the AI writes. `test`
  starts the `AvorionServer` of your installed game on your computer and stops only that one again.
- **Downloads** Python if needed, and `numpy`, `pillow` and `scipy` from PyPI, in the versions fixed in
  `uv.lock`. This happens through `uv` on the first start.
- **Sends nothing:** the code makes no network requests of its own, has no telemetry and needs no account.
- **Reads** the Steam folder (on Windows from the registry) to find the game, and its textures for the 3D view.
- **Writes** next to `ship.py`, into `~/.cache/avorion-ship-builder` (test server), with `save` one new file
  into the ship folder of the game, and with `install` a copy of the skill into the folders above.

## Textures

This repo contains no files of Avorion. The 3D view reads the textures from your installed game and packs
them into `view.html`. That file is only for you: please do not publish it.

## Limits

- The test checks loading, system slots, price and turn rates. It is not a test flight.
- Everything that involves the game is only checked on Windows; on Linux the tests run without the game.
- Slopes in all directions only exist for spheres; tapered tubes have fine steps.
- Lettering and very fine patterns are not possible. At most 8 colours and 4000 blocks.
- The block values were measured in the game (December 2026). They may differ after an update of the game.

## Develop

```
mise install
mise run setup
mise run test        # without the game
mise run test-game   # with the server of the game
```

Structure and rules are in [AGENTS.md](AGENTS.md), the measurements in [docs/measurements](docs/measurements),
changes in [CHANGELOG.md](CHANGELOG.md). License: [MIT](LICENSE).

Not an official project of Boxelware. Avorion belongs to its owners.
