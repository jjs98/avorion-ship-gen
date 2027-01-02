"""The skill as AI tools find it: its files, links and the installer."""

import json
import re
import subprocess
from pathlib import Path

import pytest

from avogen import cli, install
from avogen.game import ROOT_DIR
from avogen.interior.options import ALWAYS, ARMOR, CLASSES, EXTRAS, MATERIALS, OPTIONAL
from avogen.build.turrets import KINDS
from avogen.settings import Settings, fields
from avogen.interior.targets import Targets

REPO = Path(__file__).resolve().parents[1]


def front(path):
    """The simple fields of the front matter."""
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---\n")
    return dict(re.findall(r"^(\w+): (.+)$", text.split("---")[1], re.M))


def test_the_front_matter_keeps_the_standard():
    found = front(ROOT_DIR / "SKILL.md")
    assert found["name"] == ROOT_DIR.name == install.NAME
    assert 0 < len(found["description"]) <= 1024 and ": " not in found["description"]
    assert len(found["compatibility"]) <= 500
    for folder in (".claude", ".agents"):
        short = front(REPO / folder / "skills" / install.NAME / "SKILL.md")
        assert {k: found[k] for k in short} == short


def test_versions_agree():
    version = re.search(r'^version = "(.+)"', (ROOT_DIR / "pyproject.toml").read_text(), re.M)[1]
    assert f'version: "{version}"' in (ROOT_DIR / "SKILL.md").read_text(encoding="utf-8")
    plugin = json.loads((REPO / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert plugin["version"] == version


def test_the_reference_names_every_setting():
    text = (ROOT_DIR / "references" / "settings.md").read_text(encoding="utf-8")
    names = [f.name for f in (*fields(Settings), *fields(Targets))]
    for name in (*names, *CLASSES, *ARMOR, *MATERIALS, *ALWAYS, *OPTIONAL, *EXTRAS, *KINDS):
        assert f"`{name}`" in text, name


def test_the_example_of_the_skill_is_a_ship(tmp_path):
    text = (ROOT_DIR / "SKILL.md").read_text(encoding="utf-8")
    code = re.search(r"```python\n(.+?)```", text, re.S)[1]
    script = tmp_path / "ship.py"
    script.write_text(code.replace("templates =", "unused ="), encoding="utf-8")
    hull, settings, _ = cli.load(script)
    assert settings.ship_class == "fighter" and 100 < len(hull.blocks) < 1000


@pytest.mark.parametrize("given, text", [
    ({"size": 3}, 'ship: there is no "size"'), ({"material": "Wood"}, "Iron, Titanium"),
    ({"ship_class": "hunter"}, "fighter"), ({"targets": {"slots": 3}}, "min_slots"),
    ({"length": 0}, "length"), ({"amounts": {"Gyro": "lots"}}, "less, normal, more"),
])
def test_wrong_settings_say_what_is_possible(given, text):
    with pytest.raises(ValueError, match=re.escape(text)):
        Settings.read(given)


def test_materials_go_by_name_or_number():
    assert Settings.read({"material": "trinium"}).material == Settings(material=3).material == 3


def test_of_several_materials_the_first_is_the_main_one():
    settings = Settings.read({"material": ["Iron", "titanium"]})
    assert settings.material == 0 and settings.options().highest == 1
    for given in ([], ["Iron", "Wood"]):
        with pytest.raises(ValueError, match="material"):
            Settings.read({"material": given})


def test_the_installer_copies_and_replaces_only_the_skill(tmp_path, capsys):
    assert cli.main(["install", "--project", str(tmp_path)]) == 0
    for folder in (".claude", ".agents"):
        copy = tmp_path / folder / "skills" / install.NAME
        assert (copy / "SKILL.md").is_file() and (copy / "src" / "avogen" / "cli.py").is_file()
        assert (copy / "data" / "components.json").is_file() and not (copy / ".venv").exists()
    claude = tmp_path / ".claude" / "skills" / install.NAME
    stale = claude / "src" / "avogen" / "old.py"
    stale.write_text("x")
    again = ["install", "--tools", "claude", "--project", str(tmp_path)]
    assert cli.main(again) == 0 and not stale.exists()
    assert [path.name for path in claude.parent.iterdir()] == [install.NAME]
    (claude / "ships").mkdir()
    assert cli.main(again) == 1 and "ships" in capsys.readouterr().err
    foreign = tmp_path / ".agents" / "skills" / install.NAME
    (foreign / "SKILL.md").write_text("---\nname: other\n---\n", encoding="utf-8")
    assert cli.main(["install", "--tools", "others", "--project", str(tmp_path)]) == 1
    assert (foreign / "SKILL.md").is_file() and "not this skill" in capsys.readouterr().err


def test_the_installer_leaves_the_links_of_this_repo(capsys):
    assert cli.main(["install", "--project", str(REPO)]) == 1
    assert "only points" in capsys.readouterr().err


def test_a_new_script_does_not_replace_one(tmp_path):
    assert cli.main(["new", str(tmp_path / "a")]) == 0
    assert cli.main(["new", str(tmp_path / "a")]) == 1


def test_the_game_is_found_below_its_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("AVORION_DIR", str(tmp_path))
    assert cli.main(["check"]) == 1
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "AvorionServer").write_text("")
    assert cli.main(["check"]) == 0


def test_files_of_the_skill_stay_small_enough_for_the_review():
    tracked = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", str(ROOT_DIR)], cwd=REPO,
                             capture_output=True, text=True, check=True).stdout.splitlines()
    files = [REPO / name for name in tracked if (REPO / name).is_file()]
    assert files and [f.name for f in files if f.stat().st_size >= 256 * 1024] == []
