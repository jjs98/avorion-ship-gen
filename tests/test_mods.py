import pytest

from avogen.calibration.mods import active_mods


def test_active_mods(tmp_path):
    f = tmp_path / "modconfig.lua"
    f.write_text('mods = \n{\n {workshopid = "1691539727", path = "D:\\\\x"},\n {workshopid = "2005602096", path = "y"}\n}')
    assert active_mods(f) == ["1691539727", "2005602096"]


def test_commented_mods_are_ignored(tmp_path):
    f = tmp_path / "modconfig.lua"
    f.write_text(
        'mods =\n{\n'
        ' -- {workshopid = "1111111111", path = "z"},\n'
        ' {workshopid = "2222222222", path = "y"}\n'
        '}'
    )
    assert active_mods(f) == ["2222222222"]


def test_no_mods_returns_empty_list(tmp_path):
    f = tmp_path / "modconfig.lua"
    f.write_text("scriptCachingEnabled = true\nmods = \n{\n}")
    assert active_mods(f) == []


@pytest.mark.parametrize(
    "lua, ids",
    [
        ('--[[ {workshopid = "1"} ]]\n{workshopid = "2"}', ["2"]),
        ('--[[\n{workshopid = "1"},\n{workshopid = "3"},\n]]\n{workshopid = "2"}', ["2"]),
        ('--[[ {workshopid = "1"} ]] {workshopid = "2"}', ["2"]),
        ('--[[\n{workshopid = "1"}\n]] {workshopid = "2"} -- {workshopid = "3"}', ["2"]),
        ('-- --[[\n{workshopid = "2"}', ["2"]),
        ('{path = "a--[[b", workshopid = "2"}', ["2"]),
    ],
    ids=["one line", "multi line", "code after", "code after end", "in line comment", "in string"],
)
def test_block_comments_are_ignored(tmp_path, lua, ids):
    f = tmp_path / "modconfig.lua"
    f.write_text(lua)
    assert active_mods(f) == ids
