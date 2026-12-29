import numpy as np
import pytest
import trimesh

from avogen.build import heights
from avogen.build.camera import Camera


def ship(tower: float, turn: float = 0):
    parts = [trimesh.creation.box((6, 1, 10))]
    top = trimesh.creation.box((1.6, tower, 1.6))
    top.apply_translation((0, 0.5 + tower / 2, 0))
    nose = trimesh.creation.box((1.5, 1, 4))  # so that the front is known
    nose.apply_translation((1.5, 0, 7))
    mesh = trimesh.util.concatenate([*parts, top, nose])
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.radians(turn), (0, 1, 0)))
    return mesh


@pytest.mark.parametrize("turn", [0, 90, 200])
def test_a_tower_that_the_other_shape_lacks_is_taken_down(turn):
    result = heights.level(ship(3), ship(0.2, turn), -turn)
    assert result.bounds[1][1] == pytest.approx(0.7, abs=0.15)
    assert result.bounds[0].tolist() == pytest.approx(ship(3).bounds[0].tolist())


def test_equal_shapes_stay():
    assert heights.level(ship(1), ship(1), 0) is None


def test_only_an_oblique_image_knows_better():
    def poses(own, other, score=0.9):
        return {1: {1: Camera(0, own, 0, 0.9), 2: Camera(0, 40, 0, 0.9)},
                2: {1: Camera(30, own, 0, score), 2: Camera(30, other, 0, score)}}

    assert heights.judge(poses(88, 35), 1) == 2
    assert heights.judge(poses(88, 88), 1) is None
    assert heights.judge(poses(88, 35, 0.7), 1) is None
    assert heights.straight(Camera(0, -80, 0, 1)) and not heights.straight(Camera(0, 40, 0, 1))
    assert heights.between(poses(88, 35)[1], poses(88, 35)[2]) == pytest.approx(-30)
