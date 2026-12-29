"""The AI steps of one job (cutout, mesh) in an own process: <job folder>.

Progress goes to stdout as JSON lines. The process ends afterwards, which frees the GPU memory.
"""

import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

from PIL import Image

from avogen.shape.cutout import (
    MAX_IMAGES, NO_MEMORY, ShapeError, background_remover, check_cutout, cutout, numbered, reason,
)
from avogen.shape import guns
from avogen.shape.setup import MARKER, MODELS, MODELS_DIR, TRIPOSG_DIR

_SETUP = "Bitte einmal ausführen: mise run setup-ai"
_NO_ENVIRONMENT = f"Die KI-Umgebung fehlt oder ist unvollständig. {_SETUP}"


def _check_environment() -> None:
    packages = ("torch", "torchvision", "diffusers", "transformers", "skimage", "cv2")
    if (any(importlib.util.find_spec(name) is None for name in packages)
            or not all((MODELS_DIR / name / MARKER).is_file() for name in MODELS)
            or not (TRIPOSG_DIR / "scripts").is_dir()):
        raise ShapeError(_NO_ENVIRONMENT)
    import torch

    if not torch.cuda.is_available():
        raise ShapeError(f"Es wurde keine nutzbare NVIDIA-Grafikkarte gefunden. {_SETUP}")


def _run(folder: Path, report) -> None:
    numbers = [n for n in range(1, MAX_IMAGES + 1) if (folder / numbered("input.png", n)).is_file()]
    if len(numbers) > 1:
        _run_several(folder, numbers, report)
        return
    report(step="Bild freistellen")
    _check_environment()
    with Image.open(folder / "input.png") as picture:
        rgba = cutout(picture)
    check_cutout(rgba)
    rgba.save(folder / "cutout.png")
    _find_guns(folder, [1], report)

    report(step="3D-Form erzeugen")
    from avogen.shape.triposg import image_to_mesh

    # the cutout has a usable alpha channel, so it is not cut out a second time
    image_to_mesh(folder / "cutout.png", folder / "mesh.glb")


def _find_guns(folder: Path, numbers: list[int], report) -> None:
    """The ship also gets built without them, whatever goes wrong here."""
    report(step="Geschütze und Cockpit suchen")
    try:
        pictures = {}
        for n in numbers:
            with Image.open(folder / numbered("cutout.png", n)) as picture:
                pictures[n] = picture.convert("RGBA")
        found, cockpits = guns.find(pictures)
        guns.save(folder, found)
        guns.save(folder, cockpits, guns.COCKPITS)
    except Exception:
        traceback.print_exc()


def _run_several(folder: Path, numbers: list[int], report) -> None:
    """All cutouts first, then all shapes, so that each model is loaded once. An image that
    fails has no file afterwards, which tells the app."""
    report(step=f"Bild 1 von {len(numbers)} freistellen")
    _check_environment()
    remove = background_remover()
    cut, failed = [], {}
    for k, n in enumerate(numbers, 1):
        report(step=f"Bild {k} von {len(numbers)} freistellen")
        try:
            with Image.open(folder / numbered("input.png", n)) as picture:
                rgba = cutout(picture, remove)
            check_cutout(rgba)
            rgba.save(folder / numbered("cutout.png", n))
            cut.append(n)
        except Exception as error:
            traceback.print_exc()
            failed[n] = reason(error)
    remove = None  # BiRefNet leaves the GPU before TripoSG is loaded

    if cut:
        _find_guns(folder, cut, report)
        from avogen.shape.triposg import cutouts_to_meshes

        errors = cutouts_to_meshes(
            [(folder / numbered("cutout.png", n), folder / numbered("mesh.glb", n)) for n in cut],
            lambda k: report(step=f"3D-Form {k} von {len(cut)} erzeugen"))
        failed |= {cut[k - 1]: why for k, why in errors.items()}
    if len(failed) == len(numbers):
        raise ShapeError("Aus keinem Bild ließ sich ein Schiff erzeugen. " + " ".join(
            f"Bild {n}: {failed[n]}" for n in sorted(failed)))


def main(argv: list[str]) -> int:
    # Libraries print to stdout too: keep the protocol on its own handle.
    protocol = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)

    def report(**event) -> None:
        print(json.dumps(event), file=protocol, flush=True)

    try:
        _run(Path(argv[0]), report)
    except ShapeError as error:
        message = str(error)
        if error.__cause__ is not None:
            # the cause may name local files: it belongs in the log only
            traceback.print_exc()
            message = message.replace(f" ({error.__cause__})", "")
        report(error=message)
        return 1
    except ImportError:
        traceback.print_exc()
        report(error=_NO_ENVIRONMENT)
        return 1
    except Exception as error:
        traceback.print_exc()
        if type(error).__name__ == "OutOfMemoryError":
            report(error=NO_MEMORY)
        else:
            report(error="Unerwarteter Fehler in der KI-Verarbeitung. Einzelheiten stehen "
                         "im Protokoll des Auftrags (worker.log).")
        return 1
    report(done=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
