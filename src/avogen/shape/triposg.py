"""Turn a single image into a mesh with TripoSG."""

import gc
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from avogen.shape.cutout import ShapeError, check_cutout, cutout
from avogen.shape.gallery import three_complete, write_gallery
from avogen.shape.setup import MODELS_DIR, REPO_DIR, TRIPOSG_DIR

IMAGES_DIR = REPO_DIR / ".work" / "images"
SHAPES_DIR = REPO_DIR / ".work" / "shapes"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
NO_SHAPE = "Aus dem Bild ließ sich keine Form erzeugen"


@dataclass
class MeshReport:
    seconds: float
    peak_vram_gb: float
    faces: int
    watertight: bool


def _free_vram() -> None:
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def _prepare(rgba: Image.Image) -> Image.Image:
    """Crop and pad the cutout the way TripoSG expects it."""
    from image_process import prepare_image  # from TripoSG's scripts folder

    with tempfile.TemporaryDirectory() as folder:
        # An own file name: OpenCV cannot read paths with umlauts on Windows.
        path = Path(folder) / "cutout.png"
        rgba.save(path)
        try:
            prepared = prepare_image(str(path), np.array([1.0, 1.0, 1.0]), rmbg_net=None)
        except Exception as error:
            raise ShapeError(f"Das Bild konnte nicht vorbereitet werden. ({error})") from error
    if not isinstance(prepared, Image.Image):
        raise ShapeError("Das Bild konnte nicht vorbereitet werden.")
    return prepared


def _load_pipeline():
    import torch
    from triposg.pipelines.pipeline_triposg import TripoSGPipeline

    return TripoSGPipeline.from_pretrained(
        str(MODELS_DIR / "TripoSG"), local_files_only=True
    ).to("cuda", torch.float16)


def _generate(image: Image.Image, seed: int, pipe=None):
    """Run TripoSG with the values of its scripts/inference_triposg.py."""
    import torch
    import trimesh

    pipe = pipe or _load_pipeline()
    try:
        with torch.no_grad():
            vertices, faces = pipe(
                image=image,
                generator=torch.Generator(device=pipe.device).manual_seed(seed),
                num_inference_steps=50,
                guidance_scale=7.0,
            ).samples[0][:2]
    except AttributeError as error:
        # Without any surface the pipeline itself fails on the missing vertices.
        if "'NoneType' object has no attribute 'astype'" not in str(error):
            raise
        raise ShapeError(NO_SHAPE) from error
    if vertices is None or len(faces) == 0:
        raise ShapeError(NO_SHAPE)
    return trimesh.Trimesh(vertices.astype(np.float32), np.ascontiguousarray(faces))


def _add_triposg() -> None:
    for folder in (TRIPOSG_DIR, TRIPOSG_DIR / "scripts"):
        if str(folder) not in sys.path:
            sys.path.append(str(folder))


def cutouts_to_meshes(pairs: list[tuple[Path, Path]], report, seed: int = 42) -> None:
    """(cutout, GLB to write) for several images with one loaded model. report(k) is called
    before the k-th; one that fails is left out, and only if all fail the last error is raised."""
    import torch

    _add_triposg()
    _free_vram()
    pipe, made, failure = None, 0, None
    try:
        for k, (source, out_glb) in enumerate(pairs, 1):
            report(k)
            try:
                pipe = pipe or _load_pipeline()
                with Image.open(source) as picture:
                    rgba = picture.convert("RGBA")
                _generate(_prepare(rgba), seed, pipe).export(out_glb)
                made += 1
            except Exception as error:
                traceback.print_exc()
                failure = error
            _free_vram()
    finally:
        pipe = None
        _free_vram()
    if not made:
        raise failure


def image_to_mesh(image: Path, out_glb: Path, seed: int = 42) -> MeshReport:
    """Create a GLB mesh from one image."""
    try:
        with Image.open(image) as source:
            picture = ImageOps.exif_transpose(source)
            picture.load()
    except OSError as error:
        raise ShapeError(f"Das Bild kann nicht gelesen werden. ({error})") from error

    import torch

    _add_triposg()
    started = time.perf_counter()
    _free_vram()
    torch.cuda.reset_peak_memory_stats()
    try:
        rgba = cutout(picture)
        _free_vram()  # BiRefNet leaves the GPU before TripoSG is loaded.
        check_cutout(rgba)
        mesh = _generate(_prepare(rgba), seed)
    except torch.cuda.OutOfMemoryError as error:
        raise ShapeError(
            "Der Grafikspeicher reicht nicht. Andere Programme schließen, die die "
            "Grafikkarte nutzen, und erneut versuchen."
        ) from error
    finally:
        _free_vram()

    out_glb.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(out_glb)
    return MeshReport(
        seconds=time.perf_counter() - started,
        peak_vram_gb=torch.cuda.max_memory_allocated() / 1024**3,
        faces=len(mesh.faces),
        watertight=bool(mesh.is_watertight),
    )


def main(argv: list[str]) -> None:
    """Generate a mesh for every image: [image folder [output folder]]."""
    images_dir = Path(argv[0]).resolve() if argv else IMAGES_DIR
    out_dir = Path(argv[1]).resolve() if len(argv) > 1 else SHAPES_DIR
    images_dir.mkdir(parents=True, exist_ok=True)
    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        print(f"Keine Bilder gefunden. Lege Bilder (PNG, JPG, WEBP, BMP) in {images_dir}")
        print("und starte erneut: mise run shapes")
        return
    if not three_complete():
        sys.exit("Die 3D-Anzeige (three.js) fehlt. Bitte zuerst: mise run setup-ai")

    items, errors = [], []
    for image in images:
        print(f"Erzeuge Form aus {image.name} ...", flush=True)
        glb = out_dir / "meshes" / f"{image.name}.glb"
        try:
            report = image_to_mesh(image, glb)
        except ShapeError as error:
            errors.append((image, str(error)))
        except Exception as error:  # one broken image must not stop the others
            traceback.print_exc()
            errors.append((image, f"Unerwarteter Fehler: {error}"))
        else:
            items.append((image, glb, report))
            print(
                f"  {report.seconds:.1f} s, {report.peak_vram_gb:.1f} GB, "
                f"{report.faces} Flächen, watertight={report.watertight}"
            )
            continue
        print(f"  Fehler: {errors[-1][1]}")

    write_gallery(items, out_dir, errors)
    command = "mise run gallery"
    if out_dir != SHAPES_DIR:
        command += f' -- "{out_dir}"'
    print(f"\nÜbersicht ansehen: {command}")
    print("Dann im Browser öffnen: http://127.0.0.1:8765/")


if __name__ == "__main__":
    main(sys.argv[1:])
