"""Cut the ship out of its background."""

import numpy as np
from PIL import Image

from avogen.shape.setup import MODELS_DIR

# Share of fully transparent and of fully opaque pixels a cutout needs at least.
# TripoSG's image_process.py uses the same limit to accept an alpha channel.
MIN_SHARE = 0.01
# images of the same ship that one job takes
MAX_IMAGES = 6
# number of the shape made from all images together
COMBINED = MAX_IMAGES + 1


def numbered(name: str, number: int) -> str:
    """File of an image in a job folder: "mesh.glb" for the first, "mesh2.glb" for the second."""
    stem, _, ending = name.rpartition(".")
    return name if number == 1 else f"{stem}{number}.{ending}"


class ShapeError(RuntimeError):
    """An image cannot be turned into a shape."""


NO_MEMORY = (
    "Der Grafikspeicher reicht nicht. Andere Programme schließen, die die Grafikkarte "
    "nutzen, und erneut versuchen."
)


def reason(error: Exception) -> str:
    """What the user is told about a failed image: no local paths, and no reference to the
    error, whose traceback would hold memory of the GPU."""
    if isinstance(error, ShapeError):
        return str(error).replace(f" ({error.__cause__})", "")
    if type(error).__name__ == "OutOfMemoryError":
        return NO_MEMORY
    return "Unerwarteter Fehler."


def _share(img: Image.Image, value: int) -> float:
    return float(np.mean(np.asarray(img.getchannel("A")) == value))


def has_usable_alpha(img: Image.Image) -> bool:
    """Tell whether the alpha channel already separates an object from its background."""
    if "A" not in img.getbands():
        return False
    return _share(img, 0) >= MIN_SHARE and _share(img, 255) >= MIN_SHARE


def check_cutout(img: Image.Image) -> None:
    """Reject a cutout without an object or without a background."""
    if _share(img, 255) < MIN_SHARE:
        raise ShapeError("Im Bild wurde kein Schiff erkannt.")
    if _share(img, 0) < MIN_SHARE:
        raise ShapeError(
            "Das Motiv füllt fast das ganze Bild. Bitte ein Bild mit etwas Rand "
            "um das Schiff verwenden."
        )


def cutout(img: Image.Image, remove=None) -> Image.Image:
    """Return the image as RGBA with a transparent background."""
    if img.mode == "P" or "A" in img.getbands():
        rgba = img.convert("RGBA")
        if has_usable_alpha(rgba):
            return rgba
    return (remove or _remove_background)(img.convert("RGB"))


def background_remover():
    """For several images: loads the model once, which leaves the GPU with the function."""
    model = None

    def remove(rgb: Image.Image) -> Image.Image:
        nonlocal model
        model = model or _load_model()
        return _remove_background(rgb, model)

    return remove


def _load_model():
    from transformers import AutoModelForImageSegmentation

    # trust_remote_code runs birefnet.py from the model folder (pinned in setup.py).
    model = AutoModelForImageSegmentation.from_pretrained(
        str(MODELS_DIR / "BiRefNet"), trust_remote_code=True, local_files_only=True
    )
    return model.to("cuda").eval().half()


def _remove_background(rgb: Image.Image, model=None) -> Image.Image:
    """Cut out the object with BiRefNet (needs the dependency group "ai" and a GPU)."""
    import torch
    from skimage.morphology import remove_small_objects
    from torchvision.transforms import functional as F

    model = model or _load_model()
    pixels = F.to_tensor(F.resize(rgb, [1024, 1024]))
    pixels = F.normalize(pixels, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    with torch.no_grad():
        prediction = model(pixels.unsqueeze(0).to("cuda").half())[-1].sigmoid()
    mask = F.to_pil_image(prediction[0, 0].float().cpu()).resize(rgb.size)

    # A hard mask without specks: faint or stray pixels would widen TripoSG's crop.
    keep = remove_small_objects(np.asarray(mask) > 127, min_size=200)
    result = rgb.convert("RGBA")
    result.putalpha(Image.fromarray(keep.astype(np.uint8) * 255))
    return result
