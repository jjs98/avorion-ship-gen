"""Pictures from a description with Z-Image-Turbo, in an own process: <job folder> <model folder>.

Runs in the environment of this folder, not in that of avogen. Reads prompt.json
({"prompt", "seeds", "size", "class"}) and writes image1.png, image2.png, ... Progress goes to
stdout as JSON lines like those of avogen.build.worker; the end of the process frees the GPU memory.
"""

import gc
import json
import os
import sys
import traceback
from pathlib import Path

STEPS = 9  # as on the model page: 8 passes of the transformer
# From behind: seen from the front, the model puts engines on the bow as well.
STYLE = (
    "The whole ship is in the picture with a wide margin, seen obliquely from behind, the side and "
    "slightly above: the engines at the stern are near, the bow points away. A single object on a "
    "plain light grey background, soft even studio light, no ground, no shadow, no stars, no "
    "planets, no engine trails, no text. Solid closed hull with clear large shapes, detailed "
    "science fiction concept art, sharp focus."
)
# What a ship is and how large it looks. Only a fighter has a cockpit with a pilot; the others
# have a crew of 30 to 300: a small bridge and rows of windows tell how large they are.
LARGE = (
    "The {} is hundreds of metres long with a crew of three hundred: thin rows of tiny lit windows "
    "run along its sides, its command bridge is only a small low block. Fine armour panels, "
    "hatches, pipes and vents cover the surface."
)
KINDS = {
    "fighter": "It is a small single-seat starfighter with a glass cockpit canopy for one pilot.",
    "warship": LARGE.format("heavily armoured space cruiser"),
    "freighter": LARGE.format("bulk cargo space freighter"),
    "miner": LARGE.format("industrial asteroid mining spacecraft"),
}
# The model draws nearly the same ship for every seed, and large ones as a pointed wedge: each
# picture gets a shape of its own, named first.
VARIANTS = {
    "fighter": (
        "starfighter with an angular hull of large armour plates",
        "starfighter with a sleek hull and long flowing lines",
        "starfighter with a rugged hull and visible machinery",
        "starfighter with an unusual bold silhouette, outriggers and large engine nacelles",
    ),
    "warship": (
        "warship shaped like a broad arrowhead that gets thicker in steps towards a wide wall of "
        "engines",
        "warship shaped like a long rectangular armoured brick, the blunt flat bow as wide and high "
        "as the stern, with deep trenches along the sides",
        "warship shaped like a hammer: a very wide hammerhead bow, a slender neck and a big square "
        "engine block",
        "warship made of three parallel long box hulls with blunt bows, joined side by side by "
        "short thick pylons",
    ),
    "freighter": (
        "freighter that is a long straight girder with rows of large rectangular cargo containers "
        "on both sides, a small blunt bow module and a cubic engine block",
        "freighter shaped like a long bulky box with rounded edges, the flat blunt bow as wide as "
        "the stern, with large cargo doors along the sides",
        "catamaran freighter: two parallel long box-shaped cargo hulls joined by a flat middle "
        "deck, with an open gap between their blunt bows",
        "tanker that is a row of four huge round spherical tanks in a frame, a small blunt bow "
        "module and a stout engine block",
    ),
    "miner": (
        "mining ship shaped like a tall blunt box, stepped like a mining plant, with big square "
        "ore bins stacked along both sides",
        "mining ship that is a long straight industrial frame with big cylindrical ore tanks on "
        "both sides and a boxy engine block",
        "mining ship shaped like a broad flat rectangular platform with stacked refinery modules "
        "and pipes on top",
        "mining ship with two thick parallel forward arms like a fork around an open work bay, a "
        "massive square hull behind them",
    ),
}
SIZE = 768  # the 3D model looks at less than that


class PictureError(RuntimeError):
    """Its text is for the user."""


def seen_from():
    """Tells the app how the ship lies in the picture, see STYLE; jobs.py reads it."""
    from PIL.PngImagePlugin import PngInfo

    info = PngInfo()
    info.add_text("avogen-view", "stern")
    return info


def full_prompt(text: str, n: int, kind: str = "warship") -> str:
    """The shape and the description come first, so that they count most."""
    shape = VARIANTS[kind][n % len(VARIANTS[kind])]
    return (f"A single science fiction {shape}. {text.strip().rstrip('.')}. {KINDS[kind]} "
            f"Built for deep space, not an aircraft. {STYLE}")


def encode(model: Path, prompts: list[str]) -> list:
    """The text encoder has the GPU for itself and leaves it before the transformer comes."""
    import torch
    from diffusers import ZImagePipeline

    pipe = ZImagePipeline.from_pretrained(
        model, transformer=None, vae=None, torch_dtype=torch.bfloat16, local_files_only=True)
    pipe.text_encoder.to("cuda")
    with torch.no_grad():
        embeds, _ = pipe.encode_prompt(prompts, device="cuda", do_classifier_free_guidance=False)
    embeds = [e.cpu() for e in embeds]
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    return embeds


def run(folder: Path, model: Path, report) -> None:
    import torch
    from diffusers import ZImagePipeline

    order = json.loads((folder / "prompt.json").read_text(encoding="utf-8"))
    seeds, size = order["seeds"], order.get("size", SIZE)
    if not torch.cuda.is_available():
        raise PictureError("Es wurde keine nutzbare NVIDIA-Grafikkarte gefunden.")
    report(step="Beschreibung lesen")
    embeds = encode(model, [
        full_prompt(order["prompt"], n, order.get("class", "warship")) for n in range(len(seeds))])
    report(step="Bildmodell laden")
    pipe = ZImagePipeline.from_pretrained(
        model, text_encoder=None, tokenizer=None, torch_dtype=torch.bfloat16,
        local_files_only=True)
    # weights in 8 bits, computed in 16: half the GPU memory, so that other programs fit beside it
    pipe.transformer.enable_layerwise_casting(torch.float8_e4m3fn, torch.bfloat16)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    pipe.vae.enable_tiling()  # decoding would need the most memory
    for n, seed in enumerate(seeds, 1):
        report(step=f"Bild {n} von {len(seeds)} erzeugen")
        picture = pipe(
            prompt=None, prompt_embeds=[embeds[n - 1].to("cuda")], height=size, width=size,
            num_inference_steps=STEPS, guidance_scale=0.0,
            generator=torch.Generator("cuda").manual_seed(seed)).images[0]
        # complete or not there: the app looks for the file
        part = folder / f"image{n}.part"
        picture.save(part, format="PNG", pnginfo=seen_from())
        part.replace(folder / f"image{n}.png")
        report(image=n)
    print(f"Grafikspeicher höchstens {torch.cuda.max_memory_allocated() / 1024**3:.1f} GB",
          file=sys.stderr)


def main(argv: list[str]) -> int:
    # Libraries print to stdout too: keep the protocol on its own handle.
    protocol = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)

    def report(**event) -> None:
        print(json.dumps(event), file=protocol, flush=True)

    try:
        run(Path(argv[0]), Path(argv[1]), report)
    except PictureError as error:
        report(error=str(error))
        return 1
    except ImportError:
        traceback.print_exc()
        report(error="Die Umgebung für Bilder ist unvollständig. Bitte einmal ausführen: "
                     "mise run setup-bilder")
        return 1
    except Exception as error:
        traceback.print_exc()
        report(error=(
            "Der Grafikspeicher reicht nicht. Andere Programme schließen, die die Grafikkarte "
            "nutzen, und erneut versuchen." if type(error).__name__ == "OutOfMemoryError"
            else "Die Bilder konnten nicht erzeugt werden. Einzelheiten stehen im Protokoll "
                 "des Auftrags (worker.log)."))
        return 1
    report(done=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
