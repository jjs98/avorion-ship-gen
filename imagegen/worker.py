"""Pictures from a description with Z-Image-Turbo, in an own process: <job folder> <model folder>.

Runs in the environment of this folder, not in that of avogen. Reads prompt.json
({"prompt", "seeds", "size"}) and writes image1.png, image2.png, ... Progress goes to stdout as
JSON lines like those of avogen.build.worker; the end of the process frees the GPU memory.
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
# The model draws nearly the same ship for every seed: each picture gets a direction of its own.
VARIANTS = (
    "Angular hull of large armour plates.",
    "Sleek hull with long flowing lines.",
    "Industrial hull of clearly separate modules, with visible machinery.",
    "Unusual bold silhouette with outriggers and large engine nacelles.",
)
SIZE = 768  # the 3D model looks at less than that


class PictureError(RuntimeError):
    """Its text is for the user."""


def full_prompt(text: str, n: int) -> str:
    """The description comes first, so that it counts most."""
    variant = VARIANTS[n % len(VARIANTS)]
    return (f"A single science fiction starship built for deep space, not an aircraft: "
            f"{text.strip().rstrip('.')}. {variant} {STYLE}")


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
    embeds = encode(model, [full_prompt(order["prompt"], n) for n in range(len(seeds))])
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
        picture.save(part, format="PNG")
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
