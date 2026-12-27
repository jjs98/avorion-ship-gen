"""HTML overview that shows every image next to its mesh, and its local server."""

from __future__ import annotations

import html
import shutil
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote

from avogen.shape.setup import REPO_DIR, THREE_DIR, THREE_FILES

if TYPE_CHECKING:
    from avogen.shape.triposg import MeshReport

PORT = 8765

_PAGE = """<!doctype html>
<html lang="de">
<head>
<meta charset="utf-8">
<title>Schiffsformen</title>
<style>
body { font-family: system-ui, sans-serif; margin: 2rem; background: #202225; color: #e8e8e8; }
.pair { display: flex; flex-wrap: wrap; gap: 1rem; }
.pair img, .pair canvas { width: 520px; height: 520px; background: #3a3d42; border-radius: 6px; }
.pair img { object-fit: contain; }
canvas { cursor: grab; touch-action: none; }
.error { color: #ff8a80; }
</style>
<script type="importmap">
{ "imports": { "three": "./vendor/build/three.module.js",
               "three/addons/": "./vendor/examples/jsm/" } }
</script>
</head>
<body>
<h1>Schiffsformen</h1>
<p>Ziehen: drehen. Mausrad: zoomen. Rechte Maustaste: verschieben.</p>
__SECTIONS__
<script type="module">__SCRIPT__</script>
</body>
</html>
"""

# One WebGL renderer draws all views: browsers allow only a few WebGL contexts.
_SCRIPT = """
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(window.devicePixelRatio);
const loader = new GLTFLoader();

async function show(view) {
  const canvas = view.querySelector("canvas");
  const button = view.querySelector("button");
  const status = view.querySelector(".status");
  const gltf = await loader.loadAsync(view.dataset.mesh);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x3a3d42);
  const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 1000);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x555555, 2.0));
  const sun = new THREE.DirectionalLight(0xffffff, 1.5);
  sun.position.set(1, 1, 1);
  camera.add(sun);  // the light follows the view
  scene.add(camera, gltf.scene);

  const material = new THREE.MeshStandardMaterial(
    { color: 0xb8bcc2, roughness: 0.75, side: THREE.DoubleSide });
  gltf.scene.traverse((node) => {
    if (!node.isMesh) return;
    if (!node.geometry.attributes.normal) node.geometry.computeVertexNormals();
    node.material = material;
  });

  // Frame the whole mesh.
  const sphere = new THREE.Box3().setFromObject(gltf.scene).getBoundingSphere(new THREE.Sphere());
  const distance = sphere.radius / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2));
  camera.position.copy(sphere.center)
    .add(new THREE.Vector3(0.6, 0.35, 1).normalize().multiplyScalar(distance * 1.05));
  camera.near = distance / 100;
  camera.far = distance * 100;
  camera.updateProjectionMatrix();

  const controls = new OrbitControls(camera, canvas);
  controls.target.copy(sphere.center);
  controls.update();

  const context = canvas.getContext("2d");
  function draw() {
    const size = canvas.clientWidth;
    canvas.width = canvas.height = size * window.devicePixelRatio;
    renderer.setSize(size, size, false);
    renderer.render(scene, camera);
    context.drawImage(renderer.domElement, 0, 0, canvas.width, canvas.height);
  }
  controls.addEventListener("change", draw);
  button.addEventListener("click", () => {
    material.wireframe = !material.wireframe;
    draw();
  });
  button.disabled = false;
  status.textContent = "";
  draw();
}

for (const view of document.querySelectorAll("[data-mesh]")) {
  try {
    await show(view);
  } catch (error) {
    view.querySelector(".status").textContent = "Mesh konnte nicht geladen werden: " + error.message;
  }
}
"""


def three_complete() -> bool:
    """Tell whether the three.js files for the viewer are present."""
    return all((THREE_DIR / name).is_file() for name in THREE_FILES)


def _german(number: float) -> str:
    return f"{number:.1f}".replace(".", ",")


def _publish(file: Path, out_dir: Path, folder: str) -> str:
    """Return the URL of the file, copying it below out_dir if it lies outside."""
    if file.resolve().is_relative_to(out_dir.resolve()):
        relative = file.resolve().relative_to(out_dir.resolve())
    else:
        relative = Path(folder) / file.name
        (out_dir / folder).mkdir(exist_ok=True)
        shutil.copyfile(file, out_dir / relative)
    return quote(relative.as_posix())


def write_gallery(
    items: list[tuple[Path, Path, MeshReport]],
    out_dir: Path,
    errors: list[tuple[Path, str]] = (),
) -> Path:
    """Write index.html with everything it needs into out_dir and return its path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in THREE_FILES:
        if (THREE_DIR / name).is_file():
            target = out_dir / "vendor" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(THREE_DIR / name, target)

    sections = []
    for image, glb, report in items:
        title = html.escape(image.name.removesuffix(image.suffix))
        faces = f"{report.faces:,}".replace(",", ".")
        closed = "geschlossen" if report.watertight else "nicht geschlossen"
        sections.append(
            f"<section><h2>{title}</h2>\n"
            f'<div class="pair">\n'
            f'<img src="{_publish(image, out_dir, "images")}" alt="{title}">\n'
            f'<div data-mesh="{_publish(glb, out_dir, "meshes")}"><canvas></canvas><br>\n'
            f"<button disabled>Drahtgitter ein/aus</button> "
            f'<span class="status">Lade Mesh ...</span></div>\n'
            f"</div>\n"
            f"<p>Zeit {_german(report.seconds)} s · Grafikspeicher "
            f"{_german(report.peak_vram_gb)} GB · {faces} Flächen · {closed}</p>\n"
            f"</section>"
        )
    for image, message in errors:
        sections.append(
            f"<section><h2>{html.escape(image.name)}</h2>\n"
            f'<p class="error">{html.escape(message)}</p></section>'
        )

    page = out_dir / "index.html"
    page.write_text(
        _PAGE.replace("__SCRIPT__", _SCRIPT).replace("__SECTIONS__", "\n".join(sections)),
        encoding="utf-8",
    )
    return page


class _Handler(SimpleHTTPRequestHandler):
    # Fixed types: Windows may map .js to text/plain, which browsers reject for modules.
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".html": "text/html; charset=utf-8",
        ".js": "text/javascript",
        ".glb": "model/gltf-binary",
    }

    def end_headers(self) -> None:
        # A new run overwrites files under the same names.
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, format: str, *args) -> None:
        pass


class _Server(ThreadingHTTPServer):
    # On Windows, address reuse would let a second server take the same port.
    allow_reuse_address = False


def make_server(directory: Path, port: int = PORT) -> ThreadingHTTPServer:
    """Create a server for the folder that only listens on this computer."""
    return _Server(("127.0.0.1", port), partial(_Handler, directory=str(directory)))


def main(argv: list[str]) -> None:
    """Serve a gallery folder: [folder]."""
    directory = Path(argv[0]).resolve() if argv else REPO_DIR / ".work" / "shapes"
    if not (directory / "index.html").is_file():
        sys.exit(f"In {directory} liegt noch keine Übersicht. Zuerst: mise run shapes")
    try:
        server = make_server(directory)
    except OSError as error:
        sys.exit(f"Port {PORT} ist nicht frei. Läuft die Übersicht schon? ({error})")
    print(f"Übersicht: http://127.0.0.1:{PORT}/   (Beenden mit Strg+C)", flush=True)
    with server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main(sys.argv[1:])
