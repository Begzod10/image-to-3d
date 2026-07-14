import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'TripoSR'))

import asyncio
import io
import shutil
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
import torch
import numpy as np
from PIL import Image, ImageOps

# --- Config (env-overridable) ---
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "15")) * 1024 * 1024
OUTPUT_TTL_HOURS = float(os.getenv("OUTPUT_TTL_HOURS", "24"))
# Image intake
MAX_INPUT_EDGE = int(os.getenv("MAX_INPUT_EDGE", "1024"))
# Segmentation
ALPHA_MATTING = os.getenv("ALPHA_MATTING", "0") == "1"
FG_RATIO = float(os.getenv("FG_RATIO", "0.85"))
BG_GRAY = float(os.getenv("BG_GRAY", "0.5"))
# Mesh extraction / post-processing
MC_RESOLUTION = int(os.getenv("MC_RESOLUTION", "384"))
TEXTURE_RES = int(os.getenv("TEXTURE_RES", "2048"))
FILL_HOLES = os.getenv("FILL_HOLES", "0") == "1"
CLEAN_MESH = os.getenv("CLEAN_MESH", "0") == "1"
SMOOTH_ITERS = int(os.getenv("SMOOTH_ITERS", "0"))
TARGET_FACES = int(os.getenv("TARGET_FACES", "0"))

model = None
rembg_session = None

# Serialize inference: only one GPU job runs at a time. Concurrent CUDA
# inferences would OOM a 6GB RTX 3050, so extra requests queue on this lock
# instead of crashing.
inference_lock = asyncio.Lock()

os.makedirs("outputs", exist_ok=True)


def load_model():
    global model, rembg_session
    if model is None:
        from tsr.system import TSR
        import rembg
        print("Loading TripoSR model...")
        model = TSR.from_pretrained(
            "stabilityai/TripoSR",
            config_name="config.yaml",
            weight_name="model.ckpt",
        )
        model.renderer.set_chunk_size(131072)
        model.to("cuda" if torch.cuda.is_available() else "cpu")
        # u2net (rembg default) segments poorly on cluttered scenes and leaves
        # ghost objects. isnet-general-use is much cleaner; birefnet-general is
        # best but heavier on CPU. Override with REMBG_MODEL env var.
        bg_model = os.getenv("REMBG_MODEL", "isnet-general-use")
        rembg_session = rembg.new_session(bg_model)
        print(f"Model loaded! (bg-removal: {bg_model})")
    return model


def cleanup_old_outputs():
    """Delete job folders older than OUTPUT_TTL_HOURS so outputs/ doesn't grow
    unbounded. Dependency-free; runs once at startup. TTL <= 0 disables it."""
    if OUTPUT_TTL_HOURS <= 0:
        return
    cutoff = time.time() - OUTPUT_TTL_HOURS * 3600
    removed = 0
    for name in os.listdir("outputs"):
        path = os.path.join("outputs", name)
        if not os.path.isdir(path):
            continue
        try:
            if os.path.getmtime(path) < cutoff:
                shutil.rmtree(path, ignore_errors=True)
                removed += 1
        except OSError:
            pass
    if removed:
        print(f"Cleaned {removed} output folder(s) older than {OUTPUT_TTL_HOURS}h")


@asynccontextmanager
async def lifespan(app):
    # Startup: purge stale outputs, then load the model once and reuse it.
    cleanup_old_outputs()
    load_model()
    yield


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")


def bake_textured_mesh(m, mesh, scene_code, device, texture_resolution=2048):
    """Bake a texture atlas from the triplane color field and return a textured
    trimesh (GLB-exportable) with a proper UV map + baseColor texture instead of
    per-vertex colors. Raises on any failure so the caller can fall back.

    Note: the vendored positions_to_colors() hardcodes CPU tensors, which
    mismatch a CUDA model, so we query the triplane on the model's device here.
    """
    import trimesh
    from PIL import Image
    from tsr.bake_texture import make_atlas, rasterize_position_atlas

    texture_padding = round(max(2, texture_resolution / 256))
    atlas = make_atlas(mesh, texture_resolution, texture_padding)
    positions_texture = rasterize_position_atlas(
        mesh, atlas["vmapping"], atlas["indices"], atlas["uvs"],
        texture_resolution, texture_padding,
    )

    flat = positions_texture.reshape(-1, 4)
    positions = torch.tensor(flat[:, :3], device=device)
    with torch.no_grad():
        queried = m.renderer.query_triplane(m.decoder, positions, scene_code)
    rgb = queried["color"].detach().cpu().numpy().reshape(-1, 3)
    rgb = rgb * (flat[:, 3:4] > 0)  # zero out padding texels (alpha == 0)
    colors = np.clip(rgb, 0.0, 1.0).reshape(texture_resolution, texture_resolution, 3)
    img = Image.fromarray((colors * 255.0).astype(np.uint8))

    visual = trimesh.visual.TextureVisuals(uv=atlas["uvs"], image=img)
    return trimesh.Trimesh(
        vertices=mesh.vertices[atlas["vmapping"]],
        faces=atlas["indices"],
        visual=visual,
        process=False,
    )


def prepare_input(raw_image):
    """Normalize an uploaded image before inference (robust intake)."""
    # Honor EXIF orientation: phones store rotation as metadata rather than
    # baking it into pixels, so without this a portrait photo reconstructs sideways.
    raw_image = ImageOps.exif_transpose(raw_image)
    # Normalize color mode to a clean RGBA: rembg/TripoSR expect a consistent
    # channel layout, and P/CMYK/LA/grayscale inputs would otherwise yield
    # wrong-channel arrays downstream. Opaque images get alpha=255, so background
    # removal still runs (rembg only skips inputs that are already transparent).
    raw_image = raw_image.convert("RGBA")
    # Downscale huge inputs: TripoSR's image tokenizer runs at a fixed small
    # resolution, so extra megapixels only cost bg-removal time/memory for no gain.
    if MAX_INPUT_EDGE > 0 and max(raw_image.size) > MAX_INPUT_EDGE:
        raw_image.thumbnail((MAX_INPUT_EDGE, MAX_INPUT_EDGE), Image.Resampling.LANCZOS)
    return raw_image


def postprocess_mesh(mesh):
    """Optional geometry cleanup, all off by default (env-gated) so default
    output is unchanged. Runs BEFORE texture baking so xatlas regenerates UVs on
    the final geometry (keeps UVs valid through decimation)."""
    import trimesh
    if FILL_HOLES:
        # Close small gaps so the surface is watertight for downstream tools.
        trimesh.repair.fill_holes(mesh)
    if CLEAN_MESH:
        # Drop zero-area / duplicate faces and orphan vertices that marching
        # cubes can emit; shrinks the file and removes shading artifacts.
        mesh.update_faces(mesh.nondegenerate_faces())
        mesh.update_faces(mesh.unique_faces())
        mesh.remove_unreferenced_vertices()
    if SMOOTH_ITERS > 0:
        # Taubin smoothing softens marching-cubes staircasing without the
        # shrinkage plain Laplacian causes (it alternates +/- passes to preserve volume).
        trimesh.smoothing.filter_taubin(mesh, iterations=SMOOTH_ITERS)
    if TARGET_FACES > 0 and len(mesh.faces) > TARGET_FACES:
        # Decimate to lighten the .glb for the browser. Needs fast-simplification;
        # skipped gracefully if unavailable so it never breaks a conversion.
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=TARGET_FACES)
        except Exception as e:
            print(f"decimation skipped ({e}); pip install fast-simplification to enable")
    return mesh


def extract_mesh_safe(m, scene_codes, resolution):
    """Extract the mesh at `resolution`; on a CUDA out-of-memory error, free the
    reserved VRAM and retry once at a safe 384 grid. 512 gives smoother geometry
    but reliably OOMs a 6GB card, so we downshift rather than crash the request."""
    try:
        return m.extract_mesh(scene_codes, has_vertex_color=True, resolution=resolution)
    except RuntimeError as e:  # torch.cuda.OutOfMemoryError subclasses RuntimeError
        if "out of memory" not in str(e).lower():
            raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        fallback = 384
        print(f"[extract_mesh] CUDA OOM at resolution={resolution}; "
              f"downshifted and retrying once at {fallback}")
        return m.extract_mesh(scene_codes, has_vertex_color=True, resolution=fallback)


def run_conversion(raw_image):
    """Heavy, blocking GPU inference. Runs in a threadpool (off the event loop)
    and serialized by inference_lock. Returns the /convert JSON payload."""
    m = load_model()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    from tsr.utils import remove_background, resize_foreground

    raw_image = prepare_input(raw_image)

    # Optional alpha matting refines cutout edges (feathered/hairy boundaries) at
    # the cost of speed, so it's env-gated (off by default).
    if ALPHA_MATTING:
        image = remove_background(
            raw_image, rembg_session,
            alpha_matting=True,
            alpha_matting_foreground_threshold=240,
            alpha_matting_background_threshold=10,
            alpha_matting_erode_size=10,
        )
    else:
        image = remove_background(raw_image, rembg_session)
    image = resize_foreground(image, FG_RATIO)
    # Composite the cut-out foreground onto a flat gray background: TripoSR was
    # trained on gray-matte images, so matching that distribution stabilizes the
    # reconstructed geometry (BG_GRAY 0.5 = mid-gray).
    image = np.array(image).astype(np.float32) / 255.0
    image = image[:, :, :3] * image[:, :, 3:4] + (1 - image[:, :, 3:4]) * BG_GRAY
    image = Image.fromarray((image * 255.0).astype(np.uint8))

    job_id = str(uuid.uuid4())[:8]
    output_dir = f"outputs/{job_id}"
    os.makedirs(output_dir, exist_ok=True)
    image.save(f"{output_dir}/input.png")

    with torch.no_grad():
        scene_codes = m([image], device=device)

    # Higher marching-cubes resolution -> smoother surfaces and denser vertex
    # colors (256 is the coarse default that produces a faceted/bumpy mesh).
    # MC_RESOLUTION scales VRAM ~O(res^3): 384 is a safe default on 6GB, ~448 is
    # the practical ceiling, 512 tends to OOM.
    meshes = extract_mesh_safe(m, scene_codes, MC_RESOLUTION)
    mesh = meshes[0]
    mesh = postprocess_mesh(mesh)

    glb_path = f"{output_dir}/model.glb"

    # Prefer a baked texture atlas (richer color than per-vertex). Falls back to
    # vertex colors if the headless GL context or baking fails for any reason.
    textured = False
    try:
        tm = bake_textured_mesh(m, mesh, scene_codes[0], device, texture_resolution=TEXTURE_RES)
        tm.export(glb_path)
        textured = True
        print(f"[{job_id}] exported textured GLB (baked atlas)")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[{job_id}] texture baking failed, using vertex colors: {e}")
        mesh.export(glb_path)

    return {"job_id": job_id, "model_url": f"/outputs/{job_id}/model.glb", "textured": textured}


@app.get("/", response_class=HTMLResponse)
async def index():
    with open("static/index.html") as f:
        return f.read()


@app.post("/convert")
async def convert(file: UploadFile = File(...)):
    content_type = file.content_type
    if not content_type or not content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image")

    img_data = await file.read()
    if len(img_data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Image too large (max {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)")

    try:
        raw_image = Image.open(io.BytesIO(img_data))
        raw_image.load()  # force decode now so corrupt images 400 here, not mid-inference
    except Exception:
        raise HTTPException(400, "Could not decode image")

    # Run the heavy GPU work off the event loop, one job at a time. Extra
    # requests wait on the lock (queue) rather than running concurrently.
    async with inference_lock:
        return await run_in_threadpool(run_conversion, raw_image)
