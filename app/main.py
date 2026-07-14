import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'TripoSR'))

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import uuid
import torch
import numpy as np
from PIL import Image
import io

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

model = None
rembg_session = None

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


os.makedirs("outputs", exist_ok=True)

@app.on_event("startup")
async def startup():
    load_model()

@app.get("/", response_class=HTMLResponse)
async def index():
    with open("static/index.html") as f:
        return f.read()

@app.post("/convert")
async def convert(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image")

    img_data = await file.read()
    raw_image = Image.open(io.BytesIO(img_data))

    m = load_model()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    from tsr.utils import remove_background, resize_foreground

    image = remove_background(raw_image, rembg_session)
    image = resize_foreground(image, 0.85)
    # keep the alpha-composited foreground on a neutral gray background (matches
    # the distribution TripoSR was trained on, which stabilizes geometry)
    image = np.array(image).astype(np.float32) / 255.0
    image = image[:, :, :3] * image[:, :, 3:4] + (1 - image[:, :, 3:4]) * 0.5
    image = Image.fromarray((image * 255.0).astype(np.uint8))

    job_id = str(uuid.uuid4())[:8]
    output_dir = f"outputs/{job_id}"
    os.makedirs(output_dir, exist_ok=True)
    image.save(f"{output_dir}/input.png")

    with torch.no_grad():
        scene_codes = m([image], device=device)

    # Higher marching-cubes resolution -> smoother surfaces and denser vertex
    # colors (256 is the coarse default that produces a faceted/bumpy mesh).
    meshes = m.extract_mesh(scene_codes, has_vertex_color=True, resolution=384)
    mesh = meshes[0]

    glb_path = f"{output_dir}/model.glb"

    # Prefer a baked texture atlas (richer color than per-vertex). Falls back to
    # vertex colors if the headless GL context or baking fails for any reason.
    textured = False
    try:
        tm = bake_textured_mesh(m, mesh, scene_codes[0], device, texture_resolution=2048)
        tm.export(glb_path)
        textured = True
        print(f"[{job_id}] exported textured GLB (baked atlas)")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[{job_id}] texture baking failed, using vertex colors: {e}")
        mesh.export(glb_path)

    return {"job_id": job_id, "model_url": f"/outputs/{job_id}/model.glb", "textured": textured}
