# Image → 3D

A small FastAPI web app that converts a single image into a 3D mesh (`.glb`) using
[Stability AI's TripoSR](https://github.com/VAST-AI-Research/TripoSR). Upload an
image in the browser and get an interactive 3D model back.

## Stack

- **Backend + frontend:** one FastAPI process (`app/main.py`) — serves the UI and the `/convert` API.
- **Model:** TripoSR (vendored under `TripoSR/`) for single-image 3D reconstruction.
- **Background removal:** `rembg` (`isnet-general-use` by default).
- **Viewer:** three.js GLB viewer with a baked-texture / vertex-color mesh.

## Run

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt   # torch, fastapi, uvicorn, trimesh, rembg, xatlas, moderngl, ...
./start.sh                        # uvicorn on http://localhost:8080
```

Open http://localhost:8080/ and upload an image.

## Config (env vars)

- `REMBG_MODEL` — background-removal model (default `isnet-general-use`; try `birefnet-general` for best quality).

Mesh detail is controlled by the marching-cubes resolution in `app/main.py`
(`extract_mesh(..., resolution=384)`). Higher = smoother but more VRAM.

## Note on the vendored TripoSR

`TripoSR/` is vendored (not a submodule) because it carries two local
compatibility patches on top of upstream `107cefdc`:

- `tsr/models/isosurface.py` — uses `skimage` marching cubes instead of the
  CUDA-compiled `torchmcubes`.
- `tsr/system.py` — remaps old ViT checkpoint keys for newer `transformers`.

## Tips for good results

TripoSR works best on a **single, opaque, clearly-lit object on a simple
background**. Cluttered scenes, transparent/glass surfaces, and very thin
structures reconstruct poorly — crop tightly to the object before uploading.
