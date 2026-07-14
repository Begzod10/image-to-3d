# Image-to-3D Project — Session Notes

## What this is
A web app that converts a single 2D image into a downloadable 3D model (`.glb`),
running fully on the PC's RTX 3050 6GB GPU using **TripoSR** (Stability AI).

- Backend: FastAPI (`app/main.py`)
- Frontend: single HTML page with drag/drop upload + live Three.js 3D viewer (`app/static/index.html`)
- Model: TripoSR (`stabilityai/TripoSR` on Hugging Face)
- Server: `http://192.168.1.11:8080`

## Directory layout
```
/home/rimefara/projects/image-to-3d/
├── venv/              # Python 3.14 virtualenv (torch 2.11+cu128, fastapi, transformers, etc.)
├── TripoSR/            # cloned github.com/VAST-AI-Research/TripoSR (patched, see below)
└── app/
    ├── main.py          # FastAPI server + TripoSR inference pipeline
    ├── static/index.html
    └── outputs/          # one folder per conversion job, contains input.png + model.glb
```

## How to run it
```bash
ssh rimefara@192.168.1.11
cd /home/rimefara/projects/image-to-3d/app
/home/rimefara/projects/image-to-3d/venv/bin/python -m uvicorn main:app --host 0.0.0.0 --port 8080
```
Then open `http://192.168.1.11:8080` from any device on the LAN.

To kill a stuck server: `fuser -k 8080/tcp` (do NOT use `pkill -f "uvicorn main:app"` —
the pattern text matches the invoking ssh command itself and kills the wrong process).

## Setup steps taken
1. Cloned TripoSR, created `venv`.
2. Installed PyTorch 2.11 + CUDA 12.8 (`--index-url https://download.pytorch.org/whl/cu128`).
   Large download (~4-5GB); needed `nohup` to survive SSH/PC disconnects.
3. Installed CUDA toolkit system-wide (`sudo pacman -S cuda`) — needed for `nvcc`
   (used by torchmcubes' build, PATH now includes `/opt/cuda/bin`).
4. Installed FastAPI, transformers, rembg, onnxruntime, trimesh, scikit-image, matplotlib, etc.

## Bugs hit and fixes

**1. Python 3.14 too new for TripoSR's pinned deps**
- `Pillow==10.1.0` and `transformers==4.35.0` (via old `tokenizers`, Rust/PyO3 build)
  don't have wheels for cp314 and fail to build from source.
- Fix: installed unpinned/latest versions instead (Pillow 12.2.0 already came via torchvision).

**2. `torchmcubes` (marching cubes CUDA extension) fails to compile**
- C++ template incompatibility with PyTorch 2.11's newer `c10::List` API.
- Fix: replaced `tsr/models/isosurface.py`'s use of `torchmcubes` with `skimage.measure.marching_cubes`
  (pure Python/C, already installed via `scikit-image`).

**3. Axis-order bug (critical — corrupted mesh into a blob)**
- `torchmcubes`'s native vertex output order is axis-reversed vs. `skimage`'s. TripoSR's
  calling code unconditionally applies a `[2,1,0]` column swap expecting that reversal.
  Substituting skimage directly (no reversal) desynced the swap and warped every mesh.
- Fix: pre-reverse columns in the skimage wrapper (`verts[:, [2,1,0]]`) and flip triangle
  winding (`faces[:, [0,2,1]]`) to correct handedness. This fixed the geometry completely —
  verified via a matplotlib 3-view point-cloud render before/after.

**4. Checkpoint state_dict key mismatch (ViT layer naming)**
- TripoSR's checkpoint was saved against old `transformers` (BERT-style ViT naming:
  `encoder.layer.N.attention.attention.query...`). Newer `transformers` (5.13.1, forced
  by Python 3.14 compat) refactored ViT internals to a unified attention interface
  (`layers.N.attention.q_proj...`).
- Fix: added `_remap_vit_state_dict()` in `tsr/system.py` that renames old-style keys to
  the new convention before `load_state_dict`, instead of pinning an old transformers version.

**5. Missing `rembg`/`onnxruntime` and its own model download**
- `rembg` needs `onnxruntime` (installed separately) and downloads its own background-removal
  model (`u2net.onnx`, ~176MB) on first use, cached at `~/.u2net/`.

**6. Wrong image preprocessing (RuntimeError: tensor size 4 vs 3)**
- Initial `/convert` endpoint passed a raw RGBA image straight into the model.
- Fix: replicated TripoSR's actual `run.py` pipeline — `remove_background()` → 
  `resize_foreground()` → composite onto 50% gray background → convert to RGB — before
  running inference.

**7. Marching cubes resolution**
- Bumped from 128 → 256 (TripoSR's own default) for noticeably more mesh detail.

**8. Misc SSH/ops gotchas hit along the way**
- `pkill -f 'uvicorn main:app'` self-matches its own invoking SSH command and kills itself
  before completing — always kill by port (`fuser -k 8080/tcp`) instead.
- PC randomly rebooted once mid-download (wiped `/tmp` and the in-progress PyTorch download) —
  logs were then written to `~/torch_install.log` (home dir) instead of `/tmp` to survive that.
- Long installs were run with `nohup ... & disown` so they survive SSH disconnects.

## Current status
Fully working end-to-end: upload an image in the browser → background removed → TripoSR
inference on GPU → marching-cubes mesh extraction (256 res, with vertex colors) → `.glb`
exported → displayed in an interactive Three.js viewer with a download link.

Verified with a Spider-Man 2099 bust image — mesh shape, silhouette, and vertex colors
(red web markings) all reconstruct correctly.
