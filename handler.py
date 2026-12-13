"""RunPod Serverless handler for Sprint3D (AlayaLab/sprint3d = distilled students on top of TencentARC/Pixal3D).

TEST WORKER. Weights are CC BY-NC 4.0 (students), RMBG-2.0 is not used (input must be an RGBA cutout).

Contract (compatible with runpod-pixal3d/handler.py and .tmp_view/logs/batch_pixal.py):
  input : {"image": "data:image/png;base64,..." | http(s) URL | raw base64   (RGBA cutout, transparent background),
           "seed": 42, "randomize_seed": false,
           "decimation_target": 1000000, "texture_size": 4096,
           "upload_url": "<presigned / worker-upload PUT url>", "public_glb_url": "<public url of the uploaded GLB>",
           "warmup_only": false}
          Pixal3D-only fields (pipeline_type, steps, guidance, remesh_*, max_num_tokens, enhance_front_texture, views, ...)
          are accepted and ignored; their names are echoed in "ignored_params".
  output: {"glb_url", "engine": "sprint3d", "seed", "glb_bytes", "decimation_target", "texture_size", "gen_sec",
           "export_sec", "upload_sec", "total_sec", "e2e_s", "timings", "faces", "mesh_stats", "is_first_job",
           "boot_metrics"}   (no upload_url: GLB returned gzipped+base64 as "glb_gz_base64" if <= MAX_INLINE_GZIP_BYTES)

Memory: Sprint3D keeps every model on the GPU (made for a 141 GB H200). On a 32 GB RTX 5090 the decode / mesh / texture
stage ran out of memory, so the two shape flows and their conditioning extractors are moved to CPU for the duration of
that stage and moved back afterwards (the structure model must stay on the GPU: offloading it gave NaN through the CUDA
graph). Two levers that rely on the extra memory are switched off (mesh_prep_worker_thread, texture_side_stream).
"""
import base64
import gc
import gzip
import io
import json
import os
import random
import shutil
import struct
import sys
import tempfile
import time
import uuid
from typing import Any, Dict, List, Optional

VOLUME_ROOT = "/runpod-volume"
MANAGED_HF_CACHE = os.path.join(VOLUME_ROOT, "huggingface-cache", "hub")  # RunPod "Cached Models" location
WEIGHTS_ROOT = os.environ.get("SPRINT3D_WEIGHTS", "/opt/sprint3d-weights")
PIXAL3D_SRC = os.environ.get("SPRINT3D_PIXAL3D_SRC", "/opt/sprint3d/third_party/Pixal3D")
MAX_INLINE_GZIP_BYTES = int(os.environ.get("MAX_INLINE_GZIP_BYTES", str(6_500_000)))
THREADS = max(2, min(int(os.environ.get("SPRINT3D_THREADS", "16")), os.cpu_count() or 8))
DEFAULT_SEED = 42
DEFAULT_DECIMATION = 1_000_000
DEFAULT_TEXTURE = 4096
OFFLOAD_MODE = os.environ.get("SPRINT3D_OFFLOAD", "1")  # "1": offload when the GPU has < 60 GB; "0": never; "always"

for _p in (PIXAL3D_SRC, "/opt/sprint3d/src"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("HF_HOME", "/tmp/huggingface-sprint3d")
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = os.environ.get("HF_HUB_ENABLE_HF_TRANSFER", "1")
RUNTIME_AUTOTUNE_CACHE = "/tmp/flex_gemm_autotune.json"

# Process settings of the measured configuration; must happen before CUDA is initialised.
from sprint3d.pipeline import configure_process  # noqa: E402

configure_process(threads=THREADS, autotune_cache=RUNTIME_AUTOTUNE_CACHE)

import numpy as np  # noqa: E402
import requests  # noqa: E402
import runpod  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

_MODEL: Any = None
_BOOT_METRICS: Dict[str, Any] = {}
_JOBS_SERVED = 0
_PINNED_ENTRIES: Dict[str, Any] = {}


# --------------------------------------------------------------------------------------------------------------------
# Weights: dinov3 / moge2 / naf are baked into the image; TencentARC/Pixal3D and AlayaLab/sprint3d come from the RunPod
# Cached Models mount (or are downloaded at the pinned revision), then linked into WEIGHTS_ROOT/{pixal3d,students}.
# --------------------------------------------------------------------------------------------------------------------
def _source(name: str) -> Dict[str, Any]:
    from sprint3d.auxiliary import load_sources

    return load_sources()[name]


def _has_all_files(base: str, source: Dict[str, Any]) -> bool:
    for entry in source["files"]:
        path = os.path.join(base, entry["path"])
        if not os.path.isfile(path) or os.path.getsize(path) != entry["size"]:
            return False
    return True


def _cached_snapshot_candidates(repo_id: str, pinned_revision: str) -> List[str]:
    org, name = repo_id.split("/", 1)
    snaps = os.path.join(MANAGED_HF_CACHE, f"models--{org}--{name}", "snapshots")
    if not os.path.isdir(snaps):
        return []
    names = sorted(d for d in os.listdir(snaps) if os.path.isdir(os.path.join(snaps, d)))
    names.sort(key=lambda d: 0 if d == pinned_revision else 1)  # the pinned revision first, then the others
    return [os.path.join(snaps, d) for d in names]


def _writable_download_root() -> str:
    for candidate in (os.path.join(VOLUME_ROOT, "sprint3d-weights"), "/tmp/sprint3d-weights"):
        try:
            os.makedirs(candidate, exist_ok=True)
            probe = os.path.join(candidate, ".w")
            with open(probe, "w", encoding="utf-8") as fh:
                fh.write("ok")
            os.remove(probe)
            return candidate
        except OSError:
            continue
    raise RuntimeError("no writable directory for the weights fallback download")


def _resolve_hf_source(name: str) -> str:
    """Directory holding every file of weights/sources.json entry `name` (cached snapshot, else downloaded)."""
    src = _source(name)
    repo, rev = src["repo"], src["revision"]
    for snap in _cached_snapshot_candidates(repo, rev):
        if _has_all_files(snap, src):
            print(f"[sprint3d] {repo}: using Cached Models snapshot {snap}", flush=True)
            _BOOT_METRICS[f"{name}_source"] = f"cached:{os.path.basename(snap)}"
            return snap
    from huggingface_hub import snapshot_download

    target = os.path.join(_writable_download_root(), name)
    t0 = time.time()
    print(f"[sprint3d] {repo}@{rev[:12]} not (completely) in Cached Models, downloading to {target}", flush=True)
    snapshot_download(
        repo, revision=rev, local_dir=target, allow_patterns=[e["path"] for e in src["files"]]
    )
    if not _has_all_files(target, src):
        raise RuntimeError(f"{repo}: downloaded files do not match weights/sources.json sizes")
    _BOOT_METRICS[f"{name}_source"] = f"download:{round(time.time() - t0, 1)}s"
    return target


def _link(name: str, target: str) -> None:
    link = os.path.join(WEIGHTS_ROOT, name)
    if os.path.islink(link):
        os.unlink(link)
    elif os.path.isdir(link):
        shutil.rmtree(link)
    os.makedirs(WEIGHTS_ROOT, exist_ok=True)
    os.symlink(target, link)


def prepare_weights() -> None:
    t0 = time.time()
    for name in ("pixal3d", "students"):
        _link(name, _resolve_hf_source(name))
    for name in ("dinov3", "moge2", "naf"):  # baked
        if not _has_all_files(os.path.join(WEIGHTS_ROOT, _source(name)["local_dir"]), _source(name)):
            print(f"[sprint3d] WARNING: baked {name} missing or incomplete, falling back to hub at runtime", flush=True)
    _BOOT_METRICS["weights_prepare_sec"] = round(time.time() - t0, 2)
    # All files are local now; RMBG-2.0 (gated, not needed for RGBA input) must not trigger network access.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


# --------------------------------------------------------------------------------------------------------------------
# 32 GB GPU: offload the two shape flows + their conditioning extractors during decode / mesh / texture
# --------------------------------------------------------------------------------------------------------------------
_OFFLOAD_MODELS = ("shape_slat_flow_model_512", "shape_slat_flow_model_1024")
_OFFLOAD_CONDS = ("image_cond_model_shape_512", "image_cond_model_shape_1024")


def _should_offload() -> bool:
    if OFFLOAD_MODE == "0" or not torch.cuda.is_available():
        return False
    if OFFLOAD_MODE == "always":
        return True
    return torch.cuda.get_device_properties(0).total_memory < 60 * 1024**3


def _install_offload(cls: Any) -> None:
    original = cls._decode

    def _decode_with_offload(self, *args, **kwargs):
        pipe = self.pipe
        moved = []
        torch.cuda.synchronize()
        for key in _OFFLOAD_MODELS:
            model = pipe.models.get(key)
            if model is not None:
                model.cpu()
                moved.append(model)
        for key in _OFFLOAD_CONDS:
            model = getattr(pipe, key, None)
            if model is not None:
                model.cpu()
                moved.append(model)
        gc.collect()
        torch.cuda.empty_cache()
        try:
            return original(self, *args, **kwargs)
        finally:
            gc.collect()
            torch.cuda.empty_cache()
            for model in moved:
                model.cuda()
            torch.cuda.synchronize()

    cls._decode = _decode_with_offload


# --------------------------------------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------------------------------------
def _make_synthetic_warmup_rgba(size: int = 512) -> Image.Image:
    coords = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    r2 = xx * xx + yy * yy
    rad = 0.72
    inside = r2 <= rad * rad
    nz = np.sqrt(np.clip(rad * rad - r2, 0.0, None)) / rad
    nx = np.where(inside, xx / rad, 0.0)
    ny = np.where(inside, yy / rad, 0.0)
    shade = np.clip(0.35 + 0.65 * np.maximum(0.0, 0.35 * nx - 0.55 * ny + 0.75 * nz), 0.0, 1.0)
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[..., 0] = np.where(inside, np.clip(shade * 225.0, 0, 255), 0).astype(np.uint8)
    rgba[..., 1] = np.where(inside, np.clip(shade * 195.0, 0, 255), 0).astype(np.uint8)
    rgba[..., 2] = np.where(inside, np.clip(shade * 165.0, 0, 255), 0).astype(np.uint8)
    rgba[..., 3] = np.where(inside, 255, 0).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def load_model() -> Any:
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    t0 = time.time()
    prepare_weights()

    from sprint3d.config import Config, Levers
    from sprint3d.pipeline import Sprint3D
    from sprint3d.weights import WeightPaths

    weights = WeightPaths.from_env(root=WEIGHTS_ROOT, pixal3d_src=PIXAL3D_SRC, offline=True)
    # students/ and pixal3d/ are found through WEIGHTS_ROOT (symlinks to the cached snapshots)
    config = Config(
        levers=Levers().with_disabled(["mesh_prep_worker_thread", "texture_side_stream"]),
        attention_fallback="fa2",  # no FlashAttention-3 on sm_120
        threads=THREADS,
    )
    if _should_offload():
        _install_offload(Sprint3D)
        _BOOT_METRICS["offload"] = "shape_flows_to_cpu_during_decode"
    _MODEL = Sprint3D.load(config, weights)
    _BOOT_METRICS["model_load_sec"] = round(time.time() - t0, 2)
    if torch.cuda.is_available():
        _BOOT_METRICS["device_name"] = torch.cuda.get_device_name()
    return _MODEL


def warmup_on_boot() -> None:
    """One untimed synthetic request: compiles Triton kernels, runs the FlexGEMM autotuner, captures the CUDA graph."""
    t0 = time.time()
    workdir = tempfile.mkdtemp(prefix="s3d_warm_")
    try:
        path = os.path.join(workdir, "warm.png")
        _make_synthetic_warmup_rgba(512).save(path)
        res = load_model().run(path, os.path.join(workdir, "warm.glb"), object_id="warmup", seed=DEFAULT_SEED, work_dir=workdir)
        _BOOT_METRICS["warmup_e2e_s"] = round(res["timings"]["e2e_s"], 2)
    except Exception as exc:  # noqa: BLE001 - boot must survive; the first real job pays the warm-up instead
        _BOOT_METRICS["warmup_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        print(f"[sprint3d] Warning: boot warm-up failed: {exc}", flush=True)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    _BOOT_METRICS["warmup_total_sec"] = round(time.time() - t0, 2)
    print(f"[sprint3d] warm-up done in {_BOOT_METRICS['warmup_total_sec']}s: {_BOOT_METRICS}", flush=True)


# --------------------------------------------------------------------------------------------------------------------
# Input / output helpers
# --------------------------------------------------------------------------------------------------------------------
def load_input_image(image_input: str) -> Image.Image:
    if not image_input or not isinstance(image_input, str):
        raise ValueError("Missing required image URL or base64 data URI")
    if image_input.startswith(("http://", "https://")):
        resp = requests.get(image_input, timeout=45)
        resp.raise_for_status()
        raw_bytes = resp.content
    elif image_input.startswith("data:"):
        _, b64_part = image_input.split(",", 1)
        raw_bytes = base64.b64decode(b64_part)
    else:
        raw_bytes = base64.b64decode(image_input)
    img = Image.open(io.BytesIO(raw_bytes))
    img.load()
    return img.convert("RGBA")


def _has_alpha_cutout(img: Image.Image) -> bool:
    alpha = np.asarray(img.getchannel("A"))
    return bool((alpha < 255).any()) and bool((alpha > 0).any())


def upload_glb_direct(glb_path: str, upload_url: str, public_glb_url: Optional[str] = None) -> str:
    last_err: Optional[Exception] = None
    for attempt in range(1, 4):
        try:
            with open(glb_path, "rb") as fh:
                resp = requests.put(upload_url, data=fh, headers={"Content-Type": "model/gltf-binary"}, timeout=240)
            resp.raise_for_status()
            try:
                j = resp.json()
                if isinstance(j, dict) and isinstance(j.get("downloadUrl"), str) and j["downloadUrl"]:
                    return j["downloadUrl"]
            except Exception:  # noqa: BLE001
                pass
            return public_glb_url or upload_url.split("?", 1)[0]
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"[sprint3d] Direct GLB upload attempt {attempt}/3 failed: {exc}", flush=True)
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"Direct GLB upload failed after 3 attempts: {last_err}")


def _glb_mesh_stats(path: str) -> Dict[str, Any]:
    """Triangle/vertex count, bbox (mm, longest side scaled to 100 mm like the print pipeline) and volume, read directly
    from the GLB binary chunk (Sprint3D's lean writer stores plain float32/uint32 accessors)."""
    with open(path, "rb") as fh:
        fh.read(12)
        clen, _ = struct.unpack("<II", fh.read(8))
        meta = json.loads(fh.read(clen))
        blen, _ = struct.unpack("<II", fh.read(8))
        blob = fh.read(blen)
    prim = meta["meshes"][0]["primitives"][0]

    def accessor(index: int) -> np.ndarray:
        acc = meta["accessors"][index]
        view = meta["bufferViews"][acc["bufferView"]]
        offset = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[acc["type"]]
        dtype = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[acc["componentType"]]
        stride = view.get("byteStride") or 0
        itemsize = np.dtype(dtype).itemsize * ncomp
        if stride and stride != itemsize:
            raw = np.frombuffer(blob, dtype=np.uint8, count=stride * acc["count"], offset=offset).reshape(acc["count"], stride)
            return np.ascontiguousarray(raw[:, :itemsize]).view(dtype).reshape(acc["count"], ncomp)
        return np.frombuffer(blob, dtype=dtype, count=acc["count"] * ncomp, offset=offset).reshape(acc["count"], ncomp)

    pos = accessor(prim["attributes"]["POSITION"]).astype(np.float64)
    idx = accessor(prim["indices"]).reshape(-1, 3).astype(np.int64)
    ext = pos.max(0) - pos.min(0)
    scale = 100.0 / max(float(ext.max()), 1e-9)
    tri = (pos - pos.min(0))[idx] * scale
    signed = float(np.einsum("ij,ij->", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0)
    dims = [round(float(v) * scale, 1) for v in ext]
    raw_vol = abs(signed) / 1000.0
    bbox_vol = dims[0] * dims[1] * dims[2] / 1000.0
    if raw_vol >= max(0.5, bbox_vol * 0.05) and raw_vol <= bbox_vol * 1.15:
        volume = round(raw_vol, 1)
    else:
        volume = round(max(1.0, bbox_vol * 0.26), 1)
    return {
        "triangleCount": int(idx.shape[0]),
        "vertexCount": int(pos.shape[0]),
        "dimensionsMm": {"x": dims[0], "y": dims[1], "z": dims[2]},  # GLB axes, not re-oriented to z-up
        "volumeCm3": volume,
        "weightGramsPla": max(4, round(volume * 0.45 * 1.24)),
        "estimatedMinutes": max(20, round(volume * 2.1)),
    }


# --------------------------------------------------------------------------------------------------------------------
# Handler
# --------------------------------------------------------------------------------------------------------------------
PIXAL3D_ONLY_PARAMS = (
    "pipeline_type", "steps", "remesh", "remesh_band", "remesh_project", "max_num_tokens", "enhance_front_texture",
    "sparse_structure_sampler_params", "shape_slat_sampler_params", "tex_slat_sampler_params", "views", "transforms",
    "manual_fov", "include_autotune_cache",
)


def _export_autotune_cache_b64() -> Optional[str]:
    try:
        import flex_gemm.utils as fg_utils

        fg_utils.save_autotune_cache(RUNTIME_AUTOTUNE_CACHE)
        with open(RUNTIME_AUTOTUNE_CACHE, "rb") as fh:
            return base64.b64encode(gzip.compress(fh.read())).decode("ascii")
    except Exception as exc:  # noqa: BLE001
        print(f"[sprint3d] autotune cache export skipped: {exc}", flush=True)
        return None


def handler(job: Dict[str, Any]) -> Dict[str, Any]:
    global _JOBS_SERVED
    t_start = time.time()
    inp = job.get("input") or {}
    job_id = job.get("id") or uuid.uuid4().hex
    _JOBS_SERVED += 1
    is_first_job = _JOBS_SERVED == 1

    if inp.get("warmup_only"):
        load_model()
        out_warm: Dict[str, Any] = {
            "ok": True, "engine": "sprint3d", "warmed": True, "is_first_job": is_first_job,
            "boot_metrics": _BOOT_METRICS, "elapsed_sec": round(time.time() - t_start, 2),
        }
        if inp.get("export_autotune_cache"):
            out_warm["autotune_cache_gz_base64"] = _export_autotune_cache_b64()
        return out_warm

    randomize_seed = bool(inp.get("randomize_seed", False))
    seed = random.randint(0, 2**31 - 1) if randomize_seed else int(inp.get("seed", DEFAULT_SEED))
    texture_size = max(512, min(4096, int(inp.get("texture_size", DEFAULT_TEXTURE))))
    decimation_target = max(50_000, min(1_000_000, int(inp.get("decimation_target", DEFAULT_DECIMATION))))
    object_id = str(inp.get("object_id") or "obj")  # seeds the fine-shape noise together with `seed` (job-independent)
    upload_url = str(inp.get("upload_url") or "").strip()
    public_glb_url = str(inp.get("public_glb_url") or "").strip() or None
    ignored = sorted(k for k in PIXAL3D_ONLY_PARAMS if k in inp)

    img = load_input_image(str(inp.get("image") or ""))
    if not _has_alpha_cutout(img):
        raise ValueError(
            "Sprint3D worker needs an RGBA cutout (transparent background); RMBG-2.0 is not available in this worker"
        )

    model = load_model()
    from sprint3d import config as s3d_config

    if (decimation_target, texture_size) != (DEFAULT_DECIMATION, DEFAULT_TEXTURE):
        # Non-default export settings: EXPORT is a module-level constant read by Config.export on every request.
        s3d_config.EXPORT = s3d_config.ExportSettings(decimation_target=decimation_target, texture_size=texture_size)
    else:
        s3d_config.EXPORT = s3d_config.ExportSettings(decimation_target=DEFAULT_DECIMATION, texture_size=DEFAULT_TEXTURE)

    workdir = tempfile.mkdtemp(prefix=f"sprint3d_{job_id}_")
    try:
        in_path = os.path.join(workdir, "input.png")
        img.save(in_path)
        glb_path = os.path.join(workdir, "model.glb")

        t_gen = time.time()
        torch.manual_seed(seed)
        result = model.run(in_path, glb_path, object_id=object_id, seed=seed, work_dir=workdir)
        timings = result["timings"]
        stats = result.get("stats", {})
        e2e = float(timings.get("e2e_s", time.time() - t_gen))
        export_sec = round(float(timings.get("to_glb_s", 0.0)) + float(timings.get("export_s", 0.0)), 2)
        gen_sec = round(max(e2e - export_sec, 0.0), 2)
        glb_bytes = os.path.getsize(glb_path)

        try:
            mesh_stats: Optional[Dict[str, Any]] = _glb_mesh_stats(glb_path)
        except Exception as exc:  # noqa: BLE001
            print(f"[sprint3d] mesh stats skipped: {exc}", flush=True)
            mesh_stats = None

        out: Dict[str, Any] = {
            "engine": "sprint3d",
            "seed": seed,
            "pipeline_type": "sprint3d_students_1536",
            "glb_bytes": glb_bytes,
            "decimation_target": decimation_target,
            "texture_size": texture_size,
            "faces": stats.get("output_faces"),
            "gen_sec": gen_sec,
            "export_sec": export_sec,
            "e2e_s": round(e2e, 2),
            "timings": {k: round(v, 3) for k, v in timings.items() if isinstance(v, (int, float))},
            "cuda_peak_allocated_mib": stats.get("cuda_peak_allocated_mib"),
            "mesh_stats": mesh_stats,
            "ignored_params": ignored,
            "is_first_job": is_first_job,
            "boot_metrics": _BOOT_METRICS,
        }
        if upload_url:
            t_up = time.time()
            out["glb_url"] = upload_glb_direct(glb_path, upload_url, public_glb_url)
            out["upload_sec"] = round(time.time() - t_up, 2)
        else:
            gz = gzip.compress(open(glb_path, "rb").read(), compresslevel=6)
            if len(gz) > MAX_INLINE_GZIP_BYTES:
                raise RuntimeError(
                    f"GLB is {len(gz)} bytes gzipped (> {MAX_INLINE_GZIP_BYTES}); pass upload_url to receive it"
                )
            out["glb_gz_base64"] = base64.b64encode(gz).decode("ascii")
            out["gz_bytes"] = len(gz)
        if bool(inp.get("include_autotune_cache", False)):
            out["autotune_cache_gz_base64"] = _export_autotune_cache_b64()
        out["total_sec"] = round(time.time() - t_start, 2)
        return out
    finally:
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            except Exception:  # noqa: BLE001
                pass
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    if os.environ.get("PRELOAD_MODEL_ON_BOOT", "1") == "1":
        load_model()
        if os.environ.get("WARMUP_ON_BOOT", "1") == "1":
            warmup_on_boot()
    runpod.serverless.start({"handler": handler})
