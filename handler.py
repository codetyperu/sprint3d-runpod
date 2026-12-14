"""RunPod Serverless handler for Sprint3D HQ (AlayaLab/sprint3d + watertight solid geometry & true-photo texture).

TEST WORKER. Weights are CC BY-NC 4.0 (students), RMBG-2.0 is not used (input must be an RGBA cutout).

Upgrades over stock Release #2:
  1. Baked `AlayaLab/sprint3d` students + baked RTX 5090 `flex_gemm_autotune.json` + 12-thread RAM warm-read of Cached
     `TencentARC/Pixal3D` (eliminates ~430 s HF cold-start download and ~60 s per-bucket FlexGEMM autotuner stalls).
  2. 2-phase 32 GB VRAM schedule + OOM self-healing: keeps `tex_1024` on CPU during `_shape` and keeps all flow models
     except `ss_flow` off GPU during `decode_shape_slat` + `CelloCut 1024` (~23 GB free VRAM -> zero OOM on 32 GB 5090).
  3. Runtime per-request student/teacher switching (`mode`: `"students_hq"`, `"hybrid_fine_g5"`, `"hybrid_g5"`,
     `"stock"`) + `use_teacher_texture=True` default in HQ modes (runs full 12-step Pixal3D teacher texture +3.5 s
     instead of washed-out muddy 2-step `texture_student`, fixing both fur/skin micro-detail and PBR roughness).
  4. Dual geometry/texture conditioning (`lift_black_floor=True`, `0.16` for SS + Shape 512/1024, `0.0` un-lifted RGB
     for Tex 1024) + cutout sanitizer + cast ground-shadow stripper + universal Oklab hue-sector neutral-protected
     `color_ref_image` harmonization (restores exact client photo coat/skin/object colors after KIE `turn20clean`).
  5. Stage-1 64^3 3-axis sparse pinhole cleanup + CelloCut (`sign_mode="solid"`) flood-fill narrow-band Dual Contouring
     at full `min(res, 1024)` grid + floating sliver filter + CuMesh manifold & orientation repair + Sprint3D GPU UV
     atlas + GPU 3D-nearest occupied-voxel void-texel healer + GPU 2K front photo projection + `doubleSided=True`.
"""
from __future__ import annotations

import base64
import collections
import contextlib
import dataclasses
import gc
import gzip
import hmac
import http.server
import io
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.parse
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple

VOLUME_ROOT = "/runpod-volume"
MANAGED_HF_CACHE = os.path.join(VOLUME_ROOT, "huggingface-cache", "hub")
WEIGHTS_ROOT = os.environ.get("SPRINT3D_WEIGHTS", "/opt/sprint3d-weights")
PIXAL3D_SRC = os.environ.get("SPRINT3D_PIXAL3D_SRC", "/opt/sprint3d/third_party/Pixal3D")
APP_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_INLINE_GZIP_BYTES = int(os.environ.get("MAX_INLINE_GZIP_BYTES", str(6_500_000)))
THREADS = max(2, min(int(os.environ.get("SPRINT3D_THREADS", "16")), os.cpu_count() or 8))
WARM_READ_WORKERS = max(1, min(24, int(os.environ.get("WARM_READ_WORKERS", "12"))))
DEFAULT_SEED = 42
DEFAULT_DECIMATION = 1_000_000
DEFAULT_TEXTURE = 4096
OFFLOAD_MODE = os.environ.get("SPRINT3D_OFFLOAD", "1")

for _p in (APP_DIR, PIXAL3D_SRC, "/opt/sprint3d/src"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("HF_HOME", "/tmp/huggingface-sprint3d")
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = os.environ.get("HF_HUB_ENABLE_HF_TRANSFER", "1")
BAKED_AUTOTUNE_CACHE = os.environ.get("BAKED_AUTOTUNE_CACHE", os.path.join(APP_DIR, "flex_gemm_autotune.json"))
RUNTIME_AUTOTUNE_CACHE = "/tmp/flex_gemm_autotune.json"
_AUTOTUNE_SEEDED = False
if os.path.isfile(BAKED_AUTOTUNE_CACHE) and os.path.getsize(BAKED_AUTOTUNE_CACHE) > 32:
    try:
        if not os.path.isfile(RUNTIME_AUTOTUNE_CACHE):
            shutil.copyfile(BAKED_AUTOTUNE_CACHE, RUNTIME_AUTOTUNE_CACHE)
        _AUTOTUNE_SEEDED = True
    except OSError as _seed_err:
        print(f"[sprint3d] Warning: could not seed autotune cache: {_seed_err}", flush=True)

from sprint3d.pipeline import configure_process  # noqa: E402

configure_process(threads=THREADS, autotune_cache=RUNTIME_AUTOTUNE_CACHE)
_IS_WSL2 = os.path.exists("/dev/dxg") or ("microsoft" in getattr(os, "uname", lambda: type("U", (), {"release": ""})())().release.lower())
if _IS_WSL2:
    # WSL2 /dev/dxg does not support stream-ordered VMM unmapping (`expandable_segments:True`), which otherwise
    # triggers `CUDA driver error: device not ready` and `!handles_.at(i)` in CUDACachingAllocator.cpp:396.
    # Pairing `garbage_collection_threshold:0.65` with `set_per_process_memory_fraction(0.85)` activates PyTorch's
    # active block reclamation at ~18 GiB and prevents Windows WDDM from ever spilling into slow PCIe shared RAM!
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "garbage_collection_threshold:0.65,max_split_size_mb:128"

import numpy as np  # noqa: E402
import requests  # noqa: E402
import runpod  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

if _IS_WSL2 and torch.cuda.is_available():
    torch.cuda.init()
    try:
        _wsl2_frac = max(0.50, min(0.94, float(os.environ.get("SPRINT3D_WSL2_VRAM_FRACTION", "0.85"))))
        torch.cuda.set_per_process_memory_fraction(_wsl2_frac, 0)
    except Exception as _frac_err:  # noqa: BLE001
        print(f"[sprint3d] Notice: set_per_process_memory_fraction skipped: {_frac_err}", flush=True)

_MODEL: Any = None
_MV_PIPE: Any = None
_SHARED_DINO_REF: Any = None
_SHARED_NAF_REF: Any = None
_SPARSE_FLOW_KV_SCOPE_FN: Any = None
_WEIGHTS_PREPARED = False
_BOOT_METRICS: Dict[str, Any] = {"autotune_seeded": _AUTOTUNE_SEEDED}
_JOBS_SERVED = 0
_PATCHES_INSTALLED = False
_REQ_CTX = threading.local()

CANONICAL_CAMERA_ANGLE_X = 0.3490658503988659
CANONICAL_RADIUS = 3.1192049980163574
CANONICAL_TRANSFORMS_4 = [
    [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, -CANONICAL_RADIUS], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
    [[0.0, 0.0, 1.0, CANONICAL_RADIUS], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
    [[-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, CANONICAL_RADIUS], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
    [[0.0, 0.0, -1.0, -CANONICAL_RADIUS], [-1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
]
MV_REQUIRED_REL_FILES = (
    "pipeline_mv.json",
    "ckpts/ss_flow_img_dit_1_3B_64_bf16_mv.json",
    "ckpts/ss_flow_img_dit_1_3B_64_bf16_mv.safetensors",
    "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16_mv.json",
    "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16_mv.safetensors",
    "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16_mv.json",
    "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16_mv.safetensors",
    "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16_mv.json",
    "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16_mv.safetensors",
)


def _get_req_opts() -> Dict[str, Any]:
    return getattr(_REQ_CTX, "opts", None) or {}


# --------------------------------------------------------------------------------------------------------------------
# Weights & parallel RAM warm-read
# --------------------------------------------------------------------------------------------------------------------
def _source(name: str) -> Dict[str, Any]:
    from sprint3d.auxiliary import load_sources

    return load_sources()[name]


def _has_all_files(base: str, source: Dict[str, Any]) -> bool:
    if not os.path.isdir(base):
        return False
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
    names.sort(key=lambda d: 0 if d == pinned_revision else 1)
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
    src = _source(name)
    local_sub = src.get("local_dir", name)
    for ext_root in (os.environ.get("SPRINT3D_EXTERNAL_WEIGHTS", ""), WEIGHTS_ROOT):
        if not ext_root:
            continue
        baked_dir = os.path.join(ext_root, local_sub)
        if not os.path.islink(baked_dir) and _has_all_files(baked_dir, src):
            print(f"[sprint3d] {src['repo']}: using local/baked weights at {baked_dir}", flush=True)
            _BOOT_METRICS[f"{name}_source"] = f"baked:{baked_dir}"
            return baked_dir

    repo, rev = src["repo"], src["revision"]
    for snap in _cached_snapshot_candidates(repo, rev):
        if _has_all_files(snap, src):
            print(f"[sprint3d] {repo}: using Cached Models snapshot {snap}", flush=True)
            _BOOT_METRICS[f"{name}_source"] = f"cached:{os.path.basename(snap)}"
            return snap

    from huggingface_hub import snapshot_download

    target = os.path.join(_writable_download_root(), name)
    if _has_all_files(target, src):
        print(f"[sprint3d] {repo}: reusing pre-downloaded weights at {target}", flush=True)
        _BOOT_METRICS[f"{name}_source"] = f"local:{target}"
        return target

    t0 = time.time()
    print(f"[sprint3d] {repo}@{rev[:12]} not in baked/Cached Models, downloading to {target}", flush=True)
    snapshot_download(repo, revision=rev, local_dir=target, allow_patterns=[e["path"] for e in src["files"]])
    if not _has_all_files(target, src):
        raise RuntimeError(f"{repo}: downloaded files do not match weights/sources.json sizes")
    _BOOT_METRICS[f"{name}_source"] = f"download:{round(time.time() - t0, 1)}s"
    return target


def _link_if_needed(name: str, target: str) -> None:
    link = os.path.join(WEIGHTS_ROOT, name)
    if os.path.abspath(link) == os.path.abspath(target) and not os.path.islink(link):
        return
    if os.path.islink(link):
        os.unlink(link)
    elif os.path.isdir(link):
        shutil.rmtree(link)
    os.makedirs(WEIGHTS_ROOT, exist_ok=True)
    os.symlink(target, link)


def _warm_dirs_to_ram(dirs: List[str]) -> Dict[str, Any]:
    t0 = time.time()
    seen = set()
    files: List[Tuple[str, int]] = []
    for root_dir in dirs:
        if not root_dir or not os.path.isdir(root_dir):
            continue
        for dirpath, _, filenames in os.walk(root_dir, followlinks=True):
            for fname in filenames:
                if not fname.endswith((".safetensors", ".bin", ".pt", ".pth", ".json")):
                    continue
                if "_mv." in fname:
                    continue
                fpath = os.path.realpath(os.path.join(dirpath, fname))
                if fpath in seen or not os.path.isfile(fpath):
                    continue
                seen.add(fpath)
                try:
                    sz = os.path.getsize(fpath)
                except OSError:
                    continue
                if sz > 0:
                    files.append((fpath, sz))
    if not files:
        return {"files": 0, "gb": 0.0, "sec": 0.0, "mb_per_s": 0.0}

    files.sort(key=lambda x: x[1], reverse=True)
    chunk_size = 16 * 1024 * 1024

    def _read_one(p: str) -> int:
        tot = 0
        with open(p, "rb") as fh:
            while True:
                buf = fh.read(chunk_size)
                if not buf:
                    break
                tot += len(buf)
        return tot

    total_bytes = 0
    with ThreadPoolExecutor(max_workers=WARM_READ_WORKERS) as pool:
        for nb in pool.map(_read_one, [p for p, _ in files]):
            total_bytes += nb
    elapsed = max(0.01, time.time() - t0)
    gb = round(total_bytes / (1024**3), 2)
    mb_s = round((total_bytes / (1024**2)) / elapsed, 1)
    print(f"[sprint3d] Parallel RAM warm-read: {len(files)} files, {gb} GB in {elapsed:.2f}s ({mb_s} MB/s)", flush=True)
    return {"files": len(files), "gb": gb, "sec": round(elapsed, 2), "mb_per_s": mb_s}


def _host_ram_gb() -> float:
    try:
        return float((os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024**3))
    except (AttributeError, ValueError, OSError):
        return 64.0


def prepare_weights() -> None:
    global _WEIGHTS_PREPARED
    if _WEIGHTS_PREPARED:
        return
    t0 = time.time()
    resolved_dirs = []
    for name in ("pixal3d", "students"):
        target = _resolve_hf_source(name)
        _link_if_needed(name, target)
        resolved_dirs.append(target)
    for name in ("dinov3", "moge2", "naf"):
        d = os.path.join(WEIGHTS_ROOT, _source(name)["local_dir"])
        if not _has_all_files(d, _source(name)):
            print(f"[sprint3d] WARNING: baked {name} missing or incomplete, falling back to hub at runtime", flush=True)
        else:
            resolved_dirs.append(d)
    sys_ram_gb = _host_ram_gb()
    if sys_ram_gb >= 42.0:
        _BOOT_METRICS["warm_read"] = _warm_dirs_to_ram(resolved_dirs)
    else:
        print(f"[sprint3d] Skipping full 29.6 GB RAM warm-read on {sys_ram_gb:.1f} GB RAM host", flush=True)
        _BOOT_METRICS["warm_read"] = {"skipped_low_ram_gb": round(sys_ram_gb, 1)}
    _BOOT_METRICS["weights_prepare_sec"] = round(time.time() - t0, 2)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    _WEIGHTS_PREPARED = True


# --------------------------------------------------------------------------------------------------------------------
# Cutout sanitization, shadow stripping, Oklab reference-photo color harmonization, and dual black-floor conditioning
# --------------------------------------------------------------------------------------------------------------------
def _srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l_ = np.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m_ = np.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s_ = np.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    A = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    B = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.stack([L, A, B], axis=-1)


def _oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    l_ = (L + 0.3963377774 * A + 0.2158037573 * B) ** 3
    m_ = (L - 0.1055613458 * A - 0.0638541728 * B) ** 3
    s_ = (L - 0.0894841775 * A - 1.2914855480 * B) ** 3
    r = +4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_
    g = -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_
    b = -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_
    lin = np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)


def _harmonize_cutout_to_ref_oklab(tgt_rgba_pil: Image.Image, ref_rgba_pil: Image.Image) -> Image.Image:
    """Universal hue-sector Oklab color harmonization with neutral white/gray/black protection."""
    try:
        from scipy import ndimage

        tgt = np.array(tgt_rgba_pil.convert("RGBA"), dtype=np.float32)
        ref = np.array(ref_rgba_pil.convert("RGBA"), dtype=np.float32)
        t_mask = ndimage.binary_erosion(tgt[..., 3] >= 200, iterations=2)
        r_mask = (
            ndimage.binary_erosion(ref[..., 3] >= 200, iterations=2)
            if int((ref[..., 3] < 240).sum()) > 200
            else np.ones(ref.shape[:2], dtype=bool)
        )
        if int(t_mask.sum()) < 500 or int(r_mask.sum()) < 500:
            return tgt_rgba_pil

        t_lab_all = _srgb_to_oklab(tgt[..., :3] / 255.0)
        r_lab = _srgb_to_oklab(ref[..., :3][r_mask] / 255.0)
        t_lab = t_lab_all[t_mask]

        t_C = np.hypot(t_lab_all[..., 1], t_lab_all[..., 2])
        t_h = np.arctan2(t_lab_all[..., 2], t_lab_all[..., 1])
        tc_fg, th_fg, tl_fg = np.hypot(t_lab[:, 1], t_lab[:, 2]), np.arctan2(t_lab[:, 2], t_lab[:, 1]), t_lab[:, 0]
        rc_fg, rh_fg, rl_fg = np.hypot(r_lab[:, 1], r_lab[:, 2]), np.arctan2(r_lab[:, 2], r_lab[:, 1]), r_lab[:, 0]

        # When prep removed a colorful occluder (e.g. a hand holding an achromatic/clear object), measure global
        # lightness strictly on matching neutral foreground subsets so the removed occluder never skews L_adj.
        t_neu = tc_fg < 0.035
        r_neu = rc_fg < 0.035
        if float((tc_fg >= 0.026).mean()) < 0.18 and float((rc_fg >= 0.026).mean()) > 0.28 and int(t_neu.sum()) >= 300 and int(r_neu.sum()) >= 300:
            t_p15, t_p50, t_p85 = np.percentile(tl_fg[t_neu], [15, 50, 85])
            r_p15, r_p50, r_p85 = np.percentile(rl_fg[r_neu], [15, 50, 85])
        else:
            t_p15, t_p50, t_p85 = np.percentile(tl_fg, [15, 50, 85])
            r_p15, r_p50, r_p85 = np.percentile(rl_fg, [15, 50, 85])
        l_gain = float(np.clip((r_p85 - r_p15) / max(1e-4, t_p85 - t_p15), 0.85, 1.22))
        l_shift = float(np.clip(r_p50 - t_p50, -0.11, 0.11))
        L_adj = (t_lab_all[..., 0] - t_p50) * (1.0 + 0.78 * (l_gain - 1.0)) + t_p50 + 0.82 * l_shift

        K = 12
        centers = np.linspace(-np.pi, np.pi, K, endpoint=False)
        c_ratios = np.ones(K, dtype=np.float32)
        h_shifts = np.zeros(K, dtype=np.float32)
        l_offsets = np.zeros(K, dtype=np.float32)

        t_chr = tc_fg >= 0.026
        r_chr = rc_fg >= 0.026
        min_n = max(80, int(0.004 * len(tc_fg)))
        for k, hc in enumerate(centers):
            td = np.abs(np.angle(np.exp(1j * (th_fg - hc))))
            rd = np.abs(np.angle(np.exp(1j * (rh_fg - hc))))
            tm = t_chr & (td <= np.deg2rad(36.0))
            rm = r_chr & (rd <= np.deg2rad(36.0))
            if int(tm.sum()) >= min_n and int(rm.sum()) >= min_n:
                c_ratios[k] = float(np.clip(np.percentile(rc_fg[rm], 65) / max(1e-4, np.percentile(tc_fg[tm], 65)), 0.78, 1.72))
                dh = float(np.angle(np.mean(np.exp(1j * rh_fg[rm])) / np.mean(np.exp(1j * th_fg[tm]))))
                h_shifts[k] = float(np.clip(dh, -np.deg2rad(16.0), np.deg2rad(16.0)) * 0.88)
                l_offsets[k] = float(np.clip(np.median(rl_fg[rm]) - np.median(tl_fg[tm]) - 0.82 * l_shift, -0.08, 0.08) * 0.72)

        ang_diff = np.angle(np.exp(1j * (t_h[..., None] - centers[None, None, :])))
        w_k = np.maximum(0.0, np.cos(ang_diff * 0.5)) ** 8
        w_k /= np.maximum(1e-8, w_k.sum(axis=-1, keepdims=True))
        pix_c_ratio = (w_k * c_ratios).sum(axis=-1)
        pix_h_shift = (w_k * h_shifts).sum(axis=-1)
        pix_l_off = (w_k * l_offsets).sum(axis=-1)

        u_chr = np.clip((t_C - 0.018) / (0.052 - 0.018), 0.0, 1.0)
        w_chr = u_chr * u_chr * (3.0 - 2.0 * u_chr)

        C_new = t_C * (1.0 + w_chr * (pix_c_ratio - 1.0))
        h_new = t_h + w_chr * pix_h_shift
        L_new = np.clip(L_adj + w_chr * pix_l_off, 0.0, 1.0)

        fg_any = tgt[..., 3] > 0
        out_lab = np.stack(
            [
                np.where(fg_any, L_new, t_lab_all[..., 0]),
                np.where(fg_any, C_new * np.cos(h_new), t_lab_all[..., 1]),
                np.where(fg_any, C_new * np.sin(h_new), t_lab_all[..., 2]),
            ],
            axis=-1,
        )
        out_rgb = np.clip(np.rint(_oklab_to_srgb(out_lab) * 255.0), 0, 255).astype(np.uint8)
        return Image.fromarray(np.dstack([out_rgb, tgt[..., 3].astype(np.uint8)]), mode="RGBA")
    except Exception as exc:  # noqa: BLE001
        print(f"[sprint3d] Notice: color_ref harmonization skipped: {exc}", flush=True)
        return tgt_rgba_pil


def _sanitize_cutout_rgba(raw_img: Image.Image) -> Image.Image:
    try:
        from scipy import ndimage

        rgba = np.array(raw_img.convert("RGBA"), dtype=np.uint8)
        rgb = rgba[..., :3].copy()
        alpha = rgba[..., 3].copy()
        h, w = alpha.shape
        if h < 16 or w < 16 or int((alpha < 250).sum()) == 0:
            return raw_img

        core = alpha >= 96
        lbl, n_cc = ndimage.label(core, structure=np.ones((3, 3), dtype=bool))
        if n_cc == 0:
            return raw_img
        cnt = np.bincount(lbl.ravel())
        cnt[0] = 0
        max_c = int(cnt.max())
        if max_c <= 0:
            return raw_img

        min_keep = max(1, int(round(0.015 * float(max_c))))
        keep_lut = cnt >= min_keep
        keep_lut[0] = False
        kept_core = keep_lut[lbl]
        dropped_core = core & (~kept_core)

        d_keep = ndimage.distance_transform_edt(~kept_core).astype(np.float32)
        d_drop = (
            ndimage.distance_transform_edt(~dropped_core).astype(np.float32)
            if dropped_core.any()
            else np.full_like(d_keep, 1e9)
        )
        max_halo = max(5.0, 0.0075 * float(max(h, w)))
        killed = (alpha > 0) & ((d_drop < d_keep) | (d_keep > max_halo))
        if killed.any():
            alpha[killed] = 0

        rim = (alpha > 0) & (alpha < 160)
        solid = alpha >= 180
        if rim.any() and solid.any():
            _, nearest_idx = ndimage.distance_transform_edt(~solid, return_distances=True, return_indices=True)
            nearest_rgb = rgb[nearest_idx[0], nearest_idx[1]].astype(np.float32)
            rim_rgb = rgb[rim].astype(np.float32)
            w_dehalo = ((160.0 - alpha[rim].astype(np.float32)) / 160.0)[:, None] * 0.85
            dehaloed = rim_rgb * (1.0 - w_dehalo) + nearest_rgb[rim] * w_dehalo
            rgb[rim] = np.clip(np.rint(dehaloed), 0, 255).astype(np.uint8)

        return Image.fromarray(np.dstack([rgb, alpha]), mode="RGBA")
    except Exception:  # noqa: BLE001
        return raw_img


def _strip_cast_ground_shadow_rgba(pil_im: Image.Image) -> Image.Image:
    try:
        from scipy import ndimage

        rgba = np.array(pil_im.convert("RGBA"), dtype=np.uint8)
        h, w = rgba.shape[:2]
        alpha = rgba[..., 3]
        fg_ys = np.where((alpha >= 96).any(axis=1))[0]
        if fg_ys.size == 0:
            return pil_im
        y_top, y_bot = int(fg_ys[0]), int(fg_ys[-1])
        obj_h = y_bot - y_top + 1
        if obj_h < int(round(h * 0.15)):
            return pil_im

        max_seg_thick = max(14, int(round(obj_h * 0.115)))
        air_gap_req = max(14, int(round(obj_h * 0.018)))
        max_start_from_bot = max(16, int(round(obj_h * 0.14)))
        bridge_pinhole = 8

        rgb_i16 = rgba[..., :3].astype(np.int16)
        luma_all = (0.299 * rgb_i16[..., 0] + 0.587 * rgb_i16[..., 1] + 0.114 * rgb_i16[..., 2]).astype(np.float32)
        sat_all = (rgb_i16.max(axis=2) - rgb_i16.min(axis=2)).astype(np.int16)
        grad_all = np.zeros((h, w), dtype=np.int16)
        if h > 4 and w > 4:
            gx = np.abs(rgb_i16[1:-1, 2:] - rgb_i16[1:-1, :-2]).max(axis=2)
            gy = np.abs(rgb_i16[2:, 1:-1] - rgb_i16[:-2, 1:-1]).max(axis=2)
            interior_ok = (
                (alpha[1:-1, :-2] >= 160)
                & (alpha[1:-1, 2:] >= 160)
                & (alpha[:-2, 1:-1] >= 160)
                & (alpha[2:, 1:-1] >= 160)
            )
            grad_all[1:-1, 1:-1] = np.where(interior_ok, np.maximum(gx, gy), 0)

        is_shadow_col = np.zeros(w, dtype=bool)
        seg_y0 = np.full(w, -1, dtype=np.int32)
        seg_y1 = np.full(w, -1, dtype=np.int32)
        min_yb = max(0, y_bot - max_start_from_bot)
        fg24 = alpha >= 24

        for x in range(w):
            col_fg = fg24[:, x]
            cand = np.where(col_fg[min_yb : y_bot + 1])[0]
            if cand.size == 0:
                continue
            yb = min_yb + int(cand[-1])
            yt, air_run, aborted = yb, 0, False
            for y in range(yb - 1, -1, -1):
                if col_fg[y]:
                    if air_run <= bridge_pinhole:
                        yt, air_run = y, 0
                        if yb - yt + 1 > max_seg_thick:
                            aborted = True
                            break
                    else:
                        break
                else:
                    air_run += 1
                    if air_run >= air_gap_req:
                        break
            if aborted or air_run < air_gap_req or (yb - yt + 1) > max_seg_thick:
                continue
            sl_fg = col_fg[yt : yb + 1]
            n = int(sl_fg.sum())
            if n < 4:
                continue
            sl_luma = luma_all[yt : yb + 1, x][sl_fg]
            if bool((sl_luma < 85.0).any()):
                continue
            sl_grad = grad_all[yt : yb + 1, x][sl_fg].copy()
            if sl_grad.size > 4:
                sl_grad[:2] = 0
                sl_grad[-2:] = 0
            if int((sl_grad >= 30).sum()) > max(1, n // 33):
                continue
            sl_r = rgb_i16[yt : yb + 1, x, 0][sl_fg]
            sl_g = rgb_i16[yt : yb + 1, x, 1][sl_fg]
            sl_b = rgb_i16[yt : yb + 1, x, 2][sl_fg]
            sl_sat = sat_all[yt : yb + 1, x][sl_fg]
            sh_mask = (
                (sl_luma >= 95.0)
                & (sl_luma <= 242.0)
                & (sl_sat <= 52)
                & (sl_b >= sl_r + 4)
                & (sl_b >= sl_g)
                & (sl_grad <= 26)
            )
            if float(sh_mask.sum()) / float(n) >= 0.80:
                is_shadow_col[x] = True
                seg_y0[x], seg_y1[x] = yt, yb

        for x in range(2, w - 2):
            if not is_shadow_col[x] and (is_shadow_col[x - 1] or is_shadow_col[x - 2]) and (is_shadow_col[x + 1] or is_shadow_col[x + 2]):
                ref_l = x - 1 if is_shadow_col[x - 1] else x - 2
                ref_r = x + 1 if is_shadow_col[x + 1] else x + 2
                is_shadow_col[x] = True
                seg_y0[x] = min(int(seg_y0[ref_l]), int(seg_y0[ref_r]))
                seg_y1[x] = max(int(seg_y1[ref_l]), int(seg_y1[ref_r]))

        min_run_w = max(16, int(round(w * 0.03)))
        stripped = 0
        x = 0
        out_alpha = alpha.copy()
        while x < w:
            if not is_shadow_col[x]:
                x += 1
                continue
            x_end = x
            while x_end + 1 < w and is_shadow_col[x_end + 1]:
                x_end += 1
            if x_end - x + 1 >= min_run_w:
                for cx in range(x, x_end + 1):
                    cy0 = max(0, int(seg_y0[cx]) - 3)
                    cy1 = min(h, int(seg_y1[cx]) + 4)
                    stripped += int((out_alpha[cy0:cy1, cx] > 0).sum())
                    out_alpha[cy0:cy1, cx] = 0
            x = x_end + 1
        if stripped <= 0:
            return pil_im

        core = out_alpha >= 48
        lbl, n_cc = ndimage.label(core, structure=np.ones((3, 3), dtype=bool))
        if n_cc > 1:
            cnt = np.bincount(lbl.ravel())
            cnt[0] = 0
            max_c = int(cnt.max())
            crumb_lut = (cnt > 0) & (cnt < max(16, int(round(0.002 * max_c))))
            crumb_lut[0] = False
            crumbs = crumb_lut[lbl]
            if crumbs.any():
                out_alpha[ndimage.binary_dilation(crumbs, iterations=2)] = 0
        out_rgba = rgba.copy()
        out_rgba[..., 3] = out_alpha
        return Image.fromarray(out_rgba, mode="RGBA")
    except Exception:  # noqa: BLE001
        return pil_im


def _make_lifted_black_floor_rgba(raw_rgba: Image.Image, black_floor: float = 0.15) -> Image.Image:
    arr = np.array(raw_rgba.convert("RGBA"), dtype=np.uint8)
    if black_floor <= 0.0:
        return raw_rgba
    rgb_f = arr[..., :3].astype(np.float32) / 255.0
    # Monotonic C^3 shadow-toe lift: lifts pitch-black opaque foreground (0.0 -> 0.15) safely above (0,0,0) empty air
    # (preventing holes in dark shadows/ankles/eyes/hair/tires/boots) while keeping 93-99% of midtone/highlight contrast.
    toe = rgb_f + float(black_floor) * ((1.0 - rgb_f) ** 4)
    lifted = np.clip(np.rint(toe * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(np.dstack([lifted, arr[..., 3]]), mode="RGBA")


def _prepare_aligned_hi_rgba(raw_img: Image.Image, target_res: int = 2048) -> Optional[Image.Image]:
    try:
        rgba = raw_img.convert("RGBA")
        w_orig, h_orig = rgba.size
        max_size = max(w_orig, h_orig)
        if max_size < 32:
            return None
        scale = min(1.0, 1024.0 / float(max_size))
        im1024 = (
            rgba.resize((int(w_orig * scale), int(h_orig * scale)), Image.Resampling.LANCZOS)
            if scale < 1.0
            else rgba
        )
        alpha1024 = np.array(im1024)[:, :, 3]
        fg = np.argwhere(alpha1024 > 0.8 * 255)
        if fg.size == 0:
            return None
        bx0, by0 = int(np.min(fg[:, 1])), int(np.min(fg[:, 0]))
        bx1, by1 = int(np.max(fg[:, 1])), int(np.max(fg[:, 0]))
        cx, cy = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
        size1024 = int(max(bx1 - bx0, by1 - by0) * 1.1)
        half1024 = size1024 // 2
        if half1024 <= 4:
            return None
        cropped = rgba.crop(
            (
                int(round((cx - half1024) / scale)),
                int(round((cy - half1024) / scale)),
                int(round((cx + half1024) / scale)),
                int(round((cy + half1024) / scale)),
            )
        )
        return cropped.resize((target_res, target_res), Image.Resampling.LANCZOS)
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------------------------------------------------
# Stage-1 64^3 3-axis sparse pinhole cleanup + CelloCut solid DC + component filter + void-texel healer + 2K front
# --------------------------------------------------------------------------------------------------------------------
def _fill_2d_small_enclosed_holes(slc: np.ndarray, max_area: int) -> np.ndarray:
    from scipy import ndimage

    inv = ~slc
    lbl, num = ndimage.label(inv)
    if num <= 1:
        return slc
    border = np.unique(np.concatenate([lbl[0, :], lbl[-1, :], lbl[:, 0], lbl[:, -1]]))
    counts = np.bincount(lbl.ravel())
    counts[0] = max_area + 1
    counts[border] = max_area + 1
    fill_lbls = np.flatnonzero(counts <= max_area)
    if fill_lbls.size == 0:
        return slc
    return slc | np.isin(lbl, fill_lbls)


def _clean_occupancy_grid_3d(
    grid: np.ndarray,
    max_hole_area: int = 9,
    min_component_voxels: int = 8,
) -> Tuple[np.ndarray, int]:
    from scipy import ndimage

    out = grid.astype(bool, copy=True)
    if min_component_voxels > 1:
        lbl3, n3 = ndimage.label(out, structure=np.ones((3, 3, 3), dtype=bool))
        if n3 > 1:
            cnt = np.bincount(lbl3.ravel())
            cnt[0] = 0
            keep = np.flatnonzero(cnt >= min_component_voxels)
            if keep.size == 0:
                keep = np.array([int(cnt.argmax())])
            out = np.isin(lbl3, keep)
    before = int(out.sum())
    if max_hole_area > 0 and before > 0:
        acc = out.copy()
        for i in range(out.shape[0]):
            acc[i, :, :] |= _fill_2d_small_enclosed_holes(out[i, :, :], max_hole_area)
        for j in range(out.shape[1]):
            acc[:, j, :] |= _fill_2d_small_enclosed_holes(acc[:, j, :], max_hole_area)
        for k in range(out.shape[2]):
            acc[:, :, k] |= _fill_2d_small_enclosed_holes(acc[:, :, k], max_hole_area)
        out = acc
    if not out.any():
        return grid.astype(bool, copy=True), 0
    return out, int(out.sum()) - before


def _filter_solid_mesh_components(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    min_ratio: float = 0.002,
) -> Tuple[torch.Tensor, torch.Tensor]:
    from scipy import sparse
    from scipy.spatial import cKDTree

    n_verts = int(vertices.shape[0])
    n_faces = int(faces.shape[0])
    if n_verts < 4 or n_faces < 4:
        return vertices, faces

    f_np = faces.detach().cpu().numpy()
    e0, e1, e2 = f_np[:, 0], f_np[:, 1], f_np[:, 2]
    rows = np.concatenate([e0, e1, e1, e2, e2, e0])
    cols = np.concatenate([e1, e0, e2, e1, e0, e2])
    adj = sparse.coo_matrix((np.ones(rows.shape[0], dtype=np.int8), (rows, cols)), shape=(n_verts, n_verts))
    n_comp, v_comp = sparse.csgraph.connected_components(adj, directed=False)
    if n_comp <= 1:
        return vertices, faces

    f_comp = v_comp[f_np[:, 0]]
    comp_counts = np.bincount(f_comp, minlength=n_comp)
    min_faces = max(250, int(n_faces * min_ratio))
    keep_lut = comp_counts >= min_faces
    main_comp = int(comp_counts.argmax())
    keep_lut[main_comp] = True

    try:
        v_np = vertices.detach().cpu().numpy().astype(np.float32)
        main_v = v_np[np.flatnonzero(v_comp == main_comp)]
        main_min, main_max = main_v.min(axis=0), main_v.max(axis=0)
        main_span = float(max(1e-6, (main_max - main_min).max()))
        kd_src = main_v[:: max(1, len(main_v) // 20000)] if len(main_v) > 20000 else main_v
        tree = cKDTree(kd_src)
        drop_lut = np.zeros(n_comp, dtype=bool)
        for cid in range(n_comp):
            if cid == main_comp or not bool(keep_lut[cid]):
                continue
            count = int(comp_counts[cid])
            c_v = v_np[np.flatnonzero(v_comp == cid)]
            if c_v.shape[0] == 0:
                continue
            c_min, c_max = c_v.min(axis=0), c_v.max(axis=0)
            ext = np.sort(c_max - c_min)
            e0_, e1_, e2_ = float(ext[0]), float(ext[1]), float(ext[2])
            c_v_sub = c_v[:: max(1, len(c_v) // 2000)] if len(c_v) > 2000 else c_v
            min_dist = float(tree.query(c_v_sub, k=1)[0].min())
            slenderness = float(e2_ / max(e1_, 1e-6))
            flatness = float(e2_ / max(e0_, 1e-6))
            pole_like = (slenderness > 7.5) or (e2_ > 0.35 * main_span and e1_ < 0.05 * main_span)
            sheet_like = flatness > 18.0 and e2_ > 0.35 * main_span
            far_debris = min_dist > 0.10 * main_span and count < int(n_faces * 0.05)
            main_floor_z = float(main_min[2])
            main_height_z = float(main_max[2] - main_min[2])
            floating_phantom = (
                count < int(n_faces * 0.045)
                and float(c_min[2]) > main_floor_z + 0.08 * main_height_z
                and min_dist > 0.008 * main_span
            )
            if (pole_like and min_dist > 0.018 * main_span) or (sheet_like and min_dist > 0.018 * main_span) or far_debris or floating_phantom:
                drop_lut[cid] = True
        keep_lut = keep_lut & ~drop_lut
    except Exception:  # noqa: BLE001
        pass

    keep_mask = keep_lut[f_comp]
    if bool(keep_mask.all()):
        return vertices, faces
    kept_f_np = f_np[keep_mask]
    if kept_f_np.shape[0] < 4:
        return vertices, faces
    used_v, inverse = np.unique(kept_f_np.ravel(), return_inverse=True)
    used_v_t = torch.from_numpy(used_v).to(device=vertices.device, dtype=torch.long)
    new_v = vertices[used_v_t].contiguous()
    new_f = torch.from_numpy(np.ascontiguousarray(inverse.reshape(-1, 3), dtype=np.int64)).to(
        device=faces.device, dtype=faces.dtype
    )
    return new_v, new_f


def _heal_void_texels_3d_gpu(
    sampled: torch.Tensor,
    valid_pos: torch.Tensor,
    attr_volume: torch.Tensor,
    coords: torch.Tensor,
    attr_layout: Dict[str, Any],
    aabb: torch.Tensor,
    voxel_size: torch.Tensor,
) -> Tuple[torch.Tensor, int]:
    if coords.shape[0] == 0 or sampled.shape[0] == 0:
        return sampled, 0
    bc_slice = attr_layout["base_color"]
    if "alpha" in attr_layout:
        alpha_vals = sampled[:, attr_layout["alpha"]].reshape(-1)
    else:
        alpha_vals = torch.ones(sampled.shape[0], device=sampled.device, dtype=sampled.dtype)

    vox_rgb = attr_volume[:, bc_slice]
    vox_max = vox_rgb.max(dim=-1).values
    non_void_ratio = float((vox_max >= 0.035).float().mean().item())
    if non_void_ratio >= 0.85:
        donor_mask = vox_max >= 0.035
        sampled_max = sampled[:, bc_slice].max(dim=-1).values
        miss = (alpha_vals < 0.85) | (sampled_max < 0.035)
    else:
        donor_mask = torch.ones(coords.shape[0], device=coords.device, dtype=torch.bool)
        miss = alpha_vals < 0.85

    n_miss = int(miss.sum().item())
    if n_miss <= 0 or not bool(donor_mask.any()):
        return sampled, 0

    from scipy.spatial import cKDTree

    donor_indices_np = torch.nonzero(donor_mask, as_tuple=False).squeeze(1).detach().cpu().numpy()
    vox_world_t = (coords.float() + 0.5) * voxel_size.float() + aabb[0].float()
    donor_pts_np = vox_world_t[donor_mask].float().detach().cpu().numpy()
    miss_pts_np = valid_pos[miss].float().detach().cpu().numpy()
    k_nn = min(8, int(donor_pts_np.shape[0]))
    tree = cKDTree(donor_pts_np, balanced_tree=False, compact_nodes=False)
    dists_np, idx_np = tree.query(miss_pts_np, k=k_nn, workers=-1)
    if k_nn == 1:
        mapped_np = donor_indices_np[idx_np.reshape(-1)]
        mapped_t = torch.from_numpy(mapped_np).to(device=attr_volume.device, dtype=torch.long)
        fill_attrs = attr_volume[mapped_t]
    else:
        mapped_np = donor_indices_np[idx_np.reshape(-1)].reshape(miss_pts_np.shape[0], k_nn)
        mapped_t = torch.from_numpy(mapped_np).to(device=attr_volume.device, dtype=torch.long)
        out_d = torch.from_numpy(np.asarray(dists_np, dtype=np.float32)).to(device=attr_volume.device)
        w = 1.0 / torch.clamp(out_d, min=1e-5)
        w = (w / w.sum(dim=-1, keepdim=True)).to(dtype=sampled.dtype).unsqueeze(-1)
        fill_attrs = (attr_volume[mapped_t].to(sampled.dtype) * w).sum(dim=1)
    sampled = sampled.clone()
    sampled[miss] = fill_attrs.to(sampled.dtype)
    return sampled, n_miss


def _smoothstep_tensor(edge0: float, edge1: float, x: torch.Tensor) -> torch.Tensor:
    t = ((x - edge0) / max(1e-6, edge1 - edge0)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@torch.no_grad()
def _enhance_front_texture_gpu_raw(
    base_rgb_f32: torch.Tensor,
    uv_mask: torch.Tensor,
    out_vertices_glb: np.ndarray,
    out_normals_glb: np.ndarray,
    out_faces_np: np.ndarray,
    out_uvs_flipped_np: np.ndarray,
    hi_rgba: Optional[Image.Image],
    camera_params: Optional[Dict[str, float]],
    pullpush_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> Tuple[torch.Tensor, int]:
    if hi_rgba is None or not camera_params:
        return base_rgb_f32, 0
    import nvdiffrast.torch as dr
    from sprint3d.mesh.bake import raster_context

    proj_res = 2048
    rgba_im = hi_rgba.convert("RGBA").resize((proj_res, proj_res), Image.Resampling.LANCZOS)
    rgba_np = np.array(rgba_im, dtype=np.float32) / 255.0
    photo_rgb = torch.from_numpy(rgba_np[..., :3]).permute(2, 0, 1).unsqueeze(0).cuda()
    alpha_t = torch.from_numpy(rgba_np[..., 3]).unsqueeze(0).unsqueeze(0).cuda()

    eroded_a = alpha_t
    for _ in range(4):
        eroded_a = -F.max_pool2d(-eroded_a, kernel_size=3, stride=1, padding=1)

    verts = torch.from_numpy(np.ascontiguousarray(out_vertices_glb, dtype=np.float32)).cuda()
    nrms = torch.from_numpy(np.ascontiguousarray(out_normals_glb, dtype=np.float32)).cuda()
    faces = torch.from_numpy(np.ascontiguousarray(out_faces_np, dtype=np.int32)).cuda()
    uvs = torch.from_numpy(np.ascontiguousarray(out_uvs_flipped_np, dtype=np.float32)).cuda()

    # `bake_and_finalize` runs after `bake.py`'s `(x_vox, z_vox, -y_vox)` swap and BEFORE `export_glb`'s
    # `PRODUCT_EXPORT_ROTATION = [[-1,0,0],[0,0,-1],[0,-1,0]]` + `rotateGlbY180`, so in `verts` (`vertices_np`):
    # viewer_right (+x_vox) = +verts[:, 0], viewer_up (+y_vox) = -verts[:, 2], viewer_front (+z_vox) = +verts[:, 1]:
    mx, my, mz = verts[:, 0], -verts[:, 2], verts[:, 1]
    nx, ny, nz = nrms[:, 0], -nrms[:, 2], nrms[:, 1]

    cam_angle_x = float(camera_params["camera_angle_x"])
    cam_dist = float(camera_params["distance"])
    tan_half = math.tan(cam_angle_x / 2.0)

    depth = (cam_dist - mz).clamp(min=0.05)
    u_cam = 0.5 + mx / (2.0 * depth * tan_half)
    v_cam = 0.5 - my / (2.0 * depth * tan_half)

    near = max(0.05, cam_dist - 0.85)
    far = cam_dist + 0.85
    z_ndc = 2.0 * (depth - near) / (far - near) - 1.0
    cam_clip = (
        torch.stack([(u_cam * 2.0 - 1.0) * depth, (v_cam * 2.0 - 1.0) * depth, z_ndc * depth, depth], dim=-1)
        .unsqueeze(0)
        .contiguous()
    )

    ctx = raster_context()
    depth_attr = depth.unsqueeze(0).unsqueeze(-1).contiguous()
    cam_hit = torch.zeros((proj_res, proj_res), device=faces.device, dtype=torch.bool)
    zbuf = torch.full((proj_res, proj_res), 1e9, device=faces.device, dtype=torch.float32)
    for i in range(0, faces.shape[0], 100000):
        f_chunk = faces[i : i + 100000].contiguous()
        rc_cam, _ = dr.rasterize(ctx, cam_clip, f_chunk, [proj_res, proj_res])
        hc_cam = rc_cam[0, ..., 3] > 0
        zc_cam = dr.interpolate(depth_attr, rc_cam, f_chunk)[0][0, ..., 0]
        zbuf = torch.where(hc_cam & (zc_cam < zbuf), zc_cam, zbuf)
        cam_hit |= hc_cam
    zbuf = torch.where(cam_hit, zbuf, torch.zeros_like(zbuf))

    z_min_src = torch.where(cam_hit, zbuf, torch.full_like(zbuf, 1e9)).unsqueeze(0).unsqueeze(0)
    z_max_src = torch.where(cam_hit, zbuf, torch.full_like(zbuf, -1e9)).unsqueeze(0).unsqueeze(0)
    z_min = -F.max_pool2d(-z_min_src, kernel_size=5, stride=1, padding=2)
    z_max = F.max_pool2d(z_max_src, kernel_size=5, stride=1, padding=2)
    jump = torch.where(z_max > -1e8, (z_max - z_min).clamp(min=0.0), torch.zeros_like(z_min))
    smooth_edge_w = 1.0 - _smoothstep_tensor(0.035, 0.075, jump)
    for _ in range(2):
        smooth_edge_w = F.avg_pool2d(smooth_edge_w, kernel_size=3, stride=1, padding=1)

    tex_h, tex_w = int(base_rgb_f32.shape[0]), int(base_rgb_f32.shape[1])
    uv_u = uvs[:, 0:1]
    uv_v_row = 1.0 - uvs[:, 1:2]
    uv_clip = (
        torch.cat([uv_u * 2.0 - 1.0, uv_v_row * 2.0 - 1.0, torch.zeros_like(uv_u), torch.ones_like(uv_u)], dim=-1)
        .unsqueeze(0)
        .contiguous()
    )
    rast_uv = torch.zeros((1, tex_h, tex_w, 4), device="cuda", dtype=torch.float32)
    for i in range(0, faces.shape[0], 100000):
        rc, _ = dr.rasterize(ctx, uv_clip, faces[i : i + 100000], [tex_h, tex_w])
        mc = rc[..., 3:4] > 0
        rc[..., 3:4] += i
        rast_uv = torch.where(mc, rc, rast_uv)
    uv_mask_loc = rast_uv[0, ..., 3] > 0

    v_attrs = torch.stack([mx, my, mz, nx, ny, nz], dim=-1).unsqueeze(0).contiguous()
    valid = dr.interpolate(v_attrs, rast_uv, faces)[0][0][uv_mask_loc]
    pmx, pmy, pmz = valid[:, 0], valid[:, 1], valid[:, 2]
    p_nrm = F.normalize(valid[:, 3:6], dim=-1)
    ray_dir = F.normalize(torch.stack([-pmx, -pmy, cam_dist - pmz], dim=-1), dim=-1)
    cos_theta = (p_nrm * ray_dir).sum(dim=-1)

    cos_cut, ang_hi, max_proj_w = 0.38, 0.70, 0.95
    front_cand = cos_theta > cos_cut
    if int(front_cand.sum().item()) < 64:
        return base_rgb_f32, 0

    p_depth = (cam_dist - pmz[front_cand]).clamp(min=0.05)
    pu = 0.5 + pmx[front_cand] / (2.0 * p_depth * tan_half)
    pv = 0.5 - pmy[front_cand] / (2.0 * p_depth * tan_half)
    pu_photo, pv_photo = pu, pv
    photo_fg = alpha_t[0, 0] > 0.5
    if int(cam_hit.sum().item()) > 2000 and int(photo_fg.sum().item()) > 2000:
        my_idx, mx_idx = torch.where(cam_hit)
        py_idx, px_idx = torch.where(photo_fg)
        denom_res = float(proj_res - 1)
        u0_m, u1_m = float(mx_idx.min().item()) / denom_res, float(mx_idx.max().item()) / denom_res
        v0_m, v1_m = float(my_idx.min().item()) / denom_res, float(my_idx.max().item()) / denom_res
        u0_p, u1_p = float(px_idx.min().item()) / denom_res, float(px_idx.max().item()) / denom_res
        v0_p, v1_p = float(py_idx.min().item()) / denom_res, float(py_idx.max().item()) / denom_res
        sx = (u1_p - u0_p) / max(1e-4, u1_m - u0_m)
        sy = (v1_p - v0_p) / max(1e-4, v1_m - v0_m)
        cx_m, cy_m = 0.5 * (u0_m + u1_m), 0.5 * (v0_m + v1_m)
        cx_p, cy_p = 0.5 * (u0_p + u1_p), 0.5 * (v0_p + v1_p)
        if 0.92 <= sx <= 1.08 and 0.92 <= sy <= 1.08 and abs(cx_p - cx_m) <= 0.06 and abs(cy_p - cy_m) <= 0.06:
            pu_photo = (pu - cx_m) * sx + cx_p
            pv_photo = (pv - cy_m) * sy + cy_p

    grid_3d = torch.stack([pu * 2.0 - 1.0, pv * 2.0 - 1.0], dim=-1).view(1, -1, 1, 2)
    grid_photo = torch.stack([pu_photo * 2.0 - 1.0, pv_photo * 2.0 - 1.0], dim=-1).view(1, -1, 1, 2)
    packed_photo = torch.cat([photo_rgb, eroded_a], dim=1)
    sampled_photo = F.grid_sample(packed_photo, grid_photo, mode="bilinear", align_corners=False, padding_mode="border")[0, :, :, 0].T
    s_ew = F.grid_sample(smooth_edge_w, grid_3d, mode="bilinear", align_corners=False, padding_mode="border")[0, 0, :, 0]
    sampled_zmin = F.grid_sample(z_min, grid_3d, mode="nearest", align_corners=False, padding_mode="border")[0, 0, :, 0]

    s_rgb = sampled_photo[:, :3].clamp(0.0, 1.0)
    s_era = sampled_photo[:, 3]
    z_diff = p_depth - sampled_zmin
    s_ew = torch.where(z_diff <= 0.003, torch.maximum(s_ew, torch.full_like(s_ew, 0.85)), s_ew)
    w_vis = torch.where(z_diff > 0.011, torch.zeros_like(z_diff), 1.0 - _smoothstep_tensor(0.004, 0.011, z_diff))
    w_alpha = _smoothstep_tensor(0.45, 0.95, s_era)
    w_ang = _smoothstep_tensor(cos_cut, ang_hi, cos_theta[front_cand])
    in_bounds = (pu_photo > 0.002) & (pu_photo < 0.998) & (pv_photo > 0.002) & (pv_photo < 0.998)
    w = torch.where(in_bounds, w_ang * w_alpha * s_ew * w_vis * max_proj_w, torch.zeros_like(w_ang))

    base_rgb = base_rgb_f32.float().clamp(0.0, 1.0).clone()
    valid_base = base_rgb[uv_mask_loc]
    strong = w > 0.72
    if int(strong.sum().item()) > 500:
        mean_photo = s_rgb[strong].mean(dim=0)
        mean_base = valid_base[front_cand][strong].mean(dim=0).clamp(min=0.05)
        gain = (mean_photo / mean_base).clamp(0.80, 1.28)
        base_rgb = (base_rgb * gain).clamp(0.0, 1.0)
        valid_base = base_rgb[uv_mask_loc]

    cand_base = valid_base[front_cand]
    luma_photo = 0.299 * s_rgb[:, 0] + 0.587 * s_rgb[:, 1] + 0.114 * s_rgb[:, 2]
    luma_base = 0.299 * cand_base[:, 0] + 0.587 * cand_base[:, 1] + 0.114 * cand_base[:, 2]
    rim_bleed = _smoothstep_tensor(0.25, 0.45, luma_photo - luma_base) * (1.0 - _smoothstep_tensor(0.75, 0.96, s_era))
    w = w * (1.0 - rim_bleed)
    valid_base[front_cand] = cand_base * (1.0 - w.unsqueeze(-1)) + s_rgb * w.unsqueeze(-1)
    base_rgb[uv_mask_loc] = valid_base
    base_rgb = pullpush_fn(base_rgb, uv_mask_loc)
    return base_rgb.to(base_rgb_f32.dtype), int((w > 0.05).sum().item())


# --------------------------------------------------------------------------------------------------------------------
# 2-phase 32 GB GPU VRAM schedule + OOM self-healing + HQ geometry/texture patches
# --------------------------------------------------------------------------------------------------------------------
_SHAPE_FLOW_MODELS = ("shape_slat_flow_model_512", "shape_slat_flow_model_1024")
_SHAPE_CONDS = ("image_cond_model_shape_512", "image_cond_model_shape_1024")
_TEX_MODELS = ("tex_slat_flow_model_1024", "tex_slat_decoder")
_TEX_CONDS = ("image_cond_model_tex_1024",)


def _should_offload() -> bool:
    if OFFLOAD_MODE == "0" or not torch.cuda.is_available():
        return False
    if OFFLOAD_MODE == "always":
        return True
    return torch.cuda.get_device_properties(0).total_memory < 60 * 1024**3


def _move_modules(pipe: Any, model_keys: Tuple[str, ...], cond_keys: Tuple[str, ...], device: str) -> None:
    target_type = "cuda" if str(device).startswith("cuda") else "cpu"
    for k in model_keys:
        m = pipe.models.get(k)
        if m is not None and not all(p.device.type == target_type for p in m.parameters()):
            m.to(device)
    for k in cond_keys:
        m = getattr(pipe, k, None)
        if m is not None and not all(p.device.type == target_type for p in m.parameters()):
            m.to(device)


_PERMANENT_CUDA_MODELS = (
    "sparse_structure_decoder",
    "shape_slat_decoder",
    "tex_slat_flow_model_1024",
    "tex_slat_decoder",
)
_ALL_COND_ATTRS = (
    "image_cond_model_ss",
    "image_cond_model_shape_512",
    "image_cond_model_shape_1024",
    "image_cond_model_tex_1024",
)


def _restore_for_shape_stage(s3d_model: Any) -> None:
    """1-active-shape-flow 32 GB GDDR7 / 22 GB RAM layout:
    Permanently keeps decoders + tex_1024 + shared DinoV3 on CUDA (~8.3 GiB), puts ONLY active ss_flow (~6.2 GiB)
    on CUDA (~14.5 GiB total GPU -> >11 GiB free GDDR7 headroom, zero WDDM PCIe spillover), and keeps inactive
    shape_512 + shape_1024 on CPU (~13.0 GiB -> >7 GiB free WSL2 RAM, zero swap)."""
    if not torch.cuda.is_available():
        return
    pipe = s3d_model.pipe
    for attempt in range(3):
        try:
            if not _should_offload():
                _move_modules(
                    pipe,
                    _PERMANENT_CUDA_MODELS + ("sparse_structure_flow_model", "shape_slat_flow_model_512", "shape_slat_flow_model_1024"),
                    _ALL_COND_ATTRS,
                    "cuda",
                )
            else:
                _move_modules(pipe, _PERMANENT_CUDA_MODELS + ("sparse_structure_flow_model",), _ALL_COND_ATTRS, "cuda")
                _move_modules(pipe, ("shape_slat_flow_model_512", "shape_slat_flow_model_1024"), (), "cpu")
            if getattr(s3d_model, "moge", None) is not None:
                s3d_model.moge.to("cuda")
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            return
        except Exception as exc:  # noqa: BLE001
            print(f"[sprint3d] GPU shape-stage restore retry {attempt + 1}/3: {exc}", flush=True)
            time.sleep(0.8)


def _install_hq_patches() -> None:
    global _PATCHES_INSTALLED
    if _PATCHES_INSTALLED:
        return

    from sprint3d.mesh import bake as s3d_bake
    from sprint3d.mesh import uv_atlas as s3d_uv_atlas
    from sprint3d.mesh.remesh import remesh
    from sprint3d.mesh.simplify import simplify
    from sprint3d.pipeline import Sprint3D
    from sprint3d.runtime import streams as s3d_streams
    from sprint3d.stages import shape as s3d_shape
    from sprint3d.stages import structure as s3d_structure
    from sprint3d.students import load as s3d_student_load

    # 0a. Single-thread, default-stream UV phase for GPU `uv_atlas` (prevents concurrent nvdiffrast / CUDA races
    # on WSL2 /dev/dxg), while allowing pure-CPU `xatlas` (`tiled_path.uv_phase`, `gpu_chart_segmentation=False`)
    # to run concurrently on a background thread during `tex_condition + tex_rollout + tex_decode` (zero CUDA/VRAM).
    class _DoneThread:
        def join(self, timeout=None) -> None:
            return None

    _orig_run_in_thread = s3d_streams.run_in_thread

    def _sync_run_in_thread(fn: Callable[[], Any], name: str):
        if name == "uv_phase" and _get_req_opts().get("_cpu_uv_overlap", False):
            return _orig_run_in_thread(fn, name)

        import traceback as _tb

        holder: Dict[str, Any] = {}
        started = time.perf_counter()
        try:
            with torch.no_grad():
                holder["value"] = fn()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
        except BaseException as err:  # noqa: BLE001
            holder["error"] = err
            holder["traceback"] = _tb.format_exc()
        finally:
            holder["wall_s"] = round(time.perf_counter() - started, 6)
        return _DoneThread(), holder

    _orig_uv_phase = s3d_uv_atlas.uv_phase

    def _default_stream_uv_phase(*args, **kwargs):
        kwargs["use_stream"] = False
        return _orig_uv_phase(*args, **kwargs)

    s3d_streams.run_in_thread = _sync_run_in_thread
    s3d_uv_atlas.uv_phase = _default_stream_uv_phase

    # 0. Keep texture_student LoRA unfolded (`FOLD_NONE`) so `use_teacher_texture=True` can toggle `LoRALinear.enabled`!
    _orig_spec_from_manifest = s3d_student_load.spec_from_manifest

    def _unfolded_spec_from_manifest(name: str, entry, key: Optional[str] = None):
        spec = _orig_spec_from_manifest(name, entry, key=key)
        spec.fold = s3d_student_load.FOLD_NONE
        return spec

    s3d_student_load.spec_from_manifest = _unfolded_spec_from_manifest

    # 0b. Streaming 1-checkpoint-at-a-time 32GB-safe pipeline loader:
    # Moves each shape checkpoint directly to CUDA (keeping _TEX_MODELS on CPU when _should_offload()),
    # cutting peak boot CPU RAM from ~31.7 GiB -> ~8.5 GiB (zero WSL2 swap) and peak boot VRAM from ~31 GiB -> ~23.2 GiB.
    try:
        _prev_fg_cache = os.environ.get("FLEX_GEMM_AUTOTUNE_CACHE_PATH")
        _prev_alloc_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
        import inference as _pixal_inf
        from pixal3d import models as _pixal_models
        from pixal3d.pipelines.base import Pipeline as _PixalBasePipeline
        from transformers import DINOv3ViTModel as _HF_DINOv3ViTModel

        if _prev_alloc_conf:
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = _prev_alloc_conf

        if _prev_fg_cache:
            os.environ["FLEX_GEMM_AUTOTUNE_CACHE_PATH"] = _prev_fg_cache
        os.environ["FLEX_GEMM_AUTOTUNER_VERBOSE"] = "0"

        # Share ONE frozen DINOv3ViTModel (~1.21 GiB) across all 4 extractors instead of 4 identical copies (saves 3.64 GiB + 45s boot)!
        _dinov3_cache: Dict[str, Any] = {}
        _orig_dinov3_from_pretrained = _HF_DINOv3ViTModel.from_pretrained

        def _shared_dinov3_from_pretrained(pretrained_model_name_or_path, *d_args, **d_kwargs):
            global _SHARED_DINO_REF
            key = str(pretrained_model_name_or_path)
            hit = _dinov3_cache.get(key)
            if hit is not None:
                _SHARED_DINO_REF = hit
                return hit
            if _SHARED_DINO_REF is not None:
                _dinov3_cache[key] = _SHARED_DINO_REF
                return _SHARED_DINO_REF
            m = _orig_dinov3_from_pretrained(pretrained_model_name_or_path, *d_args, **d_kwargs)
            m.eval()
            m.requires_grad_(False)
            if torch.cuda.is_available():
                m.to("cuda")
            _dinov3_cache[key] = m
            _SHARED_DINO_REF = m
            return m

        _HF_DINOv3ViTModel.from_pretrained = _shared_dinov3_from_pretrained

        _orig_base_from_pretrained = _PixalBasePipeline.from_pretrained.__func__
        _orig_inf_init_pipeline = _pixal_inf.init_pipeline

        @classmethod
        def _streaming_base_from_pretrained(cls, path: str, config_file: str = "pipeline.json"):
            if not _should_offload():
                return _orig_base_from_pretrained(cls, path, config_file=config_file)
            cfg_p = f"{path}/{config_file}"
            if not os.path.exists(cfg_p):
                return _orig_base_from_pretrained(cls, path, config_file=config_file)
            with open(cfg_p, "r", encoding="utf-8") as fh:
                p_args = json.load(fh)["args"]
            loaded_models = {}
            init_cuda_set = set(_PERMANENT_CUDA_MODELS) | {"sparse_structure_flow_model"}
            for mk, mv in p_args["models"].items():
                if mk == "tex_slat_flow_model_512":
                    continue
                if hasattr(cls, "model_names_to_load") and mk not in cls.model_names_to_load:
                    continue
                try:
                    mod = _pixal_models.from_pretrained(f"{path}/{mv}")
                except Exception:
                    mod = _pixal_models.from_pretrained(mv)
                mod.eval()
                mod.to("cuda" if mk in init_cuda_set else "cpu")
                loaded_models[mk] = mod
                gc.collect()
            inst = cls(loaded_models)
            inst._pretrained_args = p_args
            return inst

        def _streaming_init_pipeline(model_path=_pixal_inf.MODEL_PATH, device="cuda", low_vram=False):
            global _SHARED_NAF_REF
            if low_vram or not _should_offload() or not str(device).startswith("cuda"):
                return _orig_inf_init_pipeline(model_path=model_path, device=device, low_vram=low_vram)
            print(f"[Pipeline] Streaming 1-active-flow load from {model_path}...", flush=True)
            pipeline = _pixal_inf.Pixal3DImageTo3DPipeline.from_pretrained(model_path)
            pipeline.low_vram = False
            pipeline._device = torch.device("cuda")
            shared_naf = _SHARED_NAF_REF
            for cond_key, attr_name in (
                ("ss", "image_cond_model_ss"),
                ("shape_512", "image_cond_model_shape_512"),
                ("shape_1024", "image_cond_model_shape_1024"),
                ("tex_1024", "image_cond_model_tex_1024"),
            ):
                cm = _pixal_inf.build_image_cond_model(_pixal_inf.IMAGE_COND_CONFIGS[cond_key])
                cm.to("cuda")
                if getattr(cm, "use_naf_upsample", False):
                    if shared_naf is None:
                        cm._load_naf()
                        shared_naf = cm.naf_model
                        _SHARED_NAF_REF = shared_naf
                    else:
                        cm.naf_model = shared_naf
                setattr(pipeline, attr_name, cm)
                gc.collect()
            torch.cuda.empty_cache()
            print("[Pipeline] Streaming 1-active-flow load done (shared DINOv3+NAF, ~14.5 GiB GPU / ~13 GiB CPU).", flush=True)
            return pipeline

        from sprint3d.stages import conditioning as _s3d_cond

        def _device_agnostic_state_dicts_equal(m1, m2) -> bool:
            s1, s2 = m1.state_dict(), m2.state_dict()
            if list(s1.keys()) != list(s2.keys()):
                return False
            return all(
                s1[k].shape == s2[k].shape
                and s1[k].dtype == s2[k].dtype
                and torch.equal(s1[k], s2[k] if s2[k].device == s1[k].device else s2[k].to(s1[k].device))
                for k in s1
            )

        _s3d_cond._state_dicts_equal = _device_agnostic_state_dicts_equal
        _PixalBasePipeline.from_pretrained = _streaming_base_from_pretrained
        _pixal_inf.init_pipeline = _streaming_init_pipeline

        # 0c. Zero-retention FlowEulerSampler + post-tex-decode `subs` pyramid release + O(K) sparse back-projection:
        # Stock FlowEulerSampler appends every diffusion step's SparseTensor (plus its FlexGEMM `_spatial_cache`!) to
        # `ret.pred_x_t` and `ret.pred_x_0` (24-28 SparseTensors retained in VRAM!). Releasing per-step history and
        # clearing `subs` immediately after `decode_tex_slat` saves ~6-8 GiB of peak GPU VRAM.
        from easydict import EasyDict as _edict
        from pixal3d.modules.sparse import SparseTensor as _PixalSparseTensor
        from pixal3d.pipelines.pixal3d_image_to_3d import Pixal3DImageTo3DPipeline as _PixalSinglePipe
        from pixal3d.pipelines.samplers.flow_euler import FlowEulerSampler as _FlowEulerSampler
        from tqdm import tqdm as _tqdm

        @torch.no_grad()
        def _lean_flow_euler_sample(
            self_sampler,
            model,
            noise,
            cond: Optional[Any] = None,
            steps: int = 50,
            rescale_t: float = 1.0,
            verbose: bool = False,
            tqdm_desc: str = "Sampling",
            **s_kwargs,
        ):
            sample = noise
            t_seq = np.linspace(1, 0, steps + 1)
            t_seq = (rescale_t * t_seq / (1 + (rescale_t - 1) * t_seq)).tolist()
            t_pairs = [(t_seq[i], t_seq[i + 1]) for i in range(steps)]
            for t_cur, t_prev in _tqdm(t_pairs, desc=tqdm_desc, disable=not verbose):
                out = self_sampler.sample_once(model, sample, t_cur, t_prev, cond, **s_kwargs)
                next_sample = out.pred_x_prev
                if hasattr(out, "pred_x_0") and out.pred_x_0 is not next_sample and hasattr(out.pred_x_0, "clear_spatial_cache"):
                    out.pred_x_0.clear_spatial_cache()
                del out
                sample = next_sample
            return _edict({"samples": sample, "pred_x_t": [], "pred_x_0": []})

        _FlowEulerSampler.sample = _lean_flow_euler_sample

        _orig_decode_tex_slat = _PixalSinglePipe.decode_tex_slat

        @torch.no_grad()
        def _lean_decode_tex_slat(self_pipe, tex_slat, subs):
            tex_voxels = _orig_decode_tex_slat(self_pipe, tex_slat, subs)
            if isinstance(subs, list):
                for _sub in subs:
                    if hasattr(_sub, "clear_spatial_cache"):
                        _sub.clear_spatial_cache()
                subs.clear()
            if hasattr(tex_slat, "clear_spatial_cache"):
                tex_slat.clear_spatial_cache()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return tex_voxels

        _PixalSinglePipe.decode_tex_slat = _lean_decode_tex_slat

        @torch.no_grad()
        def _fast_single_get_proj_cond_shape(
            self_pipe,
            image_cond_model,
            image_list,
            coords: torch.Tensor,
            camera_angle_x: float = 0.8575560450553894,
            distance: float = 2.0,
            mesh_scale: float = 1.0,
            grid_resolution_override: Optional[int] = None,
        ) -> dict:
            dev = self_pipe.device
            grid_res = int(grid_resolution_override) if grid_resolution_override is not None else int(image_cond_model.grid_resolution)
            denom = float(max(1, grid_res - 1))
            fx = -1.0 + 2.0 * coords[:, 1].to(device=dev, dtype=torch.float32) / denom
            fy = -1.0 + 2.0 * coords[:, 2].to(device=dev, dtype=torch.float32) / denom
            fz = -1.0 + 2.0 * coords[:, 3].to(device=dev, dtype=torch.float32) / denom
            sparse_pts = torch.stack((fx, -fz, fy), dim=-1)
            orig_pts = image_cond_model.proj_grid._buffers["grid_points"]
            image_cond_model.proj_grid._buffers["grid_points"] = sparse_pts
            try:
                cam_angle = torch.tensor([camera_angle_x], device=dev, dtype=torch.float32)
                dist_tensor = torch.tensor([distance], device=dev, dtype=torch.float32)
                scale_tensor = torch.tensor([mesh_scale], device=dev, dtype=torch.float32)
                z_global, z_proj = image_cond_model(
                    image_list, camera_angle_x=cam_angle, distance=dist_tensor, mesh_scale=scale_tensor
                )
            finally:
                image_cond_model.proj_grid._buffers["grid_points"] = orig_pts
            z_proj_sparse = z_proj.reshape(coords.shape[0], -1)
            z_proj_st = _PixalSparseTensor(feats=z_proj_sparse, coords=coords)
            return {
                "cond": {"global": z_global, "proj": z_proj_st},
                "neg_cond": {
                    "global": torch.zeros_like(z_global),
                    "proj": _PixalSparseTensor(feats=torch.zeros_like(z_proj_sparse), coords=coords),
                },
            }

        _PixalSinglePipe.get_proj_cond_shape = _fast_single_get_proj_cond_shape

        try:
            from pixal3d.pipelines.pixal3d_mv_image_to_3d import Pixal3DMVImageTo3DPipeline as _PixalMVPipe

            @torch.no_grad()
            def _fast_mv_get_proj_cond_shape(
                self_pipe,
                image_cond_model,
                image_any,
                coords: torch.Tensor,
                camera_angle_x=None,
                distance=None,
                mesh_scale=1.0,
                grid_resolution_override: Optional[int] = None,
            ) -> dict:
                views = self_pipe._views_of(image_any)
                dev = self_pipe.device
                grid_res = int(grid_resolution_override) if grid_resolution_override is not None else int(image_cond_model.grid_resolution)
                denom = float(max(1, grid_res - 1))
                fx = -1.0 + 2.0 * coords[:, 1].to(device=dev, dtype=torch.float32) / denom
                fy = -1.0 + 2.0 * coords[:, 2].to(device=dev, dtype=torch.float32) / denom
                fz = -1.0 + 2.0 * coords[:, 3].to(device=dev, dtype=torch.float32) / denom
                sparse_pts = torch.stack((fx, -fz, fy), dim=-1)
                orig_pts = image_cond_model.proj_grid._buffers["grid_points"]
                image_cond_model.proj_grid._buffers["grid_points"] = sparse_pts
                try:
                    z_global, z_proj = self_pipe._run_extractor(
                        image_cond_model, views, camera_angle_x, distance, mesh_scale
                    )
                finally:
                    image_cond_model.proj_grid._buffers["grid_points"] = orig_pts
                z_proj_sparse = z_proj.reshape(coords.shape[0], -1)
                z_proj_st = _PixalSparseTensor(feats=z_proj_sparse, coords=coords)
                return {
                    "cond": {"global": z_global, "proj": z_proj_st},
                    "neg_cond": {
                        "global": torch.zeros_like(z_global),
                        "proj": _PixalSparseTensor(feats=torch.zeros_like(z_proj_sparse), coords=coords),
                    },
                }

            _orig_mv_image_for = _PixalMVPipe._image_for

            def _geom_safe_mv_image_for(views: dict, image_cond_model: Any) -> torch.Tensor:
                if not getattr(image_cond_model, "_is_tex_extractor", False) and "geom_images" in views:
                    sz = image_cond_model.image_size
                    if sz in views["geom_images"]:
                        return views["geom_images"][sz]
                return _orig_mv_image_for(views, image_cond_model)

            _PixalMVPipe.get_proj_cond_shape = _fast_mv_get_proj_cond_shape
            _PixalMVPipe._image_for = staticmethod(_geom_safe_mv_image_for)
        except Exception as _mv_patch_exc:  # noqa: BLE001
            print(f"[sprint3d] Notice: MV sparse proj patch skipped: {_mv_patch_exc}", flush=True)
    except Exception as _stream_exc:  # noqa: BLE001
        print(f"[sprint3d] Notice: streaming loader hook skipped: {_stream_exc}", flush=True)

    # 1. Stage-1 64^3 3-axis pinhole cleanup before max_pool3d -> 32^3
    _orig_decode_support = s3d_structure.decode_support

    @torch.no_grad()
    def _hq_decode_support(decoder, z_dense: torch.Tensor, device, ss_resolution: int = s3d_structure.SUPPORT_RESOLUTION) -> torch.Tensor:
        opts = _get_req_opts()
        if not opts.get("stage1_cleanup", True):
            return _orig_decode_support(decoder, z_dense, device, ss_resolution=ss_resolution)
        decoder = decoder.to(device)
        decoder.requires_grad_(False)
        decoder.eval()
        logits = decoder(z_dense.to(device))
        if not bool(torch.isfinite(logits).all().item()):
            raise RuntimeError("sparse-structure decoder output contains NaN or Inf")
        decoded = logits > 0
        try:
            arr = decoded[:, 0].detach().cpu().numpy().astype(bool)
            delta_total = 0
            for b in range(arr.shape[0]):
                cleaned_b, d_vox = _clean_occupancy_grid_3d(arr[b], max_hole_area=9, min_component_voxels=8)
                sil_delta = 0
                if b == 0 and opts.get("silhouette_rgba") is not None and opts.get("silhouette_camera_params") is not None:
                    cleaned_b, sil_delta = _enforce_stage1_silhouette_solid(
                        cleaned_b,
                        np.array(opts["silhouette_rgba"])[:, :, 3],
                        opts["silhouette_camera_params"],
                    )
                arr[b] = cleaned_b
                delta_total += d_vox + sil_delta
            decoded = torch.from_numpy(arr[:, None]).to(device=decoded.device, dtype=torch.bool)
            opts.setdefault("hq_diagnostics", {})["stage1_voxel_delta"] = delta_total
        except Exception as exc:  # noqa: BLE001
            print(f"[sprint3d] Stage-1 sparse cleanup notice: {exc}", flush=True)
        res = int(decoded.shape[2])
        if ss_resolution != res:
            ratio = res // ss_resolution
            decoded = F.max_pool3d(decoded.float(), kernel_size=ratio, stride=ratio, padding=0) > 0.5
        coords = torch.argwhere(decoded)[:, [0, 2, 3, 4]].int()
        if int(coords.shape[0]) > 0:
            ss_n = int(coords.shape[0])
            bbox_vol = max(1, int((coords[:, 1:].max(0).values - coords[:, 1:].min(0).values + 1).prod().item()))
            fill_ratio = ss_n / float(bbox_vol)
            diag = opts.setdefault("hq_diagnostics", {})
            diag["ss_fill_ratio"] = round(fill_ratio, 4)
            if not opts.get("explicit_max_tokens", False) and not opts.get("is_mv", False) and ss_n >= 4600 and fill_ratio >= 0.24:
                opts["adaptive_hr_max_tokens"] = 49_152
                diag["adaptive_hr_cap"] = 49_152
            else:
                opts["adaptive_hr_max_tokens"] = None
        return coords.to(device=device, dtype=torch.int32)

    s3d_structure.decode_support = _hq_decode_support

    _orig_select_fine_support = s3d_shape.select_fine_support

    def _hq_select_fine_support(upsampled_coords, requested_resolution: int = 1536, max_num_tokens: int = 49_152):
        cap_override = _get_req_opts().get("adaptive_hr_max_tokens")
        eff_max = min(int(max_num_tokens), int(cap_override)) if cap_override is not None else int(max_num_tokens)
        return _orig_select_fine_support(
            upsampled_coords,
            requested_resolution=requested_resolution,
            max_num_tokens=eff_max,
        )

    s3d_shape.select_fine_support = _hq_select_fine_support

    # 2. Dual conditioning + 2-phase 32 GB VRAM schedule
    _orig_prepare_image = Sprint3D._prepare_image
    _orig_shape = Sprint3D._shape
    _orig_decode = Sprint3D._decode

    from sprint3d.stages import texture as s3d_texture

    # Fix stock `texture_kv_reuse._memo_manual_cast` 21 GiB VRAM leak (which cached intermediate `x_t` activations by
    # `id(tensor)` across every layer/step). `texture_projection_reuse`'s pre-hook already memoizes `cond`/`neg_cond`
    # `manual_cast` safely without touching `x_t`, enabling 100% bit-identical KV + projection + seqlen + broadcast
    # caching across ALL 4 flow models (`SS`, `Shape 512`, `Shape 1024/1536`, and `Tex 1024`) with zero VRAM growth!
    @contextlib.contextmanager
    def _leak_free_noop_manual_cast(owner_module, cache):
        yield

    s3d_texture._memo_manual_cast = _leak_free_noop_manual_cast

    @contextlib.contextmanager
    def _sparse_flow_kv_scope(flow_model, coords: Optional[torch.Tensor]):
        if coords is None or flow_model is None:
            yield
            return
        with contextlib.ExitStack() as stack:
            try:
                dummy_slat = s3d_shape._sparse(
                    torch.empty((1, 32), device=coords.device, dtype=torch.float32),
                    coords[:1],
                )
                t_targets = s3d_texture._Targets(flow_model, dummy_slat)
                kv_c = s3d_texture._KVCache()
                stack.enter_context(s3d_texture._cache_seqlens(t_targets, kv_c))
                stack.enter_context(s3d_texture._broadcast_views(t_targets))
            except Exception:  # noqa: BLE001
                pass
            try:
                # 960 MB cap caches all 30 blocks' `to_kv(global)` + `cond`/`neg_cond` bf16 cast memo for 1-view and 4-view MV
                # while avoiding multi-GB `proj_linear` caches so peak VRAM stays ~16 GiB across all 49k-57k token counts!
                stack.enter_context(s3d_texture.texture_projection_reuse(flow_model, max_bytes=960 * 1024**2))
            except Exception:  # noqa: BLE001
                pass
            yield

    global _SPARSE_FLOW_KV_SCOPE_FN
    _SPARSE_FLOW_KV_SCOPE_FN = _sparse_flow_kv_scope

    def _hq_prepare_image(self, image_path, object_id: str, work_dir, timer):
        tex_image, camera = _orig_prepare_image(self, image_path, object_id, work_dir, timer)
        opts = _get_req_opts()
        opts["camera_params"] = {k: float(v) for k, v in camera.items()}
        if opts.get("silhouette_rgba") is not None and opts.get("silhouette_camera_params") is None:
            opts["silhouette_camera_params"] = opts["camera_params"]
        if opts.get("geom_raw_rgba") is not None:
            opts["geom_prepared_image"] = self.pipe.preprocess_image(opts["geom_raw_rgba"])
        else:
            opts["geom_prepared_image"] = None
        if _should_offload() and getattr(self, "moge", None) is not None:
            self.moge.to("cpu")
            torch.cuda.empty_cache()
        return tex_image, camera

    _orig_ss_teacher_rollout = s3d_structure.teacher_rollout
    _orig_coarse_student = s3d_shape.coarse_student
    _orig_coarse_teacher = s3d_shape.coarse_teacher
    _orig_fine_student = s3d_shape.fine_student
    _orig_fine_teacher = s3d_shape.fine_teacher

    def _activate_only_shape_flow(active_key: str) -> None:
        if not _should_offload():
            return
        pipe_ref = _get_req_opts().get("_pipe_ref")
        if pipe_ref is None:
            return
        all_shape_keys = ("sparse_structure_flow_model", "shape_slat_flow_model_512", "shape_slat_flow_model_1024")
        inactive = tuple(k for k in all_shape_keys if k != active_key)
        # Move inactive flows to CPU FIRST (dropping GPU to ~8.5 GiB), free cached blocks, then load active_key (~13.7 GiB)!
        _move_modules(pipe_ref, inactive, (), "cpu")
        gc.collect()
        torch.cuda.empty_cache()
        _move_modules(pipe_ref, (active_key,), (), "cuda")

    @torch.no_grad()
    def _hq_ss_teacher_rollout(pipe, *s_args, **s_kwargs):
        ss_flow = pipe.models.get("sparse_structure_flow_model")
        ctx = s3d_texture.texture_projection_reuse(ss_flow) if ss_flow is not None else contextlib.nullcontext()
        with ctx:
            return _orig_ss_teacher_rollout(pipe, *s_args, **s_kwargs)

    @torch.no_grad()
    def _hq_coarse_student(model, *c_args, **c_kwargs):
        _activate_only_shape_flow("shape_slat_flow_model_512")
        return _orig_coarse_student(model, *c_args, **c_kwargs)

    @torch.no_grad()
    def _hq_coarse_teacher(pipe, cond, coords, *c_args, **c_kwargs):
        _activate_only_shape_flow("shape_slat_flow_model_512")
        with _sparse_flow_kv_scope(pipe.models.get("shape_slat_flow_model_512"), coords):
            return _orig_coarse_teacher(pipe, cond, coords, *c_args, **c_kwargs)

    @torch.no_grad()
    def _hq_fine_student(model, *f_args, **f_kwargs):
        _activate_only_shape_flow("shape_slat_flow_model_1024")
        return _orig_fine_student(model, *f_args, **f_kwargs)

    @torch.no_grad()
    def _hq_fine_teacher(pipe, cond_full, coords, initial_noise, steps: int, rescale_t: float, guidance: bool = True) -> torch.Tensor:
        _activate_only_shape_flow("shape_slat_flow_model_1024")
        with _sparse_flow_kv_scope(pipe.models.get("shape_slat_flow_model_1024"), coords):
            return _orig_fine_teacher(pipe, cond_full, coords, initial_noise, steps, rescale_t, guidance=guidance)

    s3d_structure.teacher_rollout = _hq_ss_teacher_rollout
    s3d_shape.coarse_student = _hq_coarse_student
    s3d_shape.coarse_teacher = _hq_coarse_teacher
    s3d_shape.fine_student = _hq_fine_student
    s3d_shape.fine_teacher = _hq_fine_teacher

    def _hq_shape(self, image, camera, object_id: str, seed: int, cond, timer, executor, stats):
        opts = _get_req_opts()
        opts["_pipe_ref"] = self.pipe
        geom_img = opts.get("geom_prepared_image")
        try:
            return _orig_shape(self, geom_img if geom_img is not None else image, camera, object_id, seed, cond, timer, executor, stats)
        finally:
            opts.pop("_pipe_ref", None)

    def _hq_decode_untextured(self, shape_slat, resolution: int, timer, executor, stats):
        import trimesh
        import trimesh.visual
        from sprint3d.mesh.bvh import bvh_class
        from sprint3d.mesh.remesh import remesh_divisor
        from sprint3d.mesh.simplify import mesh_module

        opts = _get_req_opts()
        lv, s = self.levers, self.config.sampling
        pipe = self.pipe
        export = self.config.export
        divisor = remesh_divisor(
            int(shape_slat.coords.shape[0]),
            resolution,
            s.remesh_density_threshold,
            adaptive=lv.adaptive_remesh,
        )
        stats["remesh_divisor"] = divisor
        stats["mesh_path"] = "untextured_solid"
        stats["mesh_schedule"] = "skip_texture"
        prep_timings: Dict[str, Any] = {}
        mesh_mod = mesh_module(lv.fast_gpu_simplify)
        bvh_cls = bvh_class(lv.gpu_bvh_build)

        meshes, subs = timer.timed("shape_decode_s", lambda: pipe.decode_shape_slat(shape_slat, resolution))
        if isinstance(subs, list):
            for _sub in subs:
                if hasattr(_sub, "clear_spatial_cache"):
                    _sub.clear_spatial_cache()
            subs.clear()
        del subs
        if hasattr(shape_slat, "clear_spatial_cache"):
            shape_slat.clear_spatial_cache()
        executor.empty_cache()

        if len(meshes) != 1:
            raise RuntimeError(f"expected one decoded mesh, got {len(meshes)}")
        source_mesh = meshes[0]
        timer.timed("shape_fill_holes_s", source_mesh.fill_holes)
        stats["source_vertices"] = int(source_mesh.vertices.shape[0])
        stats["source_faces"] = int(source_mesh.faces.shape[0])
        span_started = time.perf_counter()

        def _gpu_untextured():
            aabb = torch.tensor(np.array(s3d_bake.AABB), dtype=torch.float32, device="cuda")
            grid = torch.tensor(np.array([resolution] * 3), dtype=torch.int32, device="cuda")

            started = time.perf_counter()
            v_in = source_mesh.vertices.cuda().float().contiguous()
            f_in = source_mesh.faces.cuda().int().contiguous()
            mesh = mesh_mod.CuMesh()
            mesh.init(v_in, f_in)
            if hasattr(mesh, "remove_small_connected_components"):
                try:
                    mesh.remove_small_connected_components(2e-3)
                except Exception:  # noqa: BLE001
                    pass
            try:
                mesh.fill_holes(max_hole_perimeter=4e-2)
            except Exception:  # noqa: BLE001
                torch.cuda.empty_cache()
            orig_vertices, orig_faces = mesh.read()
            prep_timings["fill_holes_s"] = round(time.perf_counter() - started, 3)

            remesh_vertices, remesh_faces = orig_vertices, orig_faces
            if opts.get("silhouette_rgba") is not None and opts.get("silhouette_camera_params") is not None:
                try:
                    remesh_vertices, remesh_faces, sealed_px = _seal_residual_interior_backplate_gpu(
                        orig_vertices, orig_faces, opts["silhouette_rgba"], opts["silhouette_camera_params"]
                    )
                    if sealed_px > 0:
                        opts.setdefault("hq_diagnostics", {})["sealed_backplate_px"] = sealed_px
                except Exception as weld_exc:  # noqa: BLE001
                    print(f"[sprint3d] Notice: untextured backplate sealer skipped: {weld_exc}", flush=True)

            started = time.perf_counter()
            center = aabb.mean(dim=0)
            scale_extent = float((aabb[1] - aabb[0]).max().item())
            full_res = int(grid.max().item())
            remesh_stats: Dict[str, Any] = {}
            solid_ok = False
            if opts.get("solid_remesh", True):
                try:
                    import cellocut_remesh

                    dc_max_res = int(opts.get("dc_max_res", 1024))
                    dc_res = min(full_res, dc_max_res)
                    dc_band = max(float(opts.get("remesh_band", 0.50)), 0.45)
                    dc_fill = max(0.25, float(opts.get("remesh_fill", 3.5)))
                    eff_proj = max(0.0, min(float(opts.get("remesh_project", 0.72)), 0.92))
                    rs_scale = (dc_res + 3.0 * dc_band) / dc_res * scale_extent
                    try:
                        solid_v, solid_f, _ = cellocut_remesh.remesh_narrow_band_dc(
                            remesh_vertices,
                            remesh_faces.long(),
                            resolution=dc_res,
                            band=dc_band,
                            project_back=eff_proj,
                            qef=False,
                            sign_mode="solid",
                            fill=dc_fill,
                            smooth_iters=2,
                            smooth_lambda=0.38,
                            smooth_mu=-0.40,
                            drop_small_components=0.001,
                            drop_inverted_components=True,
                            drop_enclosed_components=True,
                            center=center,
                            scale=rs_scale,
                        )
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        dc_res = min(full_res, 640)
                        dc_band = 1.0
                        rs_scale = (dc_res + 3.0 * dc_band) / dc_res * scale_extent
                        solid_v, solid_f, _ = cellocut_remesh.remesh_narrow_band_dc(
                            remesh_vertices,
                            remesh_faces.long(),
                            resolution=dc_res,
                            band=dc_band,
                            project_back=eff_proj,
                            qef=False,
                            sign_mode="solid",
                            fill=dc_fill,
                            smooth_iters=2,
                            smooth_lambda=0.38,
                            smooth_mu=-0.40,
                            drop_small_components=0.001,
                            drop_inverted_components=True,
                            drop_enclosed_components=True,
                            center=center,
                            scale=rs_scale,
                        )
                    if solid_v.shape[0] > 100 and solid_f.shape[0] > 100:
                        try:
                            solid_v, solid_f = _filter_solid_mesh_components(solid_v, solid_f)
                        except Exception:  # noqa: BLE001
                            pass
                        mesh.init(solid_v.cuda().float().contiguous(), solid_f.cuda().int().contiguous())
                        solid_ok = True
                        remesh_stats.update(
                            {
                                "mode": "cellocut_solid",
                                "remesh_resolution": dc_res,
                                "band": dc_band,
                                "project_back": eff_proj,
                                "remesh_faces": int(solid_f.shape[0]),
                            }
                        )
                except Exception as rem_exc:  # noqa: BLE001
                    print(f"[sprint3d] Warning: untextured CelloCut solid DC fallback to UDF DC: {rem_exc}", flush=True)

            if not solid_ok:
                t_bvh = time.perf_counter()
                bvh = bvh_cls(orig_vertices, orig_faces)
                torch.cuda.synchronize()
                prep_timings["bvh_build_s"] = round(time.perf_counter() - t_bvh, 3)
                mesh.init(
                    *remesh(
                        mesh_mod.remeshing,
                        orig_vertices,
                        orig_faces,
                        center,
                        scale_extent,
                        full_res,
                        s3d_bake.REMESH_BAND,
                        s3d_bake.REMESH_PROJECT,
                        bvh,
                        divisor=1 if opts.get("solid_remesh", True) else divisor,
                        stats=remesh_stats,
                    )
                )
                remesh_stats["mode"] = "udf_full_fallback"

            simplify(mesh, export.decimation_target, fast=lv.fast_gpu_simplify)

            post_cm = mesh
            if not hasattr(post_cm, "unify_face_orientations"):
                try:
                    import cumesh as _stock_cm

                    sv, sf = mesh.read()
                    post_cm = _stock_cm.CuMesh()
                    post_cm.init(sv.cuda().float().contiguous(), sf.cuda().int().contiguous())
                except Exception:  # noqa: BLE001
                    post_cm = mesh
            for fn_name, fn_args in (
                ("remove_duplicate_faces", ()),
                ("repair_non_manifold_edges", ()),
                ("remove_small_connected_components", (2e-3,)),
                ("fill_holes", (3e-2,)),
                ("remove_small_connected_components", (2e-3,)),
                ("unify_face_orientations", ()),
                ("remove_degenerate_faces", ()),
            ):
                fn = getattr(post_cm, fn_name, None)
                if callable(fn):
                    try:
                        fn(*fn_args)
                    except Exception:  # noqa: BLE001
                        pass
            if post_cm is not mesh:
                cv_clean, cf_clean = post_cm.read()
                mesh.init(cv_clean.cuda().float().contiguous(), cf_clean.cuda().int().contiguous())
            mesh.remove_degenerate_faces()

            prep_timings["simplify_remesh_s"] = round(time.perf_counter() - started, 3)
            prep_timings["remesh"] = remesh_stats
            opts.setdefault("hq_diagnostics", {})["remesh"] = remesh_stats

            n_gpu_local = None
            if hasattr(mesh, "compute_vertex_normals") and hasattr(mesh, "read_vertex_normals"):
                try:
                    mesh.compute_vertex_normals()
                    n_gpu_local = mesh.read_vertex_normals()
                except Exception:  # noqa: BLE001
                    n_gpu_local = None
            v_gpu_local, f_gpu_local = mesh.read()
            torch.cuda.synchronize()
            return v_gpu_local, f_gpu_local, n_gpu_local

        v_gpu, f_gpu, n_gpu = timer.timed("glb_gpu_phase_s", _gpu_untextured)

        def _finish_untextured():
            vertices_np = v_gpu.detach().cpu().numpy().astype(np.float32, copy=True)
            faces_np = f_gpu.detach().cpu().numpy().astype(np.int32, copy=True)
            normals_np = n_gpu.detach().cpu().numpy().astype(np.float32, copy=True) if n_gpu is not None else None
            vertices_np[:, 1], vertices_np[:, 2] = vertices_np[:, 2].copy(), -vertices_np[:, 1].copy()
            if normals_np is not None and normals_np.shape == vertices_np.shape:
                normals_np[:, 1], normals_np[:, 2] = normals_np[:, 2].copy(), -normals_np[:, 1].copy()
            clay_mat = trimesh.visual.material.PBRMaterial(
                baseColorFactor=np.array([188, 196, 208, 255], dtype=np.uint8),
                metallicFactor=0.06,
                roughnessFactor=0.44,
                alphaMode="OPAQUE",
                doubleSided=bool(opts.get("double_sided", True)),
            )
            untex_mesh = trimesh.Trimesh(
                vertices=vertices_np,
                faces=faces_np,
                vertex_normals=normals_np,
                process=False,
                visual=trimesh.visual.TextureVisuals(material=clay_mat),
            )
            if normals_np is None:
                _ = untex_mesh.vertex_normals
            return untex_mesh

        output = timer.timed("glb_finish_s", _finish_untextured)
        timer.record("to_glb_s", time.perf_counter() - span_started)
        stats["output_vertices"] = int(len(output.vertices))
        stats["output_faces"] = int(len(output.faces))
        stats["mesh_timings"] = prep_timings
        stats["bake_timings"] = {}
        del meshes, source_mesh, v_gpu, f_gpu, n_gpu
        executor.empty_cache()
        return output

    def _hq_decode(self, *args, **kwargs):
        # Release `geom_prepared_image`'s cached DINOv3+NAF tensors (~1.5 GiB) from `SharedConditioning` before CelloCut!
        cond_obj = args[5] if len(args) > 5 else kwargs.get("cond")
        if cond_obj is not None:
            for _ca in ("images", "features", "naf", "naf_enc", "naf_enc_uses"):
                _cd = getattr(cond_obj, _ca, None)
                if isinstance(_cd, dict):
                    _cd.clear()
        opts = _get_req_opts()
        skip_tex = bool(opts.get("skip_texture", False))
        shape_slat = args[2] if len(args) > 2 else kwargs["shape_slat"]
        resolution = int(args[3] if len(args) > 3 else kwargs["resolution"])
        timer = args[6] if len(args) > 6 else kwargs["timer"]
        executor = args[7] if len(args) > 7 else kwargs["executor"]
        stats = args[9] if len(args) > 9 else kwargs["stats"]

        opts["_cpu_uv_overlap"] = not bool(getattr(self.levers, "gpu_chart_segmentation", True))
        if not _should_offload():
            try:
                if skip_tex:
                    return _hq_decode_untextured(self, shape_slat, resolution, timer, executor, stats)
                return _orig_decode(self, *args, **kwargs)
            finally:
                opts.pop("_cpu_uv_overlap", None)
        pipe = self.pipe
        opts["_pipe_ref"] = pipe
        torch.cuda.synchronize()
        # Decode + CelloCut 1024: offload active shape_1024 to CPU (ss_flow & shape_512 are already on CPU!).
        _move_modules(
            pipe,
            ("sparse_structure_flow_model", "shape_slat_flow_model_512", "shape_slat_flow_model_1024"),
            (),
            "cpu",
        )
        torch.cuda.empty_cache()
        try:
            if skip_tex:
                return _hq_decode_untextured(self, shape_slat, resolution, timer, executor, stats)
            return _orig_decode(self, *args, **kwargs)
        finally:
            opts.pop("_cpu_uv_overlap", None)
            opts.pop("_pipe_ref", None)
            _restore_for_shape_stage(self)

    Sprint3D._prepare_image = _hq_prepare_image
    Sprint3D._shape = _hq_shape
    Sprint3D._decode = _hq_decode

    # 3. CelloCut (`sign_mode='solid'`) watertight narrow-band Dual Contouring + CuMesh manifold repair
    _orig_geometry_gpu_phase = s3d_bake.geometry_gpu_phase

    def _hq_geometry_gpu_phase(
        vertices: torch.Tensor,
        faces: torch.Tensor,
        grid_size: int,
        decimation_target: int,
        texture_size: int,
        *,
        mesh_module,
        bvh_cls,
        remesh_divisor: int,
        fast_simplify: bool,
        gpu_charts: bool,
        timings: Dict[str, Any],
    ) -> Dict[str, Any]:
        opts = _get_req_opts()
        try:
            if not opts.get("solid_remesh", True):
                return _orig_geometry_gpu_phase(
                    vertices,
                    faces,
                    grid_size,
                    decimation_target,
                    texture_size,
                    mesh_module=mesh_module,
                    bvh_cls=bvh_cls,
                    remesh_divisor=remesh_divisor,
                    fast_simplify=fast_simplify,
                    gpu_charts=gpu_charts,
                    timings=timings,
                )

            aabb = torch.tensor(np.array(s3d_bake.AABB), dtype=torch.float32, device="cuda")
            grid = torch.tensor(np.array([grid_size] * 3), dtype=torch.int32, device="cuda")
            voxel_size = (aabb[1] - aabb[0]) / grid

            started = time.perf_counter()
            vertices = vertices.cuda().float().contiguous()
            faces = faces.cuda().int().contiguous()
            mesh = mesh_module.CuMesh()
            mesh.init(vertices, faces)
            if hasattr(mesh, "remove_small_connected_components"):
                try:
                    mesh.remove_small_connected_components(2e-3)
                except Exception:  # noqa: BLE001
                    pass
            try:
                mesh.fill_holes(max_hole_perimeter=4e-2)
            except Exception:  # noqa: BLE001
                torch.cuda.empty_cache()
            orig_vertices, orig_faces = mesh.read()
            timings["fill_holes_s"] = round(time.perf_counter() - started, 3)

            torch.cuda.synchronize()
            started = time.perf_counter()
            bvh = bvh_cls(orig_vertices, orig_faces)
            torch.cuda.synchronize()
            timings["bvh_build_s"] = round(time.perf_counter() - started, 3)

            remesh_vertices, remesh_faces = orig_vertices, orig_faces
            if opts.get("silhouette_rgba") is not None and opts.get("silhouette_camera_params") is not None:
                try:
                    remesh_vertices, remesh_faces, sealed_px = _seal_residual_interior_backplate_gpu(
                        orig_vertices, orig_faces, opts["silhouette_rgba"], opts["silhouette_camera_params"]
                    )
                    if sealed_px > 0:
                        opts.setdefault("hq_diagnostics", {})["sealed_backplate_px"] = sealed_px
                except Exception as weld_exc:  # noqa: BLE001
                    print(f"[sprint3d] Notice: Level-2 backplate sealer skipped: {weld_exc}", flush=True)

            started = time.perf_counter()
            center = aabb.mean(dim=0)
            scale_extent = float((aabb[1] - aabb[0]).max().item())
            full_res = int(grid.max().item())
            remesh_stats: Dict[str, Any] = {}
            solid_ok = False
            try:
                import cellocut_remesh

                dc_max_res = int(opts.get("dc_max_res", 1024))
                dc_res = min(full_res, dc_max_res)
                dc_band = max(float(opts.get("remesh_band", 0.50)), 0.45)
                dc_fill = max(0.25, float(opts.get("remesh_fill", 3.5)))
                eff_proj = max(0.0, min(float(opts.get("remesh_project", 0.72)), 0.92))
                rs_scale = (dc_res + 3.0 * dc_band) / dc_res * scale_extent
                try:
                    solid_v, solid_f, _ = cellocut_remesh.remesh_narrow_band_dc(
                        remesh_vertices,
                        remesh_faces.long(),
                        resolution=dc_res,
                        band=dc_band,
                        project_back=eff_proj,
                        qef=False,
                        sign_mode="solid",
                        fill=dc_fill,
                        smooth_iters=2,
                        smooth_lambda=0.38,
                        smooth_mu=-0.40,
                        drop_small_components=0.001,
                        drop_inverted_components=True,
                        drop_enclosed_components=True,
                        center=center,
                        scale=rs_scale,
                    )
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    dc_res = min(full_res, 640)
                    dc_band = 1.0
                    rs_scale = (dc_res + 3.0 * dc_band) / dc_res * scale_extent
                    solid_v, solid_f, _ = cellocut_remesh.remesh_narrow_band_dc(
                        remesh_vertices,
                        remesh_faces.long(),
                        resolution=dc_res,
                        band=dc_band,
                        project_back=eff_proj,
                        qef=False,
                        sign_mode="solid",
                        fill=dc_fill,
                        smooth_iters=2,
                        smooth_lambda=0.38,
                        smooth_mu=-0.40,
                        drop_small_components=0.001,
                        drop_inverted_components=True,
                        drop_enclosed_components=True,
                        center=center,
                        scale=rs_scale,
                    )
                if solid_v.shape[0] > 100 and solid_f.shape[0] > 100:
                    try:
                        solid_v, solid_f = _filter_solid_mesh_components(solid_v, solid_f)
                    except Exception:  # noqa: BLE001
                        pass
                    mesh.init(solid_v.cuda().float().contiguous(), solid_f.cuda().int().contiguous())
                    solid_ok = True
                    remesh_stats.update(
                        {
                            "mode": "cellocut_solid",
                            "remesh_resolution": dc_res,
                            "band": dc_band,
                            "project_back": eff_proj,
                            "remesh_faces": int(solid_f.shape[0]),
                        }
                    )
            except Exception as rem_exc:  # noqa: BLE001
                print(f"[sprint3d] Warning: CelloCut solid DC fallback to full-res UDF DC: {rem_exc}", flush=True)

            if not solid_ok:
                mesh.init(
                    *remesh(
                        mesh_module.remeshing,
                        orig_vertices,
                        orig_faces,
                        center,
                        scale_extent,
                        full_res,
                        s3d_bake.REMESH_BAND,
                        s3d_bake.REMESH_PROJECT,
                        bvh,
                        divisor=1,
                        stats=remesh_stats,
                    )
                )
                remesh_stats["mode"] = "udf_full_fallback"

            simplify(mesh, decimation_target, fast=fast_simplify)

            post_cm = mesh
            if not hasattr(post_cm, "unify_face_orientations"):
                try:
                    import cumesh as _stock_cm

                    sv, sf = mesh.read()
                    post_cm = _stock_cm.CuMesh()
                    post_cm.init(sv.cuda().float().contiguous(), sf.cuda().int().contiguous())
                except Exception:  # noqa: BLE001
                    post_cm = mesh
            for fn_name, fn_args in (
                ("remove_duplicate_faces", ()),
                ("repair_non_manifold_edges", ()),
                ("remove_small_connected_components", (2e-3,)),
                ("fill_holes", (3e-2,)),
                ("remove_small_connected_components", (2e-3,)),
                ("unify_face_orientations", ()),
                ("remove_degenerate_faces", ()),
            ):
                fn = getattr(post_cm, fn_name, None)
                if callable(fn):
                    try:
                        fn(*fn_args)
                    except Exception:  # noqa: BLE001
                        pass
            if post_cm is not mesh:
                cv_clean, cf_clean = post_cm.read()
                mesh.init(cv_clean.cuda().float().contiguous(), cf_clean.cuda().int().contiguous())

            timings["simplify_remesh_s"] = round(time.perf_counter() - started, 3)
            timings["remesh"] = remesh_stats
            opts.setdefault("hq_diagnostics", {})["remesh"] = remesh_stats

            t0 = time.perf_counter()
            mesh.remove_degenerate_faces()
            if gpu_charts:
                chart_v, chart_f = mesh.read()
                num_v, num_f = int(chart_v.shape[0]), int(chart_f.shape[0])
                num_charts = 1
                chart_vmap = torch.arange(num_v, dtype=torch.int64, device=chart_f.device)
                chart_faces = chart_f.to(torch.int64)
                chart_vertex_offset = torch.tensor([0, num_v], dtype=torch.int64, device=chart_f.device)
                chart_face_offset = torch.tensor([0, num_f], dtype=torch.int64, device=chart_f.device)
                new_vertices = chart_v
            else:
                from sprint3d.mesh.tiled_path import compute_charts

                new_vertices, num_charts, chart_vmap, chart_faces, chart_vertex_offset, chart_face_offset = compute_charts(
                    mesh, fast=fast_simplify
                )
            new_vertices_cpu = new_vertices.cpu()
            chart_vertices = new_vertices[chart_vmap].cpu()
            chart_faces = chart_faces.cpu()
            chart_vertex_offset = chart_vertex_offset.cpu()
            chart_face_offset = chart_face_offset.cpu()
            chart_vmap = chart_vmap.cpu()
            timings["cluster_s"] = round(time.perf_counter() - t0, 3)
            return {
                "mesh": mesh,
                "bvh": bvh,
                "vertices": orig_vertices,
                "faces": orig_faces,
                "aabb": aabb,
                "voxel_size": voxel_size,
                "grid_size": grid,
                "texture_size": texture_size,
                "new_vertices_cpu": new_vertices_cpu,
                "chart_vertices": chart_vertices,
                "chart_faces": chart_faces,
                "chart_vmap": chart_vmap,
                "chart_vertex_offset": chart_vertex_offset,
                "chart_face_offset": chart_face_offset,
                "num_charts": num_charts,
            }
        finally:
            # Keep all 3 shape flows (~19.2 GiB) OFF GPU during `tex_rollout`, `tex_decode`, and `4K bake` so GPU
            # holds ONLY `tex_1024` + decoders + shared DinoV3 (~8.3 GiB weights)! `_hq_decode`'s `finally` restores
            # `ss_flow` cleanly AFTER `subs`, `bvh`, `tex_voxels`, and `4K attrs` are freed.
            if torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()

    s3d_bake.geometry_gpu_phase = _hq_geometry_gpu_phase

    # 4. Bake with GPU 3D-nearest occupied-voxel void-texel healing, 2K front photo enhancement, and doubleSided=True
    _orig_bake_and_finalize = s3d_bake.bake_and_finalize

    def _hq_bake_and_finalize(
        geom: Dict[str, Any],
        attr_volume: torch.Tensor,
        coords: torch.Tensor,
        attr_layout,
        on_texture: Optional[Callable[[Any], None]] = None,
    ):
        opts = _get_req_opts()
        if not (opts.get("heal_void_texels", True) or opts.get("enhance_front_texture", True) or opts.get("double_sided", True)):
            return _orig_bake_and_finalize(geom, attr_volume, coords, attr_layout, on_texture=on_texture)

        import nvdiffrast.torch as dr
        import trimesh
        import trimesh.visual
        from flex_gemm.ops.grid_sample import grid_sample_3d

        timings: Dict[str, Any] = {}
        out_vertices, out_faces, out_uvs = geom["out_vertices"], geom["out_faces"], geom["out_uvs"]
        out_normals, bvh = geom["out_normals"], geom["bvh"]
        vertices, faces = geom["vertices"], geom["faces"]
        aabb, voxel_size, grid_size = geom["aabb"], geom["voxel_size"], geom["grid_size"]
        texture_size = geom["texture_size"]

        started = time.perf_counter()
        ctx = s3d_bake.raster_context()
        uvs_rast = torch.cat(
            [out_uvs * 2 - 1, torch.zeros_like(out_uvs[:, :1]), torch.ones_like(out_uvs[:, :1])], dim=-1
        ).unsqueeze(0)
        rast = torch.zeros((1, texture_size, texture_size, 4), device="cuda", dtype=torch.float32)
        for i in range(0, out_faces.shape[0], s3d_bake.RASTER_CHUNK):
            rast_chunk, _ = dr.rasterize(
                ctx, uvs_rast, out_faces[i : i + s3d_bake.RASTER_CHUNK], resolution=[texture_size, texture_size]
            )
            mask_chunk = rast_chunk[..., 3:4] > 0
            rast_chunk[..., 3:4] += i
            rast = torch.where(mask_chunk, rast_chunk, rast)
        mask = rast[0, ..., 3] > 0

        pos = dr.interpolate(out_vertices.unsqueeze(0), rast, out_faces)[0][0]
        valid_pos = pos[mask]
        _, face_id, uvw = bvh.unsigned_distance(valid_pos, return_uvw=True)
        orig_tri_verts = vertices[faces[face_id.long()]]
        valid_pos = (orig_tri_verts * uvw.unsqueeze(-1)).sum(dim=1)

        sampled = grid_sample_3d(
            attr_volume,
            torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=-1),
            shape=torch.Size([1, attr_volume.shape[1], *grid_size.tolist()]),
            grid=((valid_pos - aabb[0]) / voxel_size).reshape(1, -1, 3),
            mode="trilinear",
        ).reshape(-1, attr_volume.shape[1])

        if opts.get("heal_void_texels", True):
            try:
                sampled, healed_n = _heal_void_texels_3d_gpu(
                    sampled, valid_pos, attr_volume, coords, attr_layout, aabb, voxel_size
                )
                opts.setdefault("hq_diagnostics", {})["healed_void_texels"] = healed_n
            except Exception as heal_exc:  # noqa: BLE001
                print(f"[sprint3d] Notice: 3D void-texel healer skipped: {heal_exc}", flush=True)

        attrs = torch.zeros(texture_size, texture_size, attr_volume.shape[1], device="cuda", dtype=sampled.dtype)
        attrs[mask] = sampled
        torch.cuda.synchronize()
        timings["bake_s"] = round(time.perf_counter() - started, 3)

        started = time.perf_counter()
        attrs = s3d_bake.pullpush_fill(attrs, mask)
        torch.cuda.synchronize()
        timings["fill_s"] = round(time.perf_counter() - started, 3)

        started = time.perf_counter()
        vertices_np = out_vertices.cpu().numpy()
        faces_np = out_faces.cpu().numpy()
        uvs_np = out_uvs.cpu().numpy()
        normals_np = out_normals.cpu().numpy()
        vertices_np[:, 1], vertices_np[:, 2] = vertices_np[:, 2], -vertices_np[:, 1]
        normals_np[:, 1], normals_np[:, 2] = normals_np[:, 2], -normals_np[:, 1]
        uvs_np[:, 1] = 1 - uvs_np[:, 1]

        base_rgb_f32 = attrs[..., attr_layout["base_color"]]
        if opts.get("enhance_front_texture", True) and opts.get("front_hi_rgba") is not None and opts.get("camera_params"):
            try:
                t_enh = time.perf_counter()
                base_rgb_f32, enh_n = _enhance_front_texture_gpu_raw(
                    base_rgb_f32,
                    mask,
                    vertices_np,
                    normals_np,
                    faces_np,
                    uvs_np,
                    opts["front_hi_rgba"],
                    opts["camera_params"],
                    s3d_bake.pullpush_fill,
                )
                timings["enhance_front_s"] = round(time.perf_counter() - t_enh, 3)
                opts.setdefault("hq_diagnostics", {})["enhanced_front_texels"] = enh_n
            except Exception as enh_exc:  # noqa: BLE001
                print(f"[sprint3d] Notice: front 2K enhancer skipped: {enh_exc}", flush=True)

        base_color = s3d_bake.texture_map_to_uint8(base_rgb_f32)
        metallic = s3d_bake.texture_map_to_uint8(attrs[..., attr_layout["metallic"]])
        roughness = s3d_bake.texture_map_to_uint8(attrs[..., attr_layout["roughness"]])
        if opts.get("opaque_alpha", True):
            alpha_u8 = np.full((*base_color.shape[:2], 1), 255, dtype=np.uint8)
        else:
            alpha_u8 = s3d_bake.texture_map_to_uint8(attrs[..., attr_layout["alpha"]])

        base_color_image = Image.fromarray(np.concatenate([base_color, alpha_u8], axis=-1))
        if on_texture is not None:
            on_texture(base_color_image)
        metallic_roughness_image = Image.fromarray(
            np.concatenate([np.zeros_like(metallic), roughness, metallic], axis=-1)
        )
        if on_texture is not None:
            on_texture(metallic_roughness_image)
        material = trimesh.visual.material.PBRMaterial(
            baseColorTexture=base_color_image,
            baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
            metallicRoughnessTexture=metallic_roughness_image,
            metallicFactor=1.0,
            roughnessFactor=1.0,
            alphaMode="OPAQUE",
            doubleSided=bool(opts.get("double_sided", True)),
        )
        textured_mesh = trimesh.Trimesh(
            vertices=vertices_np,
            faces=faces_np,
            vertex_normals=normals_np,
            process=False,
            visual=trimesh.visual.TextureVisuals(uv=uvs_np, material=material),
        )
        timings["finalize_s"] = round(time.perf_counter() - started, 3)
        return textured_mesh, timings

    s3d_bake.bake_and_finalize = _hq_bake_and_finalize
    _PATCHES_INSTALLED = True
    print("[sprint3d] Installed HQ solid geometry + 2-phase VRAM + true-photo texture patches", flush=True)


# --------------------------------------------------------------------------------------------------------------------
# Model loading & per-request runtime student/teacher scope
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


def _unload_mv_for_single() -> None:
    global _MV_PIPE
    if _MV_PIPE is None:
        return
    if _host_ram_gb() < 48.0:
        print("[sprint3d] Low-RAM host (<48 GB): unloading MV pipeline before Single-View load", flush=True)
        _MV_PIPE = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        _move_modules(
            _MV_PIPE,
            _PERMANENT_CUDA_MODELS + ("sparse_structure_flow_model", "shape_slat_flow_model_512", "shape_slat_flow_model_1024"),
            _ALL_COND_ATTRS,
            "cpu",
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _unload_single_for_mv() -> None:
    global _MODEL
    if _MODEL is None:
        return
    if _host_ram_gb() < 48.0:
        print("[sprint3d] Low-RAM host (<48 GB): unloading Single-View pipeline before MV load", flush=True)
        _MODEL = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        _move_modules(
            _MODEL.pipe,
            _PERMANENT_CUDA_MODELS + ("sparse_structure_flow_model", "shape_slat_flow_model_512", "shape_slat_flow_model_1024"),
            _ALL_COND_ATTRS,
            "cpu",
        )
        if getattr(_MODEL, "moge", None) is not None:
            _MODEL.moge.to("cpu")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_model() -> Any:
    global _MODEL
    if _MV_PIPE is not None:
        _unload_mv_for_single()
    if _MODEL is not None:
        _restore_for_shape_stage(_MODEL)
        return _MODEL
    t0 = time.time()
    prepare_weights()
    _install_hq_patches()

    try:
        import flex_gemm.utils as _fg_utils

        if os.path.isfile(RUNTIME_AUTOTUNE_CACHE) and hasattr(_fg_utils, "load_autotune_cache"):
            _fg_utils.load_autotune_cache(RUNTIME_AUTOTUNE_CACHE)
    except Exception:  # noqa: BLE001
        pass

    from sprint3d.config import Config, Levers
    from sprint3d.pipeline import Sprint3D
    from sprint3d.weights import WeightPaths

    weights = WeightPaths.from_env(root=WEIGHTS_ROOT, pixal3d_src=PIXAL3D_SRC, offline=True)
    init_disabled = ["mesh_prep_worker_thread", "texture_side_stream", "fold_lora_fine_shape"]
    if os.environ.get("SPRINT3D_LOAD_TEX_STUDENT", "0") != "1":
        init_disabled.append("texture_student")
    base_levers = Levers().with_disabled(init_disabled)
    config = Config(
        levers=base_levers,
        attention_fallback="fa2",
        threads=THREADS,
        use_structure_graph=not _should_offload(),
        verify_structure_graph=False,
    )
    if _should_offload():
        _BOOT_METRICS["offload"] = "2phase_shape_and_tex_32gb"
    _MODEL = Sprint3D.load(config, weights)
    _restore_for_shape_stage(_MODEL)
    _BOOT_METRICS["model_load_sec"] = round(time.time() - t0, 2)
    if torch.cuda.is_available():
        _BOOT_METRICS["device_name"] = torch.cuda.get_device_name()
    return _MODEL


def _dir_has_mv_files(base_dir: str) -> bool:
    if not base_dir or not os.path.isdir(base_dir):
        return False
    return all(
        os.path.isfile(os.path.join(base_dir, rel)) and os.path.getsize(os.path.join(base_dir, rel)) > 100
        for rel in MV_REQUIRED_REL_FILES
    )


def _has_mv_weights() -> bool:
    for ext_root in (os.environ.get("SPRINT3D_EXTERNAL_WEIGHTS", ""), WEIGHTS_ROOT):
        if ext_root and _dir_has_mv_files(os.path.join(ext_root, "pixal3d")):
            return True
    for snap in _cached_snapshot_candidates("TencentARC/Pixal3D", "b0cb2e1b794cab9aa0ac38a95d794a4d9337437f"):
        if _dir_has_mv_files(snap):
            return True
    return False


def _resolve_mv_weights_dir() -> str:
    prepare_weights()
    for ext_root in (os.environ.get("SPRINT3D_EXTERNAL_WEIGHTS", ""), WEIGHTS_ROOT):
        if ext_root:
            cand = os.path.join(ext_root, "pixal3d")
            if _dir_has_mv_files(cand):
                return cand
    for snap in _cached_snapshot_candidates("TencentARC/Pixal3D", "b0cb2e1b794cab9aa0ac38a95d794a4d9337437f"):
        if _dir_has_mv_files(snap):
            return snap

    # Fallback: download missing MV checkpoints into writable dir and symlink shared decoders from single-view pixal3d
    target = os.path.join(_writable_download_root(), "pixal3d_mv")
    os.makedirs(os.path.join(target, "ckpts"), exist_ok=True)
    base_p3d = os.path.join(WEIGHTS_ROOT, "pixal3d")
    for dec_rel in (
        "ckpts/ss_dec_conv3d_16l8_fp16.json",
        "ckpts/ss_dec_conv3d_16l8_fp16.safetensors",
        "ckpts/shape_dec_next_dc_f16c32_fp16.json",
        "ckpts/shape_dec_next_dc_f16c32_fp16.safetensors",
        "ckpts/tex_dec_next_dc_f16c32_fp16.json",
        "ckpts/tex_dec_next_dc_f16c32_fp16.safetensors",
    ):
        src_p = os.path.join(base_p3d, dec_rel)
        dst_p = os.path.join(target, dec_rel)
        if os.path.isfile(src_p) and not os.path.exists(dst_p):
            os.symlink(os.path.realpath(src_p), dst_p)
    if not _dir_has_mv_files(target):
        from huggingface_hub import snapshot_download

        prev_off = os.environ.pop("HF_HUB_OFFLINE", None)
        try:
            print(f"[sprint3d] Downloading TencentARC/Pixal3D MV checkpoints to {target}...", flush=True)
            snapshot_download(
                "TencentARC/Pixal3D",
                local_dir=target,
                allow_patterns=["pipeline_mv.json", "ckpts/*_mv.json", "ckpts/*_mv.safetensors"],
            )
        finally:
            if prev_off is not None:
                os.environ["HF_HUB_OFFLINE"] = prev_off
    return target


def _restore_mv_for_shape_stage(mv_pipe: Any) -> None:
    if mv_pipe is None or not torch.cuda.is_available():
        return
    if not _should_offload():
        _move_modules(
            mv_pipe,
            _PERMANENT_CUDA_MODELS + ("sparse_structure_flow_model", "shape_slat_flow_model_512", "shape_slat_flow_model_1024"),
            _ALL_COND_ATTRS,
            "cuda",
        )
    else:
        _move_modules(mv_pipe, _PERMANENT_CUDA_MODELS + ("sparse_structure_flow_model",), _ALL_COND_ATTRS, "cuda")
        _move_modules(mv_pipe, ("shape_slat_flow_model_512", "shape_slat_flow_model_1024"), (), "cpu")
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def load_mv_pipeline() -> Any:
    global _MV_PIPE, _SHARED_NAF_REF
    if _MODEL is not None:
        _unload_single_for_mv()
    if _MV_PIPE is not None:
        _restore_mv_for_shape_stage(_MV_PIPE)
        return _MV_PIPE

    t0 = time.time()
    prepare_weights()
    _install_hq_patches()

    try:
        import flex_gemm.utils as _fg_utils

        if os.path.isfile(RUNTIME_AUTOTUNE_CACHE) and hasattr(_fg_utils, "load_autotune_cache"):
            _fg_utils.load_autotune_cache(RUNTIME_AUTOTUNE_CACHE)
    except Exception:  # noqa: BLE001
        pass

    from sprint3d.auxiliary import use_pinned_auxiliary_models
    import inference as _pixal_inf
    from pixal3d.pipelines.pixal3d_mv_image_to_3d import Pixal3DMVImageTo3DPipeline
    from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import DinoV3ProjMultiViewFeatureExtractor

    for key in [k for k in list(sys.modules) if k == "src" or k.startswith("src.")]:
        del sys.modules[key]
    aux = use_pinned_auxiliary_models(_pixal_inf, WEIGHTS_ROOT)
    dino_dir = os.path.join(WEIGHTS_ROOT, "dinov3")
    dino_src = dino_dir if os.path.isfile(os.path.join(dino_dir, "config.json")) else aux.get("dinov3_model", "camenduru/dinov3-vitl16-pretrain-lvd1689m")

    mv_dir = _resolve_mv_weights_dir()
    print(f"[sprint3d-mv] Streaming 1-active-flow MV load from {mv_dir}...", flush=True)
    pipe = Pixal3DMVImageTo3DPipeline.from_pretrained(mv_dir, "pipeline_mv.json")
    pipe.low_vram = False
    pipe._device = torch.device("cuda")

    shared_naf = _SHARED_NAF_REF
    mv_cfgs = (
        ("ss", "image_cond_model_ss", {"model_name": dino_src, "image_size": 512, "grid_resolution": 16, "multiview_fusion": "average"}),
        ("shape_512", "image_cond_model_shape_512", {"model_name": dino_src, "image_size": 512, "grid_resolution": 32, "use_naf_upsample": True, "naf_target_size": 512, "multiview_fusion": "average"}),
        ("shape_1024", "image_cond_model_shape_1024", {"model_name": dino_src, "image_size": 1024, "grid_resolution": 64, "use_naf_upsample": True, "naf_target_size": 512, "multiview_fusion": "average"}),
        ("tex_1024", "image_cond_model_tex_1024", {"model_name": dino_src, "image_size": 1024, "grid_resolution": 64, "use_naf_upsample": True, "naf_target_size": 1024, "multiview_fusion": "average"}),
    )
    for cond_key, attr_name, cfg in mv_cfgs:
        ext = DinoV3ProjMultiViewFeatureExtractor(**cfg)
        ext._is_tex_extractor = cond_key == "tex_1024"
        ext.eval()
        ext.to("cuda")
        if cfg.get("use_naf_upsample"):
            if shared_naf is None:
                ext._load_naf()
                shared_naf = ext.naf_model
                _SHARED_NAF_REF = shared_naf
            else:
                ext.naf_model = shared_naf
        setattr(pipe, attr_name, ext)
        gc.collect()

    _restore_mv_for_shape_stage(pipe)
    _MV_PIPE = pipe
    _BOOT_METRICS["mv_load_sec"] = round(time.time() - t0, 2)
    if torch.cuda.is_available():
        _BOOT_METRICS["device_name"] = torch.cuda.get_device_name()
    print(f"[sprint3d-mv] Multi-View 1-active-flow pipeline ready in {_BOOT_METRICS['mv_load_sec']}s", flush=True)
    return _MV_PIPE


# --------------------------------------------------------------------------------------------------------------------
# Canonical 4-View Conditioning, Stage-1/Stage-2 Silhouette Guards, and Native MV -> TURBO HQ v8 CelloCut 1024 Runner
# --------------------------------------------------------------------------------------------------------------------
def _to_cond_tensor(image: Image.Image, image_size: int, lift_black_floor: bool = False) -> torch.Tensor:
    im = image.convert("RGBA").resize((image_size, image_size), Image.Resampling.LANCZOS)
    alpha = torch.tensor(np.array(im.getchannel(3)), dtype=torch.float32) / 255.0
    rgb = torch.tensor(np.array(im.convert("RGB")), dtype=torch.float32).permute(2, 0, 1) / 255.0
    if lift_black_floor:
        rgb = 0.16 + 0.84 * rgb
    return rgb * alpha.unsqueeze(0)


def _build_strict_interior_silhouette_mask(alpha_u8: np.ndarray, alpha_thresh: int = 210) -> Tuple[np.ndarray, np.ndarray]:
    from scipy import ndimage

    fg = alpha_u8 >= int(alpha_thresh)
    if not fg.any():
        return fg, np.zeros(alpha_u8.shape, dtype=np.float32)
    lbl, n_cc = ndimage.label(fg, structure=np.ones((3, 3), dtype=bool))
    if n_cc > 1:
        cnts = np.bincount(lbl.ravel())
        cnts[0] = 0
        min_area = max(1, int(round(0.01 * float(fg.sum()))))
        keep = cnts >= min_area
        keep[0] = False
        if not keep.any():
            keep[int(cnts.argmax())] = True
        fg = keep[lbl]
    edt = ndimage.distance_transform_edt(fg).astype(np.float32)
    return fg, edt


def _enforce_stage1_silhouette_solid(
    grid64: np.ndarray,
    alpha_512: np.ndarray,
    camera_params: Dict[str, float],
) -> Tuple[np.ndarray, int]:
    from scipy import ndimage, spatial

    out = grid64.astype(bool, copy=True)
    if out.shape != (64, 64, 64) or alpha_512 is None or alpha_512.shape != (512, 512):
        return out, 0
    fg_512, edt_512 = _build_strict_interior_silhouette_mask(alpha_512, alpha_thresh=210)
    interior_512 = edt_512 >= 6.0
    interior_256 = interior_512.reshape(256, 2, 256, 2).all(axis=(1, 3))
    if not interior_256.any():
        return out, 0

    cam_angle_x = float(camera_params["camera_angle_x"])
    cam_dist = float(camera_params["distance"])
    mesh_scale = max(1e-4, float(camera_params.get("mesh_scale", 1.0)))
    tan_half = math.tan(cam_angle_x / 2.0)

    ys, xs = np.nonzero(interior_256)
    u = (xs.astype(np.float32) + 0.5) / 256.0
    v = (ys.astype(np.float32) + 0.5) / 256.0
    iz_vals = np.arange(64, dtype=np.float32)
    mz_vals = (0.5 * (-1.0 + 2.0 * iz_vals / 63.0)) / mesh_scale
    depths = np.maximum(0.05, cam_dist - mz_vals)
    mx = (u[:, None] - 0.5) * 2.0 * depths[None, :] * tan_half * mesh_scale
    my = (0.5 - v[:, None]) * 2.0 * depths[None, :] * tan_half * mesh_scale
    ix = np.clip(np.rint(((2.0 * mx) + 1.0) * 0.5 * 63.0).astype(np.int32), 0, 63)
    iy = np.clip(np.rint(((2.0 * my) + 1.0) * 0.5 * 63.0).astype(np.int32), 0, 63)
    iz_grid = np.broadcast_to(np.arange(64, dtype=np.int32)[None, :], ix.shape)

    occ = out[ix, iy, iz_grid]
    hit_count = occ.sum(axis=1)
    uncov_ray = hit_count == 0
    if not uncov_ray.any():
        return out, 0

    uncov_256 = np.zeros((256, 256), dtype=bool)
    uncov_256[ys[uncov_ray], xs[uncov_ray]] = True
    lbl_u, n_u = ndimage.label(uncov_256, structure=np.ones((3, 3), dtype=bool))
    if n_u == 0:
        return out, 0
    cnt_u = np.bincount(lbl_u.ravel())
    cnt_u[0] = 0
    keep_u = cnt_u >= 16
    keep_u[0] = False
    if not keep_u.any():
        return out, 0
    for cid in range(1, n_u + 1):
        if not keep_u[cid]:
            continue
        comp_c = lbl_u == cid
        ring_c = ndimage.binary_dilation(comp_c, structure=np.ones((3, 3), dtype=bool)) & (~comp_c)
        outer_touch = int((ring_c & (~interior_256)).sum()) / max(1, int(ring_c.sum()))
        if outer_touch > 0.22:
            keep_u[cid] = False
    if not keep_u.any():
        return out, 0

    big_uncov_256 = keep_u[lbl_u]
    fill_sel = big_uncov_256[ys, xs] & uncov_ray
    if not fill_sel.any():
        return out, 0

    before_sum = int(out.sum())
    cov_pts_list: List[np.ndarray] = []
    cov_z_list: List[np.ndarray] = []
    cov_mask = hit_count > 0
    if cov_mask.any():
        occ_cov = occ[cov_mask]
        iz_front = 63 - np.argmax(occ_cov[:, ::-1], axis=1)
        iz_back = np.argmax(occ_cov, axis=1)
        cov_pts_list.append(np.stack([xs[cov_mask], ys[cov_mask]], axis=-1).astype(np.float32))
        cov_z_list.append((0.50 * iz_back + 0.50 * iz_front).astype(np.float32))

    if cov_pts_list:
        pts_cov = np.concatenate(cov_pts_list, axis=0)
        iz_anchor = np.concatenate(cov_z_list, axis=0)
        pts_uncov = np.stack([xs[fill_sel], ys[fill_sel]], axis=-1).astype(np.float32)
        tree = spatial.cKDTree(pts_cov)
        k_nn = min(24, pts_cov.shape[0])
        dists, idxs = tree.query(pts_uncov, k=k_nn)
        if k_nn == 1:
            iz_fill = iz_anchor[idxs]
            chasm_ray = np.zeros(pts_uncov.shape[0], dtype=bool)
        else:
            nb_iz = iz_anchor[idxs]
            iz_span = np.percentile(nb_iz, 85, axis=1) - np.percentile(nb_iz, 15, axis=1)
            chasm_ray = iz_span > 9.0
            w = 1.0 / np.maximum(dists.astype(np.float32), 1.0)
            w /= w.sum(axis=1, keepdims=True)
            iz_fill = (nb_iz * w).sum(axis=1)
    else:
        iz_fill = np.full(int(fill_sel.sum()), 31.5, dtype=np.float32)
        chasm_ray = np.zeros(int(fill_sel.sum()), dtype=bool)

    keep_non_chasm = ~chasm_ray
    if not keep_non_chasm.any():
        return out, 0
    iz_c = np.clip(np.rint(iz_fill[keep_non_chasm]).astype(np.int32), 1, 62)
    fill_idx = np.flatnonzero(fill_sel)[keep_non_chasm]
    for d_off in (-1, 0, 1):
        zz = np.clip(iz_c + d_off, 0, 63)
        out[ix[fill_idx, zz], iy[fill_idx, zz], zz] = True
    return out, int(out.sum()) - before_sum


@torch.no_grad()
def _seal_residual_interior_backplate_gpu(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    silhouette_rgba: Image.Image,
    camera_params: Dict[str, float],
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    import nvdiffrast.torch as dr
    from scipy import ndimage, spatial
    from sprint3d.mesh.bake import raster_context

    R = 512
    im = silhouette_rgba.convert("RGBA").resize((R, R), Image.Resampling.BILINEAR)
    alpha_512 = np.array(im, dtype=np.uint8)[:, :, 3]
    fg_512, edt_512 = _build_strict_interior_silhouette_mask(alpha_512, alpha_thresh=210)
    interior_512 = edt_512 >= 6.0
    if not interior_512.any() or vertices.shape[0] == 0 or faces.shape[0] == 0:
        return vertices, faces, 0

    cam_angle_x = float(camera_params["camera_angle_x"])
    cam_dist = float(camera_params["distance"])
    tan_half = math.tan(cam_angle_x / 2.0)

    mx, my, mz = vertices[:, 0], vertices[:, 1], vertices[:, 2]
    depth = (cam_dist - mz).clamp(min=0.05)
    u_cam = 0.5 + mx / (2.0 * depth * tan_half)
    v_cam = 0.5 - my / (2.0 * depth * tan_half)
    near, far = max(0.05, cam_dist - 0.85), cam_dist + 0.85
    z_ndc = 2.0 * (depth - near) / (far - near) - 1.0
    x_clip, y_clip = (u_cam * 2.0 - 1.0) * depth, (v_cam * 2.0 - 1.0) * depth
    if not bool(torch.isfinite(vertices).all().item()):
        return vertices, faces, 0

    cam_clip_front = torch.stack([x_clip, y_clip, z_ndc * depth, depth], dim=-1).unsqueeze(0).contiguous()
    cam_clip_back = torch.stack([x_clip, y_clip, -z_ndc * depth, depth], dim=-1).unsqueeze(0).contiguous()
    faces_i32 = faces.int().contiguous()
    n_verts, n_faces = int(vertices.shape[0]), int(faces_i32.shape[0])
    if n_faces == 0 or int(faces_i32.min().item()) < 0 or int(faces_i32.max().item()) >= n_verts:
        return vertices, faces, 0
    mz_attr = mz.unsqueeze(0).unsqueeze(-1).contiguous()

    cam_hit_t = torch.zeros((R, R), device=vertices.device, dtype=torch.bool)
    mz_front_t = torch.full((R, R), -1e9, device=vertices.device, dtype=torch.float32)
    mz_back_t = torch.full((R, R), 1e9, device=vertices.device, dtype=torch.float32)
    ctx = raster_context()
    for i in range(0, n_faces, 100_000):
        f_chunk = faces_i32[i : i + 100_000].contiguous()
        rf, _ = dr.rasterize(ctx, cam_clip_front, f_chunk, [R, R])
        hf = rf[0, ..., 3] > 0
        mf = dr.interpolate(mz_attr, rf, f_chunk)[0][0, ..., 0]
        mz_front_t = torch.where(hf & (mf > mz_front_t), mf, mz_front_t)
        cam_hit_t |= hf
        rb, _ = dr.rasterize(ctx, cam_clip_back, f_chunk, [R, R])
        hb = rb[0, ..., 3] > 0
        mb = dr.interpolate(mz_attr, rb, f_chunk)[0][0, ..., 0]
        mz_back_t = torch.where(hb & (mb < mz_back_t), mb, mz_back_t)

    cam_hit = cam_hit_t.detach().cpu().numpy()
    raw_holes = interior_512 & (~cam_hit)
    if not raw_holes.any():
        return vertices, faces, 0

    lbl_h, num_h = ndimage.label(raw_holes, structure=np.ones((3, 3), dtype=bool))
    if num_h == 0:
        return vertices, faces, 0
    cnt_h = np.bincount(lbl_h.ravel())
    cnt_h[0] = 0
    keep_h = cnt_h >= 2
    keep_h[0] = False
    if not keep_h.any():
        return vertices, faces, 0

    hole_mask = keep_h[lbl_h]
    n_hole_px = int(hole_mask.sum())
    patch_mask = ndimage.binary_dilation(hole_mask, structure=np.ones((5, 5), dtype=bool)) & (edt_512 >= 4.0)
    if not patch_mask.any():
        return vertices, faces, 0

    hit_ys, hit_xs = np.nonzero(cam_hit)
    if hit_xs.size == 0:
        return vertices, faces, 0
    mz_front_buf = torch.where(cam_hit_t, mz_front_t, torch.zeros_like(mz_front_t)).detach().cpu().numpy()
    mz_back_buf = torch.where(cam_hit_t, mz_back_t, torch.zeros_like(mz_back_t)).detach().cpu().numpy()

    corners = np.zeros((R + 1, R + 1), dtype=bool)
    corners[:-1, :-1] |= patch_mask
    corners[:-1, 1:] |= patch_mask
    corners[1:, :-1] |= patch_mask
    corners[1:, 1:] |= patch_mask
    cy, cx = np.nonzero(corners)
    n_c = cx.size
    if n_c == 0:
        return vertices, faces, 0

    hit_pts = np.stack([hit_xs.astype(np.float32) + 0.5, hit_ys.astype(np.float32) + 0.5], axis=-1)
    hit_mz_back = mz_back_buf[hit_ys, hit_xs].astype(np.float32)
    corner_pts = np.stack([cx.astype(np.float32), cy.astype(np.float32)], axis=-1)
    tree = spatial.cKDTree(hit_pts)
    k_nn = min(32, hit_pts.shape[0])
    dists, idxs = tree.query(corner_pts, k=k_nn)
    if k_nn == 1:
        mz_back_c = hit_mz_back[idxs]
    else:
        nb_mz = hit_mz_back[idxs]
        nb_w = 1.0 / np.maximum(dists.astype(np.float32), 1.0)
        k_back = max(1, k_nn // 2)
        order_k = np.argpartition(nb_mz, kth=k_back - 1, axis=1)[:, :k_back]
        rows_idx = np.arange(n_c, dtype=np.int64)[:, None]
        sel_w = nb_w[rows_idx, order_k]
        sel_w /= np.maximum(sel_w.sum(axis=1, keepdims=True), 1e-8)
        mz_back_c = (nb_mz[rows_idx, order_k] * sel_w).sum(axis=1)

    cam_hit_clean = ndimage.binary_erosion(cam_hit, structure=np.ones((3, 3), dtype=bool))
    if int(cam_hit_clean.sum()) < 64:
        cam_hit_clean = cam_hit
    clean_ys, clean_xs = np.nonzero(cam_hit_clean)
    clean_pts = np.stack([clean_xs.astype(np.float32) + 0.5, clean_ys.astype(np.float32) + 0.5], axis=-1)
    clean_mz_front = mz_front_buf[clean_ys, clean_xs].astype(np.float32)
    tree_f = spatial.cKDTree(clean_pts)
    k_f = min(32, clean_pts.shape[0])
    dists_f, idxs_f = tree_f.query(corner_pts, k=k_f)
    if k_f == 1:
        mz_f_est = clean_mz_front[idxs_f]
        corner_chasm = np.zeros(n_c, dtype=bool)
    else:
        nb_mz_f = clean_mz_front[idxs_f]
        nb_wf = 1.0 / np.maximum(dists_f.astype(np.float32), 1.0)
        ord_f = np.argsort(nb_mz_f, axis=1)
        rows_f = np.arange(n_c, dtype=np.int64)[:, None]
        sorted_mzf = nb_mz_f[rows_f, ord_f]
        z_p85 = sorted_mzf[:, min(k_f - 1, int(round(0.85 * (k_f - 1))))]
        z_p15 = sorted_mzf[:, max(0, int(round(0.15 * (k_f - 1))))]
        corner_chasm = (z_p85 - z_p15) > 0.10
        s_n0, s_n1 = min(k_f - 1, int(0.15 * k_f)), max(min(k_f - 1, int(0.15 * k_f)) + 1, int(0.50 * k_f))
        w_n = nb_wf[rows_f, ord_f][:, s_n0:s_n1]
        mz_f_est = (sorted_mzf[:, s_n0:s_n1] * w_n).sum(axis=1) / np.maximum(w_n.sum(axis=1), 1e-8)

    z_front_target = mz_f_est - 0.0010
    z_back = np.maximum(np.clip(np.minimum(mz_back_c, z_front_target - 0.0040), -0.47, 0.45), z_front_target - 0.020)
    z_front = np.clip(z_front_target, z_back + 0.0025, 0.46)
    u_c, v_c = cx.astype(np.float32) / float(R), cy.astype(np.float32) / float(R)

    def _pts_at_mz(mz_arr: np.ndarray) -> np.ndarray:
        d_arr = np.maximum(0.05, cam_dist - mz_arr)
        return np.stack([(u_c - 0.5) * 2.0 * d_arr * tan_half, (0.5 - v_c) * 2.0 * d_arr * tan_half, mz_arr], axis=-1).astype(np.float32)

    patch_v_np = np.concatenate([_pts_at_mz(z_front), _pts_at_mz(z_back)], axis=0)
    corner_id = np.full((R + 1, R + 1), -1, dtype=np.int32)
    corner_id[cy, cx] = np.arange(n_c, dtype=np.int32)
    py_raw, px_raw = np.nonzero(patch_mask)
    tl_r, tr_r = corner_id[py_raw, px_raw], corner_id[py_raw, px_raw + 1]
    bl_r, br_r = corner_id[py_raw + 1, px_raw], corner_id[py_raw + 1, px_raw + 1]
    quad_zf = np.stack([z_front[tl_r], z_front[tr_r], z_front[bl_r], z_front[br_r]], axis=-1)
    valid_q = (
        (~(corner_chasm[tl_r] | corner_chasm[tr_r] | corner_chasm[bl_r] | corner_chasm[br_r]))
        & ((quad_zf.max(axis=1) - quad_zf.min(axis=1)) <= 0.045)
    )
    if not valid_q.any():
        return vertices, faces, 0
    patch_mask_clean = np.zeros_like(patch_mask)
    patch_mask_clean[py_raw[valid_q], px_raw[valid_q]] = True
    patch_mask = patch_mask_clean
    n_hole_px = int((hole_mask & patch_mask).sum())
    if n_hole_px == 0:
        return vertices, faces, 0
    py, px = np.nonzero(patch_mask)
    tl, tr, bl, br = corner_id[py, px], corner_id[py, px + 1], corner_id[py + 1, px], corner_id[py + 1, px + 1]
    tri_groups = [
        np.stack([tl, bl, br], axis=-1),
        np.stack([tl, br, tr], axis=-1),
        np.stack([tl + n_c, br + n_c, bl + n_c], axis=-1),
        np.stack([tl + n_c, tr + n_c, br + n_c], axis=-1),
    ]
    for mask_e, a_e, b_e in (
        ((py == 0) | (~patch_mask[np.maximum(0, py - 1), px]), tl, tr),
        ((py == R - 1) | (~patch_mask[np.minimum(R - 1, py + 1), px]), br, bl),
        ((px == R - 1) | (~patch_mask[py, np.minimum(R - 1, px + 1)]), tr, br),
        ((px == 0) | (~patch_mask[py, np.maximum(0, px - 1)]), bl, tl),
    ):
        if mask_e.any():
            ae, be = a_e[mask_e], b_e[mask_e]
            tri_groups.append(np.stack([ae, be, be + n_c], axis=-1))
            tri_groups.append(np.stack([ae, be + n_c, ae + n_c], axis=-1))

    patch_f_np = np.concatenate(tri_groups, axis=0).astype(np.int32)
    base_v = int(vertices.shape[0])
    patch_v_t = torch.from_numpy(patch_v_np).to(device=vertices.device, dtype=vertices.dtype)
    patch_f_t = torch.from_numpy(patch_f_np + base_v).to(device=faces.device, dtype=faces.dtype)
    return torch.cat([vertices, patch_v_t], dim=0), torch.cat([faces, patch_f_t], dim=0), n_hole_px


def _clip_rear_view_phantom_overhang(views: List[Image.Image]) -> List[Image.Image]:
    try:
        if len(views) >= 3:
            from scipy import ndimage

            v0 = views[0].convert("RGBA")
            v2 = views[2].convert("RGBA")
            W2, H2 = v2.size
            v0_match = v0.resize((W2, H2), Image.Resampling.BILINEAR) if v0.size != (W2, H2) else v0
            a0 = np.array(v0_match)[..., 3] > 24
            arr2 = np.array(v2, dtype=np.uint8)
            a2 = arr2[..., 3] > 24
            rad = max(8, int(round(0.014 * W2)))
            front_mirror = np.fliplr(a0)
            if bool(front_mirror.any()):
                dil_front_mirror = ndimage.distance_transform_edt(~front_mirror) <= float(rad)
                overhang = a2 & (~dil_front_mirror)
                fg2 = int(a2.sum())
                ov_px = int(overhang.sum())
                if fg2 > 0 and 0 < ov_px < int(0.12 * fg2):
                    arr2[overhang] = 0
                    views = list(views)
                    views[2] = Image.fromarray(arr2)
    except Exception:  # noqa: BLE001
        pass
    return views


def _align_side_profiles_projective_consistency(views: List[Image.Image]) -> List[Image.Image]:
    if len(views) != 4 or views[1].size != views[3].size:
        return views
    W, H = views[1].size
    if W != H or W < 256:
        return views
    try:
        from scipy import ndimage

        def _fg_mask(im: Image.Image) -> np.ndarray:
            arr = np.array(im.convert("RGBA"), dtype=np.uint8)
            return (arr[..., 3] >= 128) if int((arr[..., 3] < 240).sum()) > 1000 else (arr[..., :3].min(axis=2) < 244)

        a1, a3 = _fg_mask(views[1]), _fg_mask(views[3])
        ys1, xs1 = np.nonzero(a1)
        ys3, xs3 = np.nonzero(a3)
        if ys1.size == 0 or ys3.size == 0:
            return views
        w_full1, h_full1 = int(xs1.max() - xs1.min() + 1), int(ys1.max() - ys1.min() + 1)
        w_full3, h_full3 = int(xs3.max() - xs3.min() + 1), int(ys3.max() - ys3.min() + 1)
        if h_full1 < int(0.15 * H) or h_full3 < int(0.15 * H) or (w_full1 / max(1, h_full1)) > 0.65 or (w_full3 / max(1, h_full3)) > 0.65:
            return views

        s_close = np.ones((1, max(3, int(round(0.003 * W)))), dtype=bool)
        a1_c, a3_c = ndimage.binary_closing(a1, structure=s_close), ndimage.binary_closing(a3, structure=s_close)
        raw_delta = np.full(H, np.nan, dtype=np.float32)
        min_w = max(16.0, 0.03 * float(W))
        for y in range(H):
            x1, x3 = np.flatnonzero(a1_c[y]), np.flatnonzero(a3_c[y])
            if float(x1.size) < min_w or float(x3.size) < min_w:
                continue
            span1, span3 = float(x1[-1] - x1[0] + 1), float(x3[-1] - x3[0] + 1)
            if (float(x1.size) / span1) < 0.84 or (float(x3.size) / span3) < 0.84:
                continue
            ratio = span1 / span3
            if 0.78 <= ratio <= 1.28:
                raw_delta[y] = 0.5 * float(x1[0] + x1[-1]) + 0.5 * float(x3[0] + x3[-1]) - float(W - 1)

        valid_y = np.flatnonzero(~np.isnan(raw_delta))
        if valid_y.size < max(16, int(0.60 * min(h_full1, h_full3))):
            return views
        ys = np.arange(H, dtype=np.float32)
        interp_delta = np.interp(ys, valid_y.astype(np.float32), raw_delta[valid_y])
        dist_out = np.maximum(0.0, np.maximum(float(valid_y[0]) - ys, ys - float(valid_y[-1])))
        med = float(np.median(raw_delta[valid_y]))
        interp_delta = med + (interp_delta - med) * np.exp(-0.5 * ((dist_out / (0.04 * float(H))) ** 2))
        smooth_delta = ndimage.gaussian_filter1d(interp_delta, sigma=0.045 * float(H), mode="nearest")
        eff = np.sign(smooth_delta) * np.maximum(0.0, np.abs(smooth_delta) - 0.005 * float(W))
        max_neg = min(0.035 * float(W), max(0.0, min(float(xs1.min()), float(xs3.min())) - 12.0))
        max_pos = min(0.035 * float(W), max(0.0, float(W - 13) - max(float(xs1.max()), float(xs3.max()))))
        dx = np.clip(-0.5 * eff, -max_neg, max_pos).astype(np.float32)
        for y in range(1, H):
            dx[y] = min(float(dx[y - 1]) + 0.075, max(float(dx[y - 1]) - 0.075, float(dx[y])))
        for y in range(H - 2, -1, -1):
            dx[y] = min(float(dx[y + 1]) + 0.075, max(float(dx[y + 1]) - 0.075, float(dx[y])))
        if float(np.max(np.abs(dx))) < 1.5:
            return views

        def _shift_rows_premult(im: Image.Image, dx_arr: np.ndarray) -> Image.Image:
            arr = np.array(im.convert("RGBA"), dtype=np.float32)
            a = arr[..., 3:4] / 255.0
            premult = np.concatenate([arr[..., :3] * a, arr[..., 3:4]], axis=-1)
            src_x = np.arange(W, dtype=np.float32)[None, :] - dx_arr[:, None]
            x0 = np.floor(src_x).astype(np.int32)
            t = (src_x - x0)[..., None]
            x1 = x0 + 1
            m0, m1 = (x0 >= 0) & (x0 < W), (x1 >= 0) & (x1 < W)
            row_idx = np.arange(H, dtype=np.int32)[:, None]
            interp = premult[row_idx, np.clip(x0, 0, W - 1)] * m0[..., None] * (1.0 - t) + premult[row_idx, np.clip(x1, 0, W - 1)] * m1[..., None] * t
            alpha_out = np.clip(interp[..., 3:4], 0.0, 255.0)
            rgb_out = np.where(alpha_out > 1e-3, interp[..., :3] * (255.0 / np.maximum(alpha_out, 1e-3)), 0.0)
            return Image.fromarray(np.clip(np.rint(np.concatenate([rgb_out, alpha_out], axis=-1)), 0, 255).astype(np.uint8), mode="RGBA")

        return [views[0], _shift_rows_premult(views[1], dx), views[2], _shift_rows_premult(views[3], dx)]
    except Exception:  # noqa: BLE001
        return views


def _canonicalize_mv_views(rgba_views: List[Image.Image]) -> List[Image.Image]:
    if len(rgba_views) != 4:
        return rgba_views
    views = list(rgba_views)
    try:
        W, H = 128, 128
        arrs = [np.array(im.convert("RGBA").resize((W, H), Image.Resampling.BILINEAR)) for im in views]
        masks = [(a[..., 3] >= 128) if int((a[..., 3] < 128).sum()) > 200 else (a[..., :3].min(axis=2) < 244) for a in arrs]
        feats = []
        for a in arrs:
            rgb = a[..., :3].astype(np.float32)
            chrom = rgb / (rgb.sum(axis=2, keepdims=True) + 45.0) * 255.0
            vgrad = np.zeros_like(rgb)
            vgrad[1:-1] = np.abs(rgb[2:] - rgb[:-2]) * 0.6
            feats.append(np.concatenate([rgb * 0.35, chrom * 0.55, vgrad * 0.25], axis=2))

        def _find_core_col(m: np.ndarray, rad: int, hint_x: Optional[int] = None, max_dev: int = 16) -> int:
            h_m, w_m = m.shape
            occ = m.astype(np.int32).sum(axis=0)
            best_x, best_s = w_m // 2, -1
            margin = max(2, w_m // 16)
            for xx in range(margin, w_m - margin):
                if hint_x is not None and abs(xx - hint_x) > max_dev:
                    continue
                s_val = int(occ[max(0, xx - rad) : min(w_m, xx + rad + 1)].sum())
                if s_val > best_s:
                    best_s, best_x = s_val, xx
            return best_x

        core_x0 = _find_core_col(masks[0], rad=5)
        core_x2 = _find_core_col(masks[2], rad=5, hint_x=(W - 1 - core_x0), max_dev=16)
        as_is_cost, swapped_cost = 0.0, 0.0
        for y in range(6, W - 6):
            xs = [np.where(m[y])[0] for m in masks]
            if any(len(x) < 4 for x in xs):
                continue
            f_v = feats[0][y, xs[0][max(0, int(len(xs[0]) * 0.28)) : max(1, int(math.ceil(len(xs[0]) * 0.72)))]].mean(axis=0)
            b_v = feats[2][y, xs[2][max(0, int(len(xs[2]) * 0.28)) : max(1, int(math.ceil(len(xs[2]) * 0.72)))]].mean(axis=0)
            fb_diff = float(np.linalg.norm(f_v - b_v))
            half_c = max(3, min(10, int(round(0.16 * min(len(xs[0]), len(xs[2]))))))
            c0_fg = xs[0][(xs[0] >= core_x0 - half_c) & (xs[0] <= core_x0 + half_c)]
            c2_fg = xs[2][(xs[2] >= core_x2 - half_c) & (xs[2] <= core_x2 + half_c)]
            if len(c0_fg) >= 3 and len(c2_fg) >= 3:
                f_core, b_core = feats[0][y, c0_fg].mean(axis=0), feats[2][y, c2_fg].mean(axis=0)
                if float(np.linalg.norm(f_core - b_core)) > fb_diff:
                    f_v, b_v, fb_diff = f_core, b_core, float(np.linalg.norm(f_core - b_core))
            if fb_diff <= 5.0:
                continue
            k1 = max(2, int(round(len(xs[1]) * 0.28)))
            k3 = max(2, int(round(len(xs[3]) * 0.28)))
            q1_l, q1_r = feats[1][y, xs[1][:k1]].mean(axis=0), feats[1][y, xs[1][-k1:]].mean(axis=0)
            q3_l, q3_r = feats[3][y, xs[3][:k3]].mean(axis=0), feats[3][y, xs[3][-k3:]].mean(axis=0)
            wt = (fb_diff - 5.0) ** 2
            as_is_cost += float(np.linalg.norm(q1_l - f_v) + np.linalg.norm(q1_r - b_v) + np.linalg.norm(q3_r - f_v) + np.linalg.norm(q3_l - b_v)) * wt
            swapped_cost += float(np.linalg.norm(q1_r - f_v) + np.linalg.norm(q1_l - b_v) + np.linalg.norm(q3_l - f_v) + np.linalg.norm(q3_r - b_v)) * wt

        px_ratio = swapped_cost / max(1e-6, as_is_cost) if as_is_cost > 0 else 1.0
        dino_delta: Optional[float] = None
        if _SHARED_DINO_REF is not None and torch.cuda.is_available():
            try:
                dev = next(_SHARED_DINO_REF.parameters()).device
                mean_t = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
                std_t = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
                batch_imgs, masks32 = [], []
                for im in views:
                    im512 = im.convert("RGBA").resize((512, 512), Image.Resampling.BILINEAR)
                    np512 = np.array(im512, dtype=np.float32) / 255.0
                    a512 = np512[..., 3:4]
                    batch_imgs.append(torch.from_numpy(np512[..., :3] * a512 + (1.0 - a512)).permute(2, 0, 1))
                    masks32.append(np.array(im512.getchannel(3).resize((32, 32), Image.Resampling.NEAREST)) > 128)
                inp_t = (torch.stack(batch_imgs, dim=0).to(dev) - mean_t) / std_t
                with torch.inference_mode():
                    out_d = _SHARED_DINO_REF(pixel_values=inp_t).last_hidden_state
                sp_tokens = F.normalize(out_d[:, -1024:, :].reshape(4, 32, 32, -1), dim=-1).cpu()
                core_d0 = _find_core_col(masks32[0], rad=1)
                core_d2 = _find_core_col(masks32[2], rad=1, hint_x=(31 - core_d0), max_dev=4)
                sim_asis, sim_swap, n_rows = 0.0, 0.0, 0
                for r in range(3, 29):
                    xs_d = [np.where(masks32[i][r])[0] for i in range(4)]
                    if any(len(x) < 2 for x in xs_d):
                        continue
                    c0d = core_d0 if bool(masks32[0][r, core_d0]) else int(xs_d[0][len(xs_d[0]) // 2])
                    c2d = core_d2 if bool(masks32[2][r, core_d2]) else int(xs_d[2][len(xs_d[2]) // 2])
                    f_tok = F.normalize(sp_tokens[0, r, max(0, c0d - 1) : min(32, c0d + 2)].mean(0), dim=0)
                    b_tok = F.normalize(sp_tokens[2, r, max(0, c2d - 1) : min(32, c2d + 2)].mean(0), dim=0)
                    if float((f_tok * b_tok).sum()) > 0.88:
                        continue
                    q1_lt, q1_rt = F.normalize(sp_tokens[1, r, xs_d[1][:2]].mean(0), dim=0), F.normalize(sp_tokens[1, r, xs_d[1][-2:]].mean(0), dim=0)
                    q3_lt, q3_rt = F.normalize(sp_tokens[3, r, xs_d[3][:2]].mean(0), dim=0), F.normalize(sp_tokens[3, r, xs_d[3][-2:]].mean(0), dim=0)
                    sim_asis += float((q1_lt * f_tok).sum() + (q1_rt * b_tok).sum() + (q3_rt * f_tok).sum() + (q3_lt * b_tok).sum())
                    sim_swap += float((q1_rt * f_tok).sum() + (q1_lt * b_tok).sum() + (q3_lt * f_tok).sum() + (q3_rt * b_tok).sum())
                    n_rows += 1
                if n_rows > 0:
                    dino_delta = (sim_asis - sim_swap) / float(n_rows)
            except Exception:  # noqa: BLE001
                pass

        should_swap = ((px_ratio < 0.86 and dino_delta <= 0.02) or (px_ratio < 1.08 and dino_delta < -0.03)) if dino_delta is not None else (px_ratio < 0.86)
        if should_swap:
            views = [views[0], views[3], views[2], views[1]]
    except Exception:  # noqa: BLE001
        pass

    views = _align_side_profiles_projective_consistency(views)
    views = _clip_rear_view_phantom_overhang(views)
    return views


def _build_mv_bundle(rgba_views: List[Image.Image], transforms_override: Optional[List[Any]] = None) -> Dict[str, Any]:
    v_count = len(rgba_views)
    if not transforms_override and v_count == 4:
        rgba_views = [rgba_views[0], rgba_views[0], rgba_views[1], rgba_views[2], rgba_views[3]]
        v_count = 5
        mats = [CANONICAL_TRANSFORMS_4[0], CANONICAL_TRANSFORMS_4[0], CANONICAL_TRANSFORMS_4[1], CANONICAL_TRANSFORMS_4[2], CANONICAL_TRANSFORMS_4[3]]
    elif transforms_override and len(transforms_override) >= v_count:
        mats = transforms_override[:v_count]
    elif v_count == 2:
        mats = [CANONICAL_TRANSFORMS_4[0], CANONICAL_TRANSFORMS_4[2]]
    elif v_count == 3:
        mats = [CANONICAL_TRANSFORMS_4[0], CANONICAL_TRANSFORMS_4[1], CANONICAL_TRANSFORMS_4[3]]
    else:
        mats = CANONICAL_TRANSFORMS_4[:v_count]

    transform_matrix = torch.tensor(mats, dtype=torch.float32)[None]
    camera_angle_x = torch.tensor([CANONICAL_CAMERA_ANGLE_X] * v_count, dtype=torch.float32)[None]
    camera_distance = torch.norm(transform_matrix[:, :, :3, 3], dim=-1)
    images = {sz: torch.stack([_to_cond_tensor(im, sz, lift_black_floor=False) for im in rgba_views], dim=0)[None] for sz in (512, 1024)}
    geom_images = {sz: torch.stack([_to_cond_tensor(im, sz, lift_black_floor=True) for im in rgba_views], dim=0)[None] for sz in (512, 1024)}
    return {
        "images": images,
        "geom_images": geom_images,
        "camera_angle_x": camera_angle_x,
        "camera_distance": camera_distance,
        "transform_matrix": transform_matrix,
        "mesh_scale": 1.0,
        "view_names": [f"view_{i}" for i in range(v_count)],
    }


def _activate_mv_flow(mv_pipe: Any, active_key: str) -> None:
    if not _should_offload():
        return
    all_shape_keys = ("sparse_structure_flow_model", "shape_slat_flow_model_512", "shape_slat_flow_model_1024")
    inactive = tuple(k for k in all_shape_keys if k != active_key)
    _move_modules(mv_pipe, inactive, (), "cpu")
    gc.collect()
    torch.cuda.empty_cache()
    _move_modules(mv_pipe, (active_key,), (), "cuda")


@torch.no_grad()
def _run_mv_turbo_hq(
    mv_pipe: Any,
    rgba_views: List[Image.Image],
    raw_transforms: Any,
    glb_path: str,
    seed: int,
    decimation_target: int,
    texture_size: int,
    skip_texture: bool,
    max_tokens: int,
    ss_params: Dict[str, Any],
    shape_params: Dict[str, Any],
    tex_params: Dict[str, Any],
    req_opts: Dict[str, Any],
) -> Dict[str, Any]:
    from pixal3d.modules.sparse import SparseTensor
    from sprint3d.export.glb import export_glb
    from sprint3d.mesh import bake, tiled_path
    from sprint3d.mesh.bvh import bvh_class
    from sprint3d.mesh.simplify import mesh_module
    from sprint3d.runtime.timing import StageTimer
    from sprint3d.stages import texture as s3d_texture

    timer = StageTimer()
    stats: Dict[str, Any] = {}
    prev_opts = getattr(_REQ_CTX, "opts", None)
    _REQ_CTX.opts = req_opts
    _restore_mv_for_shape_stage(mv_pipe)

    try:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        req_started = time.perf_counter()

        def _prep_mv():
            is_can4 = len(rgba_views) == 4 and (
                not raw_transforms
                or (
                    isinstance(raw_transforms, list)
                    and len(raw_transforms) == 4
                    and float(np.max(np.abs(np.asarray(raw_transforms, dtype=np.float32) - np.asarray(CANONICAL_TRANSFORMS_4, dtype=np.float32)))) < 1e-3
                )
            )
            if is_can4 or not raw_transforms:
                v_clean = _canonicalize_mv_views(rgba_views)
                t_arg = None
                mv_front_512 = v_clean[0].convert("RGBA").resize((512, 512), Image.Resampling.BILINEAR)
                mv_front_cam = {"camera_angle_x": CANONICAL_CAMERA_ANGLE_X, "distance": CANONICAL_RADIUS, "mesh_scale": 1.0}
                req_opts["silhouette_rgba"] = mv_front_512
                req_opts["silhouette_camera_params"] = mv_front_cam
            else:
                v_clean = _clip_rear_view_phantom_overhang(_align_side_profiles_projective_consistency(rgba_views))
                t_arg = raw_transforms
            return v_clean, _build_mv_bundle(v_clean, t_arg)

        rgba_views_aligned, mv_bundle = timer.timed("preprocess_s", _prep_mv)
        req_opts["aligned_mv_views"] = rgba_views_aligned
        dev = mv_pipe.device
        cam_angle_x = mv_bundle["camera_angle_x"]
        cam_dist = mv_bundle["camera_distance"]
        mesh_scale = mv_bundle["mesh_scale"]

        # Stage 1: Sparse Structure 64^3 -> 32^3
        _activate_mv_flow(mv_pipe, "sparse_structure_flow_model")
        cond_ss = timer.timed(
            "ss_condition_s",
            lambda: mv_pipe.get_proj_cond_ss([mv_bundle], camera_angle_x=cam_angle_x, distance=cam_dist, mesh_scale=mesh_scale),
        )
        torch.manual_seed(seed)
        ss_flow = mv_pipe.models["sparse_structure_flow_model"]

        def _ss_roll():
            noise = torch.randn(1, ss_flow.in_channels, ss_flow.resolution, ss_flow.resolution, ss_flow.resolution, device=dev)
            merged = {**mv_pipe.sparse_structure_sampler_params, **ss_params}
            ctx = s3d_texture.texture_projection_reuse(ss_flow, max_bytes=320 * 1024**2)
            with ctx:
                return mv_pipe.sparse_structure_sampler.sample(ss_flow, noise, **cond_ss, **merged, verbose=False).samples

        z_s = timer.timed("ss_rollout_s", _ss_roll)

        def _ss_dec():
            decoded = mv_pipe.models["sparse_structure_decoder"](z_s) > 0
            try:
                arr = decoded[:, 0].detach().cpu().numpy().astype(bool)
                cleaned_b, d_vox = _clean_occupancy_grid_3d(arr[0], max_hole_area=9, min_component_voxels=8)
                sil_delta = 0
                if req_opts.get("silhouette_rgba") is not None and req_opts.get("silhouette_camera_params") is not None:
                    cleaned_b, sil_delta = _enforce_stage1_silhouette_solid(
                        cleaned_b,
                        np.array(req_opts["silhouette_rgba"])[:, :, 3],
                        req_opts["silhouette_camera_params"],
                    )
                arr[0] = cleaned_b
                decoded = torch.from_numpy(arr[:, None]).to(device=decoded.device, dtype=torch.bool)
                req_opts.setdefault("hq_diagnostics", {})["stage1_voxel_delta"] = int(d_vox + sil_delta)
            except Exception as exc:  # noqa: BLE001
                print(f"[sprint3d-mv] Stage-1 cleanup notice: {exc}", flush=True)
            ratio = int(decoded.shape[2]) // 32
            if ratio > 1:
                decoded = F.max_pool3d(decoded.float(), ratio, ratio, 0) > 0.5
            return torch.argwhere(decoded)[:, [0, 2, 3, 4]].int()

        ss_coords = timer.timed("ss_decode_support_s", _ss_dec)
        if int(ss_coords.shape[0]) == 0:
            raise RuntimeError("MV sparse structure is empty")
        stats["ss_tokens"] = int(ss_coords.shape[0])
        del cond_ss, z_s
        torch.cuda.empty_cache()

        # Stage 2: Coarse Shape 512
        _activate_mv_flow(mv_pipe, "shape_slat_flow_model_512")
        cond_lr = timer.timed(
            "lr_condition_s",
            lambda: mv_pipe.get_proj_cond_shape(
                mv_pipe.image_cond_model_shape_512, [mv_bundle], ss_coords, camera_angle_x=cam_angle_x, distance=cam_dist, mesh_scale=mesh_scale
            ),
        )
        flow_512 = mv_pipe.models["shape_slat_flow_model_512"]

        def _lr_roll():
            noise_lr = SparseTensor(feats=torch.randn(ss_coords.shape[0], flow_512.in_channels, device=dev), coords=ss_coords)
            merged = {**mv_pipe.shape_slat_sampler_params, **shape_params}
            kv_ctx = _SPARSE_FLOW_KV_SCOPE_FN(flow_512, ss_coords) if _SPARSE_FLOW_KV_SCOPE_FN else contextlib.nullcontext()
            with kv_ctx:
                return mv_pipe.shape_slat_sampler.sample(flow_512, noise_lr, **cond_lr, **merged, verbose=False).samples

        lr_slat = timer.timed("lr_rollout_s", _lr_roll)
        std_lr = torch.tensor(mv_pipe.shape_slat_normalization["std"], device=dev, dtype=torch.float32)[None]
        mean_lr = torch.tensor(mv_pipe.shape_slat_normalization["mean"], device=dev, dtype=torch.float32)[None]
        lr_slat = SparseTensor(feats=lr_slat.feats.float() * std_lr + mean_lr, coords=lr_slat.coords)
        del cond_lr
        torch.cuda.empty_cache()

        # Stage 3a: Upsample 512 -> 1536 cascade support
        def _hr_sup():
            hr_c = mv_pipe.models["shape_slat_decoder"].upsample(lr_slat, upsample_times=4)
            act_res = 1536
            while True:
                g_res = act_res // 16
                q_c = torch.cat([hr_c[:, :1], ((hr_c[:, 1:] + 0.5) / 512.0 * g_res).int()], dim=1)
                u_c = q_c.unique(dim=0)
                if u_c.shape[0] < max_tokens or act_res == 1024:
                    return u_c.int(), act_res
                act_res -= 128

        hr_coords_unique, actual_hr_res = timer.timed("hr_upsample_support_s", _hr_sup)
        actual_grid_res = actual_hr_res // 16
        stats["hr_tokens"] = int(hr_coords_unique.shape[0])
        stats["resolution"] = int(actual_hr_res)
        del lr_slat
        torch.cuda.empty_cache()

        # Stage 3b: Fine Shape 1024/1536
        _activate_mv_flow(mv_pipe, "shape_slat_flow_model_1024")
        cond_hr = timer.timed(
            "hr_condition_s",
            lambda: mv_pipe.get_proj_cond_shape(
                mv_pipe.image_cond_model_shape_1024,
                [mv_bundle],
                hr_coords_unique,
                camera_angle_x=cam_angle_x,
                distance=cam_dist,
                mesh_scale=mesh_scale,
                grid_resolution_override=actual_grid_res,
            ),
        )
        flow_1024 = mv_pipe.models["shape_slat_flow_model_1024"]

        def _hr_roll():
            noise_hr = SparseTensor(feats=torch.randn(hr_coords_unique.shape[0], flow_1024.in_channels, device=dev), coords=hr_coords_unique)
            merged = {**mv_pipe.shape_slat_sampler_params, **shape_params}
            kv_ctx = _SPARSE_FLOW_KV_SCOPE_FN(flow_1024, hr_coords_unique) if _SPARSE_FLOW_KV_SCOPE_FN else contextlib.nullcontext()
            with kv_ctx:
                return mv_pipe.shape_slat_sampler.sample(flow_1024, noise_hr, **cond_hr, **merged, verbose=False).samples

        hr_slat = timer.timed("hr_rollout_s", _hr_roll)
        std_s = torch.tensor(mv_pipe.shape_slat_normalization["std"], device=dev, dtype=torch.float32)[None]
        mean_s = torch.tensor(mv_pipe.shape_slat_normalization["mean"], device=dev, dtype=torch.float32)[None]
        shape_slat = SparseTensor(feats=hr_slat.feats.float() * std_s + mean_s, coords=hr_slat.coords)
        del cond_hr, hr_slat, hr_coords_unique

        # Offload all 3 shape flow models to CPU before decode_shape_slat + CelloCut 1024 + 4K bake (~23 GiB free VRAM!)
        if _should_offload():
            _move_modules(
                mv_pipe,
                ("sparse_structure_flow_model", "shape_slat_flow_model_512", "shape_slat_flow_model_1024"),
                (),
                "cpu",
            )
        torch.cuda.empty_cache()

        # Stage 4: Optional Tex 1024 BEFORE decode_shape_slat (avoids 5.5 GiB `subs` + 1.8 GiB `gpu_ctx` overlap!),
        # followed by decode_shape_slat -> immediate `decode_tex_slat` (`del subs` right away) -> TURBO HQ v8 CelloCut 1024
        prep_timings: Dict[str, Any] = {}
        mesh_mod = mesh_module(False)
        bvh_cls = bvh_class(True)

        if skip_texture:
            meshes, subs = timer.timed("shape_decode_s", lambda: mv_pipe.decode_shape_slat(shape_slat, actual_hr_res))
            if isinstance(subs, list):
                for _sub in subs:
                    if hasattr(_sub, "clear_spatial_cache"):
                        _sub.clear_spatial_cache()
                subs.clear()
            del subs
            if hasattr(shape_slat, "clear_spatial_cache"):
                shape_slat.clear_spatial_cache()
            del shape_slat
            torch.cuda.empty_cache()

            if len(meshes) != 1:
                raise RuntimeError(f"expected 1 decoded MV mesh, got {len(meshes)}")
            source_mesh = meshes[0]
            timer.timed("shape_fill_holes_s", source_mesh.fill_holes)
            stats["source_vertices"] = int(source_mesh.vertices.shape[0])
            stats["source_faces"] = int(source_mesh.faces.shape[0])
            span_started = time.perf_counter()

            import trimesh
            import trimesh.visual

            gpu_ctx = timer.timed(
                "glb_gpu_phase_s",
                lambda: bake.geometry_gpu_phase(
                    source_mesh.vertices,
                    source_mesh.faces,
                    actual_hr_res,
                    decimation_target,
                    0,
                    mesh_module=mesh_mod,
                    bvh_cls=bvh_cls,
                    remesh_divisor=1,
                    fast_simplify=False,
                    gpu_charts=True,
                    timings=prep_timings,
                ),
            )

            def _finish_mv_clay():
                cm_fin = gpu_ctx["mesh"]
                n_gpu_loc = None
                if hasattr(cm_fin, "compute_vertex_normals") and hasattr(cm_fin, "read_vertex_normals"):
                    try:
                        cm_fin.compute_vertex_normals()
                        n_gpu_loc = cm_fin.read_vertex_normals()
                    except Exception:  # noqa: BLE001
                        n_gpu_loc = None
                v_g, f_g = cm_fin.read()
                v_np = v_g.detach().cpu().numpy().astype(np.float32, copy=True)
                f_np = f_g.detach().cpu().numpy().astype(np.int32, copy=True)
                n_np = n_gpu_loc.detach().cpu().numpy().astype(np.float32, copy=True) if n_gpu_loc is not None else None
                v_np[:, 1], v_np[:, 2] = v_np[:, 2].copy(), -v_np[:, 1].copy()
                if n_np is not None and n_np.shape == v_np.shape:
                    n_np[:, 1], n_np[:, 2] = n_np[:, 2].copy(), -n_np[:, 1].copy()
                clay_mat = trimesh.visual.material.PBRMaterial(
                    baseColorFactor=np.array([188, 196, 208, 255], dtype=np.uint8),
                    metallicFactor=0.06,
                    roughnessFactor=0.44,
                    alphaMode="OPAQUE",
                    doubleSided=True,
                )
                um = trimesh.Trimesh(
                    vertices=v_np,
                    faces=f_np,
                    vertex_normals=n_np,
                    process=False,
                    visual=trimesh.visual.TextureVisuals(material=clay_mat),
                )
                if n_np is None:
                    _ = um.vertex_normals
                return um

            output = timer.timed("glb_finish_s", _finish_mv_clay)
            timer.record("to_glb_s", time.perf_counter() - span_started)
            del meshes, source_mesh, gpu_ctx
        else:
            span_started = time.perf_counter()
            cond_tex = timer.timed(
                "tex_condition_s",
                lambda: mv_pipe.get_proj_cond_shape(
                    mv_pipe.image_cond_model_tex_1024,
                    [mv_bundle],
                    shape_slat.coords,
                    camera_angle_x=cam_angle_x,
                    distance=cam_dist,
                    mesh_scale=mesh_scale,
                    grid_resolution_override=actual_grid_res,
                ),
            )
            tex_flow = mv_pipe.models["tex_slat_flow_model_1024"]

            def _tex_roll():
                merged_tex = {**mv_pipe.tex_slat_sampler_params, **tex_params}
                kv_ctx = _SPARSE_FLOW_KV_SCOPE_FN(tex_flow, shape_slat.coords) if _SPARSE_FLOW_KV_SCOPE_FN else contextlib.nullcontext()
                with kv_ctx:
                    return mv_pipe.sample_tex_slat(cond_tex, tex_flow, shape_slat, merged_tex)

            tex_slat = timer.timed("tex_rollout_s", _tex_roll)
            del cond_tex
            torch.cuda.empty_cache()

            t_sdec0 = time.perf_counter()
            meshes, subs = timer.timed("shape_decode_s", lambda: mv_pipe.decode_shape_slat(shape_slat, actual_hr_res))
            if hasattr(shape_slat, "clear_spatial_cache"):
                shape_slat.clear_spatial_cache()
            del shape_slat
            torch.cuda.empty_cache()

            if len(meshes) != 1:
                raise RuntimeError(f"expected 1 decoded MV mesh, got {len(meshes)}")
            source_mesh = meshes[0]
            timer.timed("shape_fill_holes_s", source_mesh.fill_holes)
            shape_dec_span = time.perf_counter() - t_sdec0
            stats["source_vertices"] = int(source_mesh.vertices.shape[0])
            stats["source_faces"] = int(source_mesh.faces.shape[0])

            tex_voxels = timer.timed("tex_decode_s", lambda: mv_pipe.decode_tex_slat(tex_slat, subs))
            if isinstance(subs, list):
                for _sub in subs:
                    if hasattr(_sub, "clear_spatial_cache"):
                        _sub.clear_spatial_cache()
                subs.clear()
            if hasattr(tex_slat, "clear_spatial_cache"):
                tex_slat.clear_spatial_cache()
            del tex_slat, subs
            torch.cuda.empty_cache()

            launch_cfg = bake.fixed_bake_launch_config()
            with launch_cfg:
                gpu_ctx = timer.timed(
                    "glb_gpu_phase_s",
                    lambda: bake.geometry_gpu_phase(
                        source_mesh.vertices,
                        source_mesh.faces,
                        actual_hr_res,
                        decimation_target,
                        texture_size,
                        mesh_module=mesh_mod,
                        bvh_cls=bvh_cls,
                        remesh_divisor=1,
                        fast_simplify=False,
                        gpu_charts=True,
                        timings=prep_timings,
                    ),
                )
                del meshes, source_mesh
                torch.cuda.empty_cache()

                try:
                    uv = bake.geometry_uv_phase(gpu_ctx, prep_timings)
                except Exception as uv_exc:  # noqa: BLE001
                    print(f"[sprint3d-mv] GPU UV atlas notice ({uv_exc}), falling back to tiled xatlas", flush=True)
                    from sprint3d.mesh.tiled_path import compute_charts

                    cm_t = gpu_ctx["mesh"]
                    nv, nc, cvmap, cf, cvo, cfo = compute_charts(cm_t, fast=False)
                    gpu_ctx["new_vertices_cpu"] = nv.cpu()
                    gpu_ctx["chart_vertices"] = nv[cvmap].cpu()
                    gpu_ctx["chart_faces"] = cf.cpu()
                    gpu_ctx["chart_vmap"] = cvmap.cpu()
                    gpu_ctx["chart_vertex_offset"] = cvo.cpu()
                    gpu_ctx["chart_face_offset"] = cfo.cpu()
                    gpu_ctx["num_charts"] = nc
                    uv = tiled_path.uv_phase(gpu_ctx, prep_timings, fast_split_gather=True)

                geom = timer.timed("glb_finish_s", lambda: bake.geometry_finish(gpu_ctx, uv, prep_timings))
                voxel = tex_voxels[0]
                output, bake_timings = timer.timed(
                    "glb_bake_finalize_s",
                    lambda: bake.bake_and_finalize(
                        geom,
                        attr_volume=voxel.feats,
                        coords=voxel.coords[:, 1:],
                        attr_layout=mv_pipe.pbr_attr_layout,
                        on_texture=None,
                    ),
                )
                stats["bake_timings"] = bake_timings
                timer.record("to_glb_s", max(0.0, (time.perf_counter() - span_started) - shape_dec_span))
                del tex_voxels, voxel, gpu_ctx, uv, geom

        stats["output_vertices"] = int(len(output.vertices))
        stats["output_faces"] = int(len(output.faces))
        stats["mesh_timings"] = prep_timings
        timer.timed("export_s", lambda: export_glb(output, glb_path, lean=not skip_texture))
        timer.record("e2e_s", time.perf_counter() - req_started)
        stats["cuda_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        return {"timings": timer.summary(), "stats": stats}
    finally:
        _REQ_CTX.opts = prev_opts
        _restore_mv_for_shape_stage(mv_pipe)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


_NODE_POST_CLI = "/app/glb_postprocess_cli.cjs"
_NODE_DAEMON_LOCK = threading.Lock()
_NODE_DAEMON_PROC: Optional[subprocess.Popen] = None
_NODE_DAEMON_SEQ = 0


def _node_post_env() -> Dict[str, str]:
    env = {**os.environ}
    if os.path.isdir("/opt/glb-post/node_modules"):
        env["NODE_PATH"] = "/opt/glb-post/node_modules"
    return env


def _close_node_daemon_locked() -> None:
    global _NODE_DAEMON_PROC
    proc = _NODE_DAEMON_PROC
    _NODE_DAEMON_PROC = None
    if proc is None:
        return
    try:
        if proc.stdin is not None:
            proc.stdin.close()
    except Exception:  # noqa: BLE001
        pass
    try:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3)
    except Exception:  # noqa: BLE001
        pass


def _ensure_node_daemon_locked() -> subprocess.Popen:
    global _NODE_DAEMON_PROC
    if _NODE_DAEMON_PROC is not None and _NODE_DAEMON_PROC.poll() is None:
        return _NODE_DAEMON_PROC
    _close_node_daemon_locked()
    _NODE_DAEMON_PROC = subprocess.Popen(
        ["node", "--max-old-space-size=4096", _NODE_POST_CLI, "--daemon"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,
        text=True,
        encoding="utf-8",
        bufsize=1,
        env=_node_post_env(),
    )
    return _NODE_DAEMON_PROC


def _daemon_roundtrip_locked(payload: Dict[str, Any], timeout_s: float = 240.0) -> Dict[str, Any]:
    global _NODE_DAEMON_SEQ
    proc = _ensure_node_daemon_locked()
    if proc.stdin is None or proc.stdout is None:
        _close_node_daemon_locked()
        raise RuntimeError("Node daemon pipes unavailable")
    _NODE_DAEMON_SEQ += 1
    req_id = _NODE_DAEMON_SEQ
    req = {"id": req_id, **payload}
    proc.stdin.write(json.dumps(req) + "\n")
    proc.stdin.flush()

    line_holder: Dict[str, Any] = {}

    def _read_line() -> None:
        try:
            line_holder["line"] = proc.stdout.readline()  # type: ignore[union-attr]
        except BaseException as exc:  # noqa: BLE001
            line_holder["error"] = exc

    reader = threading.Thread(target=_read_line, name="node-daemon-read", daemon=True)
    reader.start()
    reader.join(timeout=timeout_s)
    if reader.is_alive():
        _close_node_daemon_locked()
        raise TimeoutError(f"Node GLB post-process daemon timed out after {timeout_s}s")
    if "error" in line_holder:
        _close_node_daemon_locked()
        raise line_holder["error"]
    raw_line = str(line_holder.get("line") or "").strip()
    if not raw_line:
        _close_node_daemon_locked()
        raise RuntimeError("Node GLB post-process daemon closed stdout unexpectedly")
    resp = json.loads(raw_line)
    if not isinstance(resp, dict) or not resp.get("ok"):
        err_msg = resp.get("error") if isinstance(resp, dict) else "invalid response"
        raise RuntimeError(f"Node GLB post-process daemon error: {err_msg}")
    return resp


def _warm_node_postprocess_daemon() -> bool:
    if not os.path.isfile(_NODE_POST_CLI):
        return False
    t0 = time.time()
    try:
        with _NODE_DAEMON_LOCK:
            _daemon_roundtrip_locked({"ping": True}, timeout_s=30.0)
        _BOOT_METRICS["node_daemon_warm"] = True
        _BOOT_METRICS["node_daemon_warm_sec"] = round(time.time() - t0, 2)
        return True
    except Exception as exc:  # noqa: BLE001
        _BOOT_METRICS["node_daemon_warm"] = False
        _BOOT_METRICS["node_daemon_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        print(f"[sprint3d] Notice: Node daemon warm-up skipped: {exc}", flush=True)
        return False


def _postprocess_via_warm_node(
    raw_glb_path: str,
    out_glb_path: str,
    views_dir: str,
    view_count: int,
    skip_texture: bool,
    timeout_s: float = 240.0,
) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(_NODE_POST_CLI):
        return None
    with _NODE_DAEMON_LOCK:
        resp = _daemon_roundtrip_locked(
            {
                "rawGlb": raw_glb_path,
                "outGlb": out_glb_path,
                "viewsDir": views_dir,
                "viewCount": int(view_count),
                "skipTexture": bool(skip_texture),
                "isPixal3D": True,
                "isPaint": False,
            },
            timeout_s=timeout_s,
        )
    return resp


def _run_node_glb_postprocess(
    raw_glb_path: str,
    workdir: str,
    rgba_views: Optional[List[Image.Image]],
    is_mv: bool,
    skip_texture: bool,
) -> Optional[Tuple[str, Optional[Dict[str, Any]], float]]:
    if not os.path.isfile(_NODE_POST_CLI):
        return None
    t_post = time.time()
    view_paths: List[str] = []
    if is_mv and not skip_texture and rgba_views:
        for vi, vim in enumerate(rgba_views[:4]):
            vp = os.path.join(workdir, f"v{vi}.png")
            vim.save(vp)
            view_paths.append(vp)
    out_glb_path = os.path.join(workdir, "model_final.glb")

    try:
        daemon_res = _postprocess_via_warm_node(
            raw_glb_path,
            out_glb_path,
            workdir,
            len(view_paths),
            skip_texture,
            timeout_s=240.0,
        )
        if daemon_res is not None and os.path.isfile(out_glb_path):
            return out_glb_path, daemon_res.get("stats"), round(time.time() - t_post, 2)
    except Exception as daemon_exc:  # noqa: BLE001
        print(f"[sprint3d] Notice: warm Node daemon fallback to one-shot CLI: {daemon_exc}", flush=True)

    job_json_path = os.path.join(workdir, "post_job.json")
    with open(job_json_path, "w", encoding="utf-8") as jf:
        json.dump(
            {
                "rawGlbPath": raw_glb_path,
                "outGlbPath": out_glb_path,
                "viewPaths": view_paths,
                "isPixal3D": True,
                "isPaint": False,
            },
            jf,
        )
    subprocess.run(
        ["node", "--max-old-space-size=4096", _NODE_POST_CLI, job_json_path],
        env=_node_post_env(),
        timeout=240,
        check=True,
    )
    with open(job_json_path + ".result.json", "r", encoding="utf-8") as rf:
        post_res = json.load(rf)
    return out_glb_path, post_res.get("stats"), round(time.time() - t_post, 2)


def _pick_workdir_parent() -> Optional[str]:
    shm_dir = "/dev/shm"
    try:
        if os.path.isdir(shm_dir) and os.access(shm_dir, os.W_OK | os.X_OK):
            if shutil.disk_usage(shm_dir).free >= 1024 * 1024 * 1024:
                return shm_dir
    except OSError:
        pass
    return None


def _set_lora_enabled(flow_model: Any, enabled: bool) -> None:
    if flow_model is None:
        return
    for mod in flow_model.modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and hasattr(mod, "enabled"):
            mod.enabled = bool(enabled)


@contextlib.contextmanager
def _request_runtime_scope(model: Any, req_levers: Any, req_sampling: Any, teacher_guidance: float, req_opts: Dict[str, Any]):
    from sprint3d.stages import structure as st_mod

    orig_config = model.config
    orig_levers = model.levers
    orig_tg = dict(st_mod.TEACHER_GUIDANCE)
    pipe = model.pipe
    orig_ss_p = dict(getattr(pipe, "sparse_structure_sampler_params", None) or {})
    orig_sh_p = dict(getattr(pipe, "shape_slat_sampler_params", None) or {})
    prev_opts = getattr(_REQ_CTX, "opts", None)

    _restore_for_shape_stage(model)
    try:
        _REQ_CTX.opts = req_opts
        model.levers = req_levers
        model.config = orig_config.replace(levers=req_levers, sampling=req_sampling)
        _set_lora_enabled(pipe.models.get("sparse_structure_flow_model"), req_levers.structure_student)
        _set_lora_enabled(pipe.models.get("shape_slat_flow_model_512"), req_levers.coarse_shape_student)
        _set_lora_enabled(pipe.models.get("shape_slat_flow_model_1024"), req_levers.fine_shape_student)
        _set_lora_enabled(pipe.models.get("tex_slat_flow_model_1024"), req_levers.texture_student)

        st_mod.TEACHER_GUIDANCE["guidance_strength"] = float(teacher_guidance)
        if getattr(pipe, "sparse_structure_sampler_params", None) is not None:
            pipe.sparse_structure_sampler_params["guidance_strength"] = float(teacher_guidance)
        if getattr(pipe, "shape_slat_sampler_params", None) is not None:
            pipe.shape_slat_sampler_params["guidance_strength"] = float(teacher_guidance)
        yield
    finally:
        _REQ_CTX.opts = prev_opts
        model.config = orig_config
        model.levers = orig_levers
        _set_lora_enabled(pipe.models.get("sparse_structure_flow_model"), True)
        _set_lora_enabled(pipe.models.get("shape_slat_flow_model_512"), True)
        _set_lora_enabled(pipe.models.get("shape_slat_flow_model_1024"), True)
        _set_lora_enabled(pipe.models.get("tex_slat_flow_model_1024"), True)
        st_mod.TEACHER_GUIDANCE.clear()
        st_mod.TEACHER_GUIDANCE.update(orig_tg)
        if getattr(pipe, "sparse_structure_sampler_params", None) is not None:
            pipe.sparse_structure_sampler_params.clear()
            pipe.sparse_structure_sampler_params.update(orig_ss_p)
        if getattr(pipe, "shape_slat_sampler_params", None) is not None:
            pipe.shape_slat_sampler_params.clear()
            pipe.shape_slat_sampler_params.update(orig_sh_p)
        _restore_for_shape_stage(model)


def warmup_on_boot() -> None:
    t0 = time.time()
    workdir = tempfile.mkdtemp(prefix="s3d_warm_")
    try:
        _warm_node_postprocess_daemon()
        path = os.path.join(workdir, "warm.png")
        _make_synthetic_warmup_rgba(512).save(path)
        m = load_model()
        with _request_runtime_scope(m, m.levers, m.config.sampling, 5.0, {"solid_remesh": False, "stage1_cleanup": False}):
            res = m.run(path, os.path.join(workdir, "warm.glb"), object_id="warmup", seed=DEFAULT_SEED, work_dir=workdir)
        _BOOT_METRICS["warmup_e2e_s"] = round(res["timings"]["e2e_s"], 2)
    except Exception as exc:  # noqa: BLE001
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
        "dimensionsMm": {"x": dims[0], "y": dims[1], "z": dims[2]},
        "volumeCm3": volume,
        "weightGramsPla": max(4, round(volume * 0.45 * 1.24)),
        "estimatedMinutes": max(20, round(volume * 2.1)),
    }


def _export_autotune_cache_b64() -> Optional[str]:
    try:
        import flex_gemm.utils as fg_utils

        fg_utils.save_autotune_cache(RUNTIME_AUTOTUNE_CACHE)
        with open(RUNTIME_AUTOTUNE_CACHE, "rb") as fh:
            return base64.b64encode(gzip.compress(fh.read())).decode("ascii")
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------------------------------------------------
# Handler
# --------------------------------------------------------------------------------------------------------------------
def handler(job: Dict[str, Any]) -> Dict[str, Any]:
    global _JOBS_SERVED
    t_start = time.time()
    inp = job.get("input") or {}
    job_id = job.get("id") or uuid.uuid4().hex
    _JOBS_SERVED += 1
    is_first_job = _JOBS_SERVED == 1

    if inp.get("warmup_only"):
        warm_mode = str(inp.get("warmup_mode") or os.environ.get("PRELOAD_PIPELINE_MODE", "mv")).strip().lower()
        if warm_mode == "mv" and _has_mv_weights():
            load_mv_pipeline()
        else:
            load_model()
        _warm_node_postprocess_daemon()
        out_warm: Dict[str, Any] = {
            "ok": True,
            "engine": "sprint3d_turbo_hq_v8",
            "warmed": True,
            "active_mode": "mv" if _MV_PIPE is not None else ("single" if _MODEL is not None else None),
            "is_first_job": is_first_job,
            "boot_metrics": _BOOT_METRICS,
            "elapsed_sec": round(time.time() - t_start, 2),
        }
        if inp.get("export_autotune_cache"):
            out_warm["autotune_cache_gz_base64"] = _export_autotune_cache_b64()
        return out_warm

    views_input = inp.get("views")
    is_mv = isinstance(views_input, list) and len(views_input) >= 2

    mode = str(inp.get("mode") or "hybrid_g5").strip().lower()
    if mode not in ("students_hq", "hybrid_fine_g5", "hybrid_g5", "stock"):
        mode = "hybrid_g5"
    is_stock = (mode == "stock") and not is_mv

    randomize_seed = bool(inp.get("randomize_seed", False))
    seed = random.randint(0, 2**31 - 1) if randomize_seed or inp.get("seed") is None else int(inp.get("seed", DEFAULT_SEED))
    seed_all_stages = bool(inp.get("seed_all_stages", (seed != DEFAULT_SEED) and not is_stock))
    raw_tex_size = int(inp.get("texture_size", DEFAULT_TEXTURE))
    skip_texture = bool(inp.get("skip_texture", False)) or raw_tex_size <= 0
    texture_size = 0 if skip_texture else max(512, min(4096, raw_tex_size))
    decimation_target = max(50_000, min(1_000_000, int(inp.get("decimation_target", DEFAULT_DECIMATION))))
    object_id = str(inp.get("object_id") or "obj")
    upload_url = str(inp.get("upload_url") or "").strip()
    public_glb_url = str(inp.get("public_glb_url") or "").strip() or None
    output_glb_path = str(inp.get("output_glb_path") or "").strip()
    save_raw_glb_path = str(inp.get("save_raw_glb_path") or "").strip()
    finalize_glb = bool(inp.get("finalize_glb", True))

    solid_remesh = bool(inp.get("solid_remesh", bool(inp.get("remesh", not is_stock))))
    stage1_cleanup = bool(inp.get("stage1_cleanup", not is_stock))
    heal_void_texels = bool(inp.get("heal_void_texels", not is_stock))
    explicit_max_tokens = inp.get("max_num_tokens") is not None
    default_max_tokens = 49_152 if (is_stock or is_mv) else 72_000
    upper_tok = 49_152 if (is_mv and _should_offload()) else 73_728
    max_tokens = max(24_576, min(upper_tok, int(inp.get("max_num_tokens", default_max_tokens))))

    workdir = tempfile.mkdtemp(prefix=f"sprint3d_{job_id}_", dir=_pick_workdir_parent())
    model: Any = None
    mv_pipe: Any = None
    rgba_views_for_post: Optional[List[Image.Image]] = None
    disabled_levers_list: List[str] = []

    try:
        glb_path = os.path.join(workdir, "model.glb")
        t_gen = time.time()
        torch.manual_seed(seed)

        if is_mv:
            with ThreadPoolExecutor(max_workers=4) as vpool:
                raw_views = list(vpool.map(load_input_image, [str(v) for v in views_input[:4]]))
            mv_sanitize = bool(inp.get("sanitize_cutout", False))
            rgba_views = [
                (_strip_cast_ground_shadow_rgba(_sanitize_cutout_rgba(v)) if mv_sanitize else _strip_cast_ground_shadow_rgba(v))
                if _has_alpha_cutout(v)
                else v
                for v in raw_views
            ]
            mv_pipe = load_mv_pipeline()
            mv_steps = max(4, min(30, int(inp.get("steps", inp.get("teacher_steps", 16)))))
            mv_tex_steps = max(4, min(20, int(inp.get("teacher_texture_steps", min(mv_steps, 12)))))
            mv_guidance = float(inp.get("mv_guidance", 7.5))
            ss_params: Dict[str, Any] = {"steps": mv_steps, "guidance_strength": mv_guidance, "guidance_rescale": 0.7, "rescale_t": 5.0}
            shape_params: Dict[str, Any] = {"steps": mv_steps, "guidance_strength": mv_guidance, "guidance_rescale": 0.5, "rescale_t": 3.0}
            tex_params: Dict[str, Any] = {"steps": mv_tex_steps, "guidance_strength": 1.0, "guidance_rescale": 0.0, "rescale_t": 3.0}
            if isinstance(inp.get("sparse_structure_sampler_params"), dict):
                ss_params.update(inp["sparse_structure_sampler_params"])
            if isinstance(inp.get("shape_slat_sampler_params"), dict):
                shape_params.update(inp["shape_slat_sampler_params"])
            if isinstance(inp.get("tex_slat_sampler_params"), dict):
                tex_params.update(inp["tex_slat_sampler_params"])

            enhance_front_mv = bool(inp.get("enhance_front_texture_mv", False)) and not skip_texture
            req_opts: Dict[str, Any] = {
                "mode": "mv_g75",
                "is_mv": True,
                "skip_texture": skip_texture,
                "lift_black_floor": True,
                "front_hi_rgba": rgba_views[0] if enhance_front_mv else None,
                "camera_params": {"camera_angle_x": CANONICAL_CAMERA_ANGLE_X, "distance": CANONICAL_RADIUS, "mesh_scale": 1.0} if enhance_front_mv else None,
                "enhance_front_texture": enhance_front_mv,
                "solid_remesh": solid_remesh,
                "remesh_band": float(inp.get("remesh_band", 0.60)),
                "remesh_project": float(inp.get("remesh_project", 0.70)),
                "remesh_fill": float(inp.get("remesh_fill", 3.5)),
                "dc_max_res": int(inp.get("dc_max_res", 1024)),
                "stage1_cleanup": stage1_cleanup,
                "heal_void_texels": heal_void_texels and not skip_texture,
                "opaque_alpha": True,
                "double_sided": True,
                "hq_diagnostics": {
                    "is_mv": True,
                    "view_count": len(rgba_views),
                    "mv_steps": mv_steps,
                    "skip_texture": skip_texture,
                },
            }
            try:
                result = _run_mv_turbo_hq(
                    mv_pipe,
                    rgba_views,
                    inp.get("transforms"),
                    glb_path,
                    seed,
                    decimation_target,
                    texture_size,
                    skip_texture,
                    max_tokens,
                    ss_params,
                    shape_params,
                    tex_params,
                    req_opts,
                )
            except torch.cuda.OutOfMemoryError:
                _restore_mv_for_shape_stage(mv_pipe)
                if max_tokens <= 45_056:
                    raise
                fallback_tokens = 45_056 if max_tokens <= 49_152 else 49_152
                print(f"[sprint3d-mv] CUDA OOM at max_tokens={max_tokens}; tier-1 retry at {fallback_tokens}", flush=True)
                gc.collect()
                torch.cuda.empty_cache()
                req_opts.setdefault("hq_diagnostics", {})["oom_fallback_tokens"] = fallback_tokens
                result = _run_mv_turbo_hq(
                    mv_pipe,
                    rgba_views,
                    inp.get("transforms"),
                    glb_path,
                    seed,
                    decimation_target,
                    texture_size,
                    skip_texture,
                    fallback_tokens,
                    ss_params,
                    shape_params,
                    tex_params,
                    req_opts,
                )
            rgba_views_for_post = req_opts.get("aligned_mv_views") or rgba_views
        else:
            raw_img = load_input_image(str(inp.get("image") or ""))
            if not _has_alpha_cutout(raw_img):
                raise ValueError("Sprint3D worker needs an RGBA cutout (transparent background); RMBG-2.0 is not available")
            if bool(inp.get("sanitize_cutout", not is_stock)):
                raw_img = _strip_cast_ground_shadow_rgba(_sanitize_cutout_rgba(raw_img))
            geom_base_img = raw_img

            color_ref_raw = str(inp.get("color_ref_image") or "").strip()
            color_harmonized = False
            if color_ref_raw and not is_stock and not skip_texture:
                ref_img = load_input_image(color_ref_raw)
                raw_img = _harmonize_cutout_to_ref_oklab(raw_img, ref_img)
                color_harmonized = True

            model = load_model()
            from sprint3d import config as s3d_config

            s3d_config.EXPORT = s3d_config.ExportSettings(decimation_target=decimation_target, texture_size=texture_size)

            use_teacher_texture = bool(inp.get("use_teacher_texture", not is_stock))
            disable_list: List[str] = ["mesh_prep_worker_thread", "texture_side_stream", "fold_lora_fine_shape"]
            if skip_texture:
                disable_list.append("lean_glb_writer")
            if not is_stock:
                disable_list.extend(["adaptive_remesh", "fast_gpu_simplify"])
            if use_teacher_texture:
                disable_list.append("texture_student")
            if mode == "hybrid_fine_g5":
                disable_list.append("fine_shape_student")
            elif mode == "hybrid_g5":
                disable_list.extend(["structure_student", "coarse_shape_student", "fine_shape_student"])
            if isinstance(inp.get("disable_levers"), list):
                for lv_name in inp["disable_levers"]:
                    if isinstance(lv_name, str) and lv_name not in disable_list:
                        disable_list.append(lv_name)

            req_levers = s3d_config.Levers().with_disabled(disable_list)
            disabled_levers_list = req_levers.disabled()
            teacher_guidance = float(inp.get("teacher_guidance", 5.0))
            teacher_shape_steps = max(4, min(30, int(inp.get("teacher_shape_steps", inp.get("teacher_steps", inp.get("steps", 12))))))
            teacher_structure_steps = max(
                4,
                min(40, int(inp.get("teacher_structure_steps", max(20, teacher_shape_steps) if not is_stock else teacher_shape_steps))),
            )
            teacher_tex_steps = max(4, min(20, int(inp.get("teacher_texture_steps", 12))))

            ss_seed = seed if seed_all_stages else 42
            lr_seed = ((seed * 1315423911) & 0x7FFFFFFF) if seed_all_stages else 0
            req_sampling = dataclasses.replace(
                model.config.sampling,
                structure_noise_seed=ss_seed,
                coarse_noise_seed=lr_seed,
                teacher_structure_steps=teacher_structure_steps,
                teacher_shape_steps=teacher_shape_steps,
                teacher_texture_steps=teacher_tex_steps,
                hr_max_tokens=max_tokens,
            )

            lift_black_floor = bool(inp.get("lift_black_floor", not is_stock))
            black_floor = float(inp.get("black_floor", 0.15))
            enhance_front = bool(inp.get("enhance_front_texture", not is_stock))
            use_silhouette_guard = bool(inp.get("silhouette_guard", False))

            req_opts = {
                "mode": mode,
                "explicit_max_tokens": explicit_max_tokens,
                "skip_texture": skip_texture,
                "lift_black_floor": lift_black_floor,
                "black_floor": black_floor,
                "geom_raw_rgba": (
                    _make_lifted_black_floor_rgba(geom_base_img, black_floor=black_floor)
                    if lift_black_floor
                    else (geom_base_img if color_harmonized else None)
                ),
                "silhouette_rgba": _prepare_aligned_hi_rgba(geom_base_img, target_res=512) if use_silhouette_guard else None,
                "front_hi_rgba": _prepare_aligned_hi_rgba(raw_img, target_res=2048) if (enhance_front and not skip_texture) else None,
                "enhance_front_texture": enhance_front and not skip_texture,
                "solid_remesh": solid_remesh,
                "remesh_band": float(inp.get("remesh_band", 0.60)),
                "remesh_project": float(inp.get("remesh_project", 0.70)),
                "remesh_fill": float(inp.get("remesh_fill", 3.5)),
                "dc_max_res": int(inp.get("dc_max_res", 1024)),
                "stage1_cleanup": stage1_cleanup,
                "heal_void_texels": heal_void_texels and not skip_texture,
                "opaque_alpha": not is_stock,
                "double_sided": not is_stock,
                "hq_diagnostics": {
                    "color_harmonized": color_harmonized,
                    "use_teacher_texture": use_teacher_texture and not skip_texture,
                    "skip_texture": skip_texture,
                },
            }

            in_path = os.path.join(workdir, "input.png")
            raw_img.save(in_path)
            try:
                with _request_runtime_scope(model, req_levers, req_sampling, teacher_guidance, req_opts):
                    result = model.run(in_path, glb_path, object_id=object_id, seed=seed, work_dir=workdir)
            except torch.cuda.OutOfMemoryError:
                _restore_for_shape_stage(model)
                eff_cur_tokens = min(max_tokens, int(req_opts.get("adaptive_hr_max_tokens") or max_tokens))
                if eff_cur_tokens <= 45_056:
                    raise
                fallback_tokens = 55_296 if eff_cur_tokens > 55_296 else 45_056
                print(f"[sprint3d] CUDA OOM at max_tokens={eff_cur_tokens}; tier-1 retry at {fallback_tokens}", flush=True)
                gc.collect()
                torch.cuda.empty_cache()
                req_sampling = dataclasses.replace(req_sampling, hr_max_tokens=fallback_tokens)
                req_opts["adaptive_hr_max_tokens"] = fallback_tokens
                req_opts.setdefault("hq_diagnostics", {})["oom_fallback_tokens"] = fallback_tokens
                torch.manual_seed(seed)
                with _request_runtime_scope(model, req_levers, req_sampling, teacher_guidance, req_opts):
                    result = model.run(in_path, glb_path, object_id=object_id, seed=seed, work_dir=workdir)

        timings = result["timings"]
        stats = result.get("stats", {})
        gpu_e2e = float(timings.get("e2e_s", time.time() - t_gen))
        export_sec = round(float(timings.get("to_glb_s", 0.0)) + float(timings.get("export_s", 0.0)), 2)
        gen_sec = round(max(gpu_e2e - export_sec, 0.0), 2)

        if save_raw_glb_path:
            os.makedirs(os.path.dirname(os.path.abspath(save_raw_glb_path)), exist_ok=True)
            shutil.copyfile(glb_path, save_raw_glb_path)

        try:
            mesh_stats: Optional[Dict[str, Any]] = _glb_mesh_stats(glb_path)
        except Exception:  # noqa: BLE001
            mesh_stats = None

        post_extra: Dict[str, Any] = {}
        post_sec = 0.0
        if finalize_glb and os.path.isfile("/app/glb_postprocess_cli.cjs"):
            try:
                post_out = _run_node_glb_postprocess(glb_path, workdir, rgba_views_for_post, is_mv, skip_texture)
                if post_out is not None:
                    final_glb_path, post_stats, post_sec = post_out
                    glb_path = final_glb_path
                    if post_stats:
                        mesh_stats = post_stats
                    post_extra = {
                        "already_finalized": True,
                        "postprocess_sec": post_sec,
                    }
                    timings["postprocess_s"] = post_sec
            except Exception as post_exc:  # noqa: BLE001
                print(f"[sprint3d] Warning: Node GLB post-processing failed, keeping raw GLB: {post_exc}", flush=True)

        e2e = gpu_e2e + post_sec
        glb_bytes = os.path.getsize(glb_path)
        clean_timings = {k: round(v, 3) for k, v in timings.items() if isinstance(v, (int, float))}
        clean_timings["gpu_e2e_s"] = round(gpu_e2e, 3)
        clean_timings["e2e_s"] = round(e2e, 3)

        if skip_texture:
            paint_sec = 0.0
            no_paint_sec = round(e2e, 2)
        else:
            tex_stage_s = (
                float(clean_timings.get("tex_condition_s", 0.0))
                + float(clean_timings.get("tex_rollout_s", 0.0))
                + float(clean_timings.get("tex_decode_s", 0.0))
                + float(clean_timings.get("glb_bake_finalize_s", 0.0))
            )
            uv_unwrap_s = max(
                0.0,
                float(clean_timings.get("to_glb_s", 0.0))
                - (
                    float(clean_timings.get("glb_gpu_phase_s", 0.0))
                    + tex_stage_s
                    + float(clean_timings.get("glb_finish_s", 0.0))
                ),
            )
            mv_enh_est = max(0.0, post_sec - 2.2) if (is_mv and post_sec > 2.2) else 0.0
            paint_sec = round(tex_stage_s + uv_unwrap_s + float(clean_timings.get("cluster_s", 0.0)) + mv_enh_est, 2)
            no_paint_sec = round(max(0.0, e2e - paint_sec), 2)

        pipe_tag = f"sprint3d_{'mv' if is_mv else mode}_{stats.get('resolution', 1536)}{'_clay' if skip_texture else ''}"
        out: Dict[str, Any] = {
            "engine": "sprint3d_mv" if is_mv else "sprint3d",
            "mode": "mv" if is_mv else mode,
            "is_mv": is_mv,
            "seed": seed,
            "seed_all_stages": seed_all_stages,
            "pipeline_type": pipe_tag,
            "resolution": stats.get("resolution"),
            "ss_tokens": stats.get("ss_tokens"),
            "hr_tokens": stats.get("hr_tokens"),
            "glb_bytes": glb_bytes,
            "decimation_target": decimation_target,
            "texture_size": 0 if skip_texture else texture_size,
            "skip_texture": skip_texture,
            "faces": stats.get("output_faces"),
            "gen_sec": gen_sec,
            "export_sec": round(export_sec + post_sec, 2),
            "no_paint_sec": no_paint_sec,
            "paint_sec": paint_sec,
            "e2e_s": round(e2e, 2),
            "timings": clean_timings,
            "cuda_peak_allocated_mib": stats.get("cuda_peak_allocated_mib"),
            "mesh_stats": mesh_stats,
            "hq_diagnostics": req_opts.get("hq_diagnostics"),
            "disabled_levers": disabled_levers_list,
            "is_first_job": is_first_job,
            "boot_metrics": _BOOT_METRICS,
            **post_extra,
        }
        if output_glb_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_glb_path)), exist_ok=True)
            shutil.copyfile(glb_path, output_glb_path)
            out["output_glb_path"] = output_glb_path
        elif upload_url:
            t_up = time.time()
            out["glb_url"] = upload_glb_direct(glb_path, upload_url, public_glb_url)
            out["upload_sec"] = round(time.time() - t_up, 2)
        else:
            gz = gzip.compress(open(glb_path, "rb").read(), compresslevel=6)
            if len(gz) > MAX_INLINE_GZIP_BYTES:
                raise RuntimeError(f"GLB is {len(gz)} bytes gzipped (> {MAX_INLINE_GZIP_BYTES}); pass upload_url")
            out["glb_gz_base64"] = base64.b64encode(gz).decode("ascii")
            out["gz_bytes"] = len(gz)
        if bool(inp.get("include_autotune_cache", False)):
            out["autotune_cache_gz_base64"] = _export_autotune_cache_b64()
        out["total_sec"] = round(time.time() - t_start, 2)
        return out
    finally:
        try:
            if model is not None:
                _restore_for_shape_stage(model)
            elif mv_pipe is not None:
                _restore_mv_for_shape_stage(mv_pipe)
        except Exception:  # noqa: BLE001
            pass
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            except Exception:  # noqa: BLE001
                pass
        shutil.rmtree(workdir, ignore_errors=True)


# --------------------------------------------------------------------------------------------------------------------
# Built-in Async Local Queue HTTP Server (LOCAL_HTTP_SERVER=1)
# --------------------------------------------------------------------------------------------------------------------
_LOCAL_JOB_TTL_SEC = 7200.0
_LOCAL_LOCK = threading.Lock()
_LOCAL_COND = threading.Condition(_LOCAL_LOCK)
_LOCAL_QUEUE: "collections.deque[str]" = collections.deque()
_LOCAL_JOBS: Dict[str, Dict[str, Any]] = {}
_LOCAL_IN_PROGRESS = 0
_LOCAL_COMPLETED_CNT = 0
_LOCAL_FAILED_CNT = 0
_LOCAL_BOOT_LOADING = False


def _evict_expired_local_jobs_locked(now: Optional[float] = None) -> None:
    ts = time.time() if now is None else now
    expired = [
        jid
        for jid, rec in _LOCAL_JOBS.items()
        if rec.get("status") in ("COMPLETED", "FAILED")
        and rec.get("finished_at") is not None
        and (ts - float(rec["finished_at"])) > _LOCAL_JOB_TTL_SEC
    ]
    for jid in expired:
        _LOCAL_JOBS.pop(jid, None)


def _format_local_job_locked(rec: Dict[str, Any], now: Optional[float] = None) -> Dict[str, Any]:
    ts = time.time() if now is None else now
    st = rec["status"]
    if st == "IN_QUEUE":
        delay_ms = max(0, int(round((ts - float(rec["created_at"])) * 1000.0)))
        exec_ms = 0
    elif st == "IN_PROGRESS":
        delay_ms = int(rec.get("delayTime", 0))
        started = float(rec.get("started_at") or ts)
        exec_ms = max(0, int(round((ts - started) * 1000.0)))
    else:
        delay_ms = int(rec.get("delayTime", 0))
        exec_ms = int(rec.get("executionTime", 0))
    return {
        "id": rec["id"],
        "status": st,
        "output": rec.get("output"),
        "error": rec.get("error"),
        "executionTime": exec_ms,
        "delayTime": delay_ms,
    }


def _preload_preferred_pipeline() -> None:
    pref = os.environ.get("PRELOAD_PIPELINE_MODE", "mv").strip().lower()
    if pref == "mv" and _has_mv_weights():
        load_mv_pipeline()
    else:
        load_model()
    _warm_node_postprocess_daemon()


def _local_gpu_worker_loop() -> None:
    global _LOCAL_IN_PROGRESS, _LOCAL_COMPLETED_CNT, _LOCAL_FAILED_CNT, _LOCAL_BOOT_LOADING
    if os.environ.get("LOCAL_LAZY_LOAD", "0") != "1":
        with _LOCAL_LOCK:
            _LOCAL_BOOT_LOADING = True
        try:
            _preload_preferred_pipeline()
            if os.environ.get("WARMUP_ON_BOOT", "0") == "1" and _MODEL is not None:
                warmup_on_boot()
        except Exception as boot_exc:  # noqa: BLE001
            print(f"[sprint3d-local] Warning: boot preload failed: {boot_exc}\n{traceback.format_exc()}", flush=True)
        finally:
            with _LOCAL_LOCK:
                _LOCAL_BOOT_LOADING = False

    while True:
        with _LOCAL_COND:
            while not _LOCAL_QUEUE:
                _LOCAL_COND.wait()
            job_id = _LOCAL_QUEUE.popleft()
            rec = _LOCAL_JOBS.get(job_id)
            if rec is None:
                continue
            now = time.time()
            _LOCAL_IN_PROGRESS = 1
            rec["status"] = "IN_PROGRESS"
            rec["started_at"] = now
            rec["delayTime"] = max(0, int(round((now - float(rec["created_at"])) * 1000.0)))
            job_input = rec.get("input") or {}

        out_val: Optional[Dict[str, Any]] = None
        err_val: Optional[str] = None
        try:
            out_val = handler({"id": job_id, "input": job_input})
        except BaseException as exc:  # noqa: BLE001
            err_val = f"{type(exc).__name__}: {exc}"
            print(f"[sprint3d-local] Job {job_id} failed: {err_val}\n{traceback.format_exc()}", flush=True)

        with _LOCAL_LOCK:
            fin = time.time()
            rec["finished_at"] = fin
            rec["executionTime"] = max(0, int(round((fin - float(rec["started_at"] or fin)) * 1000.0)))
            if err_val is None:
                rec["status"] = "COMPLETED"
                rec["output"] = out_val
                rec["error"] = None
                _LOCAL_COMPLETED_CNT += 1
            else:
                rec["status"] = "FAILED"
                rec["output"] = None
                rec["error"] = err_val
                _LOCAL_FAILED_CNT += 1
            _LOCAL_IN_PROGRESS = 0
            _evict_expired_local_jobs_locked(fin)
            done_ev = rec.get("done_event")
            if isinstance(done_ev, threading.Event):
                done_ev.set()


class _LocalSprint3DHTTPHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def _check_auth(self, method: str, path: str) -> bool:
        expected = os.environ.get("LOCAL_3D_API_TOKEN", "").strip()
        if not expected:
            return True
        allow_unauth_health = os.environ.get("ALLOW_UNAUTH_HEALTH", "1").strip() != "0"
        if allow_unauth_health and method == "GET" and path == "/health":
            return True
        auth_hdr = (self.headers.get("Authorization") or "").strip()
        if auth_hdr.lower().startswith("bearer "):
            provided = auth_hdr[7:].strip()
            if hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
                return True
        if allow_unauth_health and self.client_address and self.client_address[0] in ("127.0.0.1", "::1"):
            return True
        self._send_json(401, {"error": "UNAUTHORIZED"})
        return False

    def _read_json_body(self) -> Optional[Dict[str, Any]]:
        try:
            clen = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            clen = 0
        raw = self.rfile.read(clen) if clen > 0 else b"{}"
        try:
            parsed = json.loads(raw.decode("utf-8") or "{}")
            if not isinstance(parsed, dict):
                self._send_json(400, {"error": "INVALID_JSON_OBJECT"})
                return None
            return parsed
        except Exception as exc:  # noqa: BLE001
            self._send_json(400, {"error": f"INVALID_JSON: {exc}"})
            return None

    def do_GET(self) -> None:
        path = urllib.parse.urlsplit(self.path).path.rstrip("/") or "/"
        if not self._check_auth("GET", path):
            return
        if path == "/health":
            with _LOCAL_LOCK:
                _evict_expired_local_jobs_locked()
                qlen = len(_LOCAL_QUEUE)
                in_prog = _LOCAL_IN_PROGRESS
                comp = _LOCAL_COMPLETED_CNT
                fail = _LOCAL_FAILED_CNT
                boot_busy = _LOCAL_BOOT_LOADING
            self._send_json(
                200,
                {
                    "ok": True,
                    "engine": "sprint3d_turbo_hq_v8",
                    "ready": (_MODEL is not None) or (_MV_PIPE is not None),
                    "active_mode": "mv" if _MV_PIPE is not None else ("single" if _MODEL is not None else None),
                    "busy": bool(boot_busy or (in_prog + qlen) > 0),
                    "in_progress": in_prog,
                    "in_queue": qlen,
                    "jobs": {
                        "inQueue": qlen,
                        "inProgress": in_prog,
                        "completed": comp,
                        "failed": fail,
                    },
                },
            )
            return

        if path.startswith("/status/"):
            job_id = urllib.parse.unquote(path[len("/status/") :]).strip()
            with _LOCAL_LOCK:
                _evict_expired_local_jobs_locked()
                rec = _LOCAL_JOBS.get(job_id)
                if rec is None:
                    self._send_json(404, {"error": "NOT_FOUND", "id": job_id})
                    return
                payload = _format_local_job_locked(rec)
            self._send_json(200, payload)
            return

        self._send_json(404, {"error": "NOT_FOUND"})

    def do_POST(self) -> None:
        path = urllib.parse.urlsplit(self.path).path.rstrip("/") or "/"
        if not self._check_auth("POST", path):
            return
        if path not in ("/run", "/runsync"):
            self._send_json(404, {"error": "NOT_FOUND"})
            return

        body = self._read_json_body()
        if body is None:
            return

        require_idle = bool(body.get("require_idle", False))
        default_max_q = 32
        try:
            max_queue = int(body.get("max_queue", default_max_q))
        except (TypeError, ValueError):
            max_queue = default_max_q

        job_input = body.get("input")
        if not isinstance(job_input, dict):
            self._send_json(400, {"error": "MISSING_INPUT_OBJECT"})
            return

        done_ev = threading.Event()
        with _LOCAL_COND:
            now = time.time()
            _evict_expired_local_jobs_locked(now)
            qlen = len(_LOCAL_QUEUE)
            in_prog = _LOCAL_IN_PROGRESS
            if require_idle and (_LOCAL_BOOT_LOADING or (in_prog + qlen) > 0):
                self._send_json(409, {"error": "LOCAL_GPU_BUSY", "in_progress": in_prog, "in_queue": qlen})
                return
            if (in_prog + qlen) > max_queue:
                self._send_json(429, {"error": "LOCAL_QUEUE_FULL", "in_progress": in_prog, "in_queue": qlen})
                return
            job_id = str(body.get("id") or uuid.uuid4().hex)
            rec: Dict[str, Any] = {
                "id": job_id,
                "status": "IN_QUEUE",
                "input": job_input,
                "created_at": now,
                "started_at": None,
                "finished_at": None,
                "delayTime": 0,
                "executionTime": 0,
                "output": None,
                "error": None,
                "done_event": done_ev,
            }
            _LOCAL_JOBS[job_id] = rec
            _LOCAL_QUEUE.append(job_id)
            _LOCAL_COND.notify()

        if path == "/run":
            self._send_json(200, {"id": job_id, "status": "IN_QUEUE"})
            return

        timeout_s = max(5.0, min(3600.0, float(body.get("timeout", 1800.0))))
        done_ev.wait(timeout=timeout_s)
        with _LOCAL_LOCK:
            cur = _LOCAL_JOBS.get(job_id)
            if cur is None:
                self._send_json(500, {"id": job_id, "status": "FAILED", "error": "JOB_EVICTED"})
                return
            payload = _format_local_job_locked(cur)
        self._send_json(200, payload)

    def log_message(self, fmt: str, *args: Any) -> None:
        if os.environ.get("LOCAL_HTTP_VERBOSE", "0") == "1":
            print(f"[sprint3d-http] {self.address_string()} - {fmt % args}", flush=True)


def run_local_http_server() -> None:
    port = int(os.environ.get("PORT", "8000"))
    worker = threading.Thread(target=_local_gpu_worker_loop, name="sprint3d-gpu-worker", daemon=True)
    worker.start()

    class _ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = _ReusableThreadingHTTPServer(("0.0.0.0", port), _LocalSprint3DHTTPHandler)
    print(f"[sprint3d-local] Async queue HTTP server listening on 0.0.0.0:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    if os.environ.get("LOCAL_HTTP_SERVER", "0") == "1":
        run_local_http_server()
    else:
        if os.environ.get("PRELOAD_MODEL_ON_BOOT", "1") == "1":
            _preload_preferred_pipeline()
            if os.environ.get("WARMUP_ON_BOOT", "1") == "1" and _MODEL is not None:
                warmup_on_boot()
        runpod.serverless.start({"handler": handler})
