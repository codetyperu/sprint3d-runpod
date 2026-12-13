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
import contextlib
import dataclasses
import gc
import gzip
import io
import json
import math
import os
import random
import shutil
import struct
import sys
import tempfile
import threading
import time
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

import numpy as np  # noqa: E402
import requests  # noqa: E402
import runpod  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

_MODEL: Any = None
_BOOT_METRICS: Dict[str, Any] = {"autotune_seeded": _AUTOTUNE_SEEDED}
_JOBS_SERVED = 0
_PATCHES_INSTALLED = False
_REQ_CTX = threading.local()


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
    baked_dir = os.path.join(WEIGHTS_ROOT, src.get("local_dir", name))
    if not os.path.islink(baked_dir) and _has_all_files(baked_dir, src):
        print(f"[sprint3d] {src['repo']}: using baked weights at {baked_dir}", flush=True)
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


def prepare_weights() -> None:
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
    _BOOT_METRICS["warm_read"] = _warm_dirs_to_ram(resolved_dirs)
    _BOOT_METRICS["weights_prepare_sec"] = round(time.time() - t0, 2)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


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

        t_p15, t_p50, t_p85 = np.percentile(t_lab[:, 0], [15, 50, 85])
        r_p15, r_p50, r_p85 = np.percentile(r_lab[:, 0], [15, 50, 85])
        l_gain = float(np.clip((r_p85 - r_p15) / max(1e-4, t_p85 - t_p15), 0.85, 1.22))
        l_shift = float(np.clip(r_p50 - t_p50, -0.11, 0.11))
        L_adj = (t_lab_all[..., 0] - t_p50) * (1.0 + 0.78 * (l_gain - 1.0)) + t_p50 + 0.82 * l_shift

        t_C = np.hypot(t_lab_all[..., 1], t_lab_all[..., 2])
        t_h = np.arctan2(t_lab_all[..., 2], t_lab_all[..., 1])
        tc_fg, th_fg, tl_fg = np.hypot(t_lab[:, 1], t_lab[:, 2]), np.arctan2(t_lab[:, 2], t_lab[:, 1]), t_lab[:, 0]
        rc_fg, rh_fg, rl_fg = np.hypot(r_lab[:, 1], r_lab[:, 2]), np.arctan2(r_lab[:, 2], r_lab[:, 1]), r_lab[:, 0]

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


def _make_lifted_black_floor_rgba(raw_rgba: Image.Image, black_floor: float = 0.16) -> Image.Image:
    arr = np.array(raw_rgba.convert("RGBA"), dtype=np.uint8)
    if black_floor <= 0.0:
        return raw_rgba
    rgb_f = arr[..., :3].astype(np.float32) / 255.0
    lifted = np.clip(np.rint((black_floor + (1.0 - black_floor) * rgb_f) * 255.0), 0, 255).astype(np.uint8)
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

    donor_indices_t = torch.nonzero(donor_mask, as_tuple=False).squeeze(1)
    vox_world_t = (coords.float() + 0.5) * voxel_size.float() + aabb[0].float()
    donor_pts_cuda = vox_world_t[donor_mask].float()
    miss_pts_cuda = valid_pos[miss].float()
    k_nn = min(8, int(donor_pts_cuda.shape[0]))
    out_idx = torch.empty((miss_pts_cuda.shape[0], k_nn), dtype=torch.long, device=miss_pts_cuda.device)
    out_d = torch.empty((miss_pts_cuda.shape[0], k_nn), dtype=torch.float32, device=miss_pts_cuda.device)
    for s_idx in range(0, miss_pts_cuda.shape[0], 4096):
        chunk = miss_pts_cuda[s_idx : s_idx + 4096]
        dists = torch.cdist(chunk, donor_pts_cuda)
        topv, topi = torch.topk(dists, k=k_nn, dim=1, largest=False)
        out_idx[s_idx : s_idx + chunk.shape[0]] = topi
        out_d[s_idx : s_idx + chunk.shape[0]] = topv
    mapped_idx = donor_indices_t[out_idx.reshape(-1)].reshape(miss_pts_cuda.shape[0], k_nn)
    if k_nn == 1:
        fill_attrs = attr_volume[mapped_idx.squeeze(1)]
    else:
        w = 1.0 / torch.clamp(out_d, min=1e-5)
        w = (w / w.sum(dim=-1, keepdim=True)).to(device=attr_volume.device, dtype=sampled.dtype).unsqueeze(-1)
        fill_attrs = (attr_volume[mapped_idx].to(sampled.dtype) * w).sum(dim=1)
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

    mx, my, mz = -verts[:, 0], verts[:, 1], -verts[:, 2]
    nx, ny, nz = -nrms[:, 0], nrms[:, 1], -nrms[:, 2]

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
    for k in model_keys:
        m = pipe.models.get(k)
        if m is not None:
            m.to(device)
    for k in cond_keys:
        m = getattr(pipe, k, None)
        if m is not None:
            m.to(device)


def _restore_for_shape_stage(s3d_model: Any) -> None:
    """Self-healing 32 GB GPU layout before every job: shape models + moge on CUDA, tex models on CPU."""
    if not torch.cuda.is_available():
        return
    pipe = s3d_model.pipe
    for attempt in range(3):
        try:
            if _should_offload():
                _move_modules(pipe, _TEX_MODELS, _TEX_CONDS, "cpu")
            gc.collect()
            torch.cuda.empty_cache()
            _move_modules(
                pipe,
                ("sparse_structure_flow_model", "sparse_structure_decoder", "shape_slat_flow_model_512", "shape_slat_flow_model_1024", "shape_slat_decoder"),
                ("image_cond_model_ss", "image_cond_model_shape_512", "image_cond_model_shape_1024"),
                "cuda",
            )
            if not _should_offload():
                _move_modules(pipe, _TEX_MODELS, _TEX_CONDS, "cuda")
            if getattr(s3d_model, "moge", None) is not None:
                s3d_model.moge.to("cuda")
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
    from sprint3d.mesh.remesh import remesh
    from sprint3d.mesh.simplify import simplify
    from sprint3d.pipeline import Sprint3D
    from sprint3d.stages import structure as s3d_structure
    from sprint3d.students import load as s3d_student_load

    # 0. Keep texture_student LoRA unfolded (`FOLD_NONE`) so `use_teacher_texture=True` can toggle `LoRALinear.enabled`!
    _orig_spec_from_manifest = s3d_student_load.spec_from_manifest

    def _unfolded_spec_from_manifest(name: str, entry, key: Optional[str] = None):
        spec = _orig_spec_from_manifest(name, entry, key=key)
        spec.fold = s3d_student_load.FOLD_NONE
        return spec

    s3d_student_load.spec_from_manifest = _unfolded_spec_from_manifest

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
                arr[b] = cleaned_b
                delta_total += d_vox
            decoded = torch.from_numpy(arr[:, None]).to(device=decoded.device, dtype=torch.bool)
            opts.setdefault("hq_diagnostics", {})["stage1_voxel_delta"] = delta_total
        except Exception as exc:  # noqa: BLE001
            print(f"[sprint3d] Stage-1 sparse cleanup notice: {exc}", flush=True)
        res = int(decoded.shape[2])
        if ss_resolution != res:
            ratio = res // ss_resolution
            decoded = F.max_pool3d(decoded.float(), kernel_size=ratio, stride=ratio, padding=0) > 0.5
        coords = torch.argwhere(decoded)[:, [0, 2, 3, 4]].int()
        return coords.to(device=device, dtype=torch.int32)

    s3d_structure.decode_support = _hq_decode_support

    # 2. Dual conditioning + 2-phase 32 GB VRAM schedule
    _orig_prepare_image = Sprint3D._prepare_image
    _orig_shape = Sprint3D._shape
    _orig_decode = Sprint3D._decode

    def _hq_prepare_image(self, image_path, object_id: str, work_dir, timer):
        tex_image, camera = _orig_prepare_image(self, image_path, object_id, work_dir, timer)
        opts = _get_req_opts()
        opts["camera_params"] = {k: float(v) for k, v in camera.items()}
        if opts.get("lift_black_floor", True) and opts.get("geom_raw_rgba") is not None:
            opts["geom_prepared_image"] = self.pipe.preprocess_image(opts["geom_raw_rgba"])
        else:
            opts["geom_prepared_image"] = None
        if _should_offload() and getattr(self, "moge", None) is not None:
            self.moge.to("cpu")
            torch.cuda.empty_cache()
        return tex_image, camera

    def _hq_shape(self, image, camera, object_id: str, seed: int, cond, timer, executor, stats):
        opts = _get_req_opts()
        geom_img = opts.get("geom_prepared_image")
        return _orig_shape(self, geom_img if geom_img is not None else image, camera, object_id, seed, cond, timer, executor, stats)

    def _hq_decode(self, *args, **kwargs):
        if not _should_offload():
            return _orig_decode(self, *args, **kwargs)
        pipe = self.pipe
        opts = _get_req_opts()
        opts["_pipe_ref"] = pipe
        torch.cuda.synchronize()
        # Phase 2A: keep ONLY ss_flow + shape_slat_decoder on GPU (~7.5 GB) so decode_shape_slat + CelloCut 1024 have ~24 GB free!
        _move_modules(pipe, _SHAPE_FLOW_MODELS + _TEX_MODELS, _SHAPE_CONDS + _TEX_CONDS, "cpu")
        gc.collect()
        torch.cuda.empty_cache()
        try:
            return _orig_decode(self, *args, **kwargs)
        finally:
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
                dc_band = max(float(opts.get("remesh_band", 0.70)), 0.60)
                eff_proj = max(0.0, min(float(opts.get("remesh_project", 0.68)), 0.85))
                rs_scale = (dc_res + 3.0 * dc_band) / dc_res * scale_extent
                try:
                    solid_v, solid_f, _ = cellocut_remesh.remesh_narrow_band_dc(
                        orig_vertices,
                        orig_faces.long(),
                        resolution=dc_res,
                        band=dc_band,
                        project_back=eff_proj,
                        qef=False,
                        sign_mode="solid",
                        fill=20.0,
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
                        orig_vertices,
                        orig_faces.long(),
                        resolution=dc_res,
                        band=dc_band,
                        project_back=eff_proj,
                        qef=False,
                        sign_mode="solid",
                        fill=20.0,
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
            # Phase 2B transition: mesh decode/CelloCut is done -> swap shape_slat_decoder out and bring tex_1024 in!
            pipe_ref = opts.get("_pipe_ref")
            if pipe_ref is not None and _should_offload():
                _move_modules(pipe_ref, ("shape_slat_decoder",), (), "cpu")
                gc.collect()
                torch.cuda.empty_cache()
                _move_modules(pipe_ref, _TEX_MODELS, _TEX_CONDS, "cuda")
                torch.cuda.synchronize()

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


def load_model() -> Any:
    global _MODEL
    if _MODEL is not None:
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
    base_levers = Levers().with_disabled(["mesh_prep_worker_thread", "texture_side_stream", "fold_lora_fine_shape"])
    config = Config(
        levers=base_levers,
        attention_fallback="fa2",
        threads=THREADS,
    )
    if _should_offload():
        _BOOT_METRICS["offload"] = "2phase_shape_and_tex_32gb"
    _MODEL = Sprint3D.load(config, weights)
    _restore_for_shape_stage(_MODEL)
    _BOOT_METRICS["model_load_sec"] = round(time.time() - t0, 2)
    if torch.cuda.is_available():
        _BOOT_METRICS["device_name"] = torch.cuda.get_device_name()
    return _MODEL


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
        load_model()
        out_warm: Dict[str, Any] = {
            "ok": True,
            "engine": "sprint3d",
            "warmed": True,
            "is_first_job": is_first_job,
            "boot_metrics": _BOOT_METRICS,
            "elapsed_sec": round(time.time() - t_start, 2),
        }
        if inp.get("export_autotune_cache"):
            out_warm["autotune_cache_gz_base64"] = _export_autotune_cache_b64()
        return out_warm

    mode = str(inp.get("mode") or "students_hq").strip().lower()
    if mode not in ("students_hq", "hybrid_fine_g5", "hybrid_g5", "stock"):
        mode = "students_hq"
    is_stock = mode == "stock"

    randomize_seed = bool(inp.get("randomize_seed", False))
    seed = random.randint(0, 2**31 - 1) if randomize_seed else int(inp.get("seed", DEFAULT_SEED))
    seed_all_stages = bool(inp.get("seed_all_stages", (seed != DEFAULT_SEED) and not is_stock))
    texture_size = max(512, min(4096, int(inp.get("texture_size", DEFAULT_TEXTURE))))
    decimation_target = max(50_000, min(1_000_000, int(inp.get("decimation_target", DEFAULT_DECIMATION))))
    object_id = str(inp.get("object_id") or "obj")
    upload_url = str(inp.get("upload_url") or "").strip()
    public_glb_url = str(inp.get("public_glb_url") or "").strip() or None

    raw_img = load_input_image(str(inp.get("image") or ""))
    if not _has_alpha_cutout(raw_img):
        raise ValueError("Sprint3D worker needs an RGBA cutout (transparent background); RMBG-2.0 is not available")

    if bool(inp.get("sanitize_cutout", not is_stock)):
        raw_img = _strip_cast_ground_shadow_rgba(_sanitize_cutout_rgba(raw_img))

    color_ref_raw = str(inp.get("color_ref_image") or "").strip()
    color_harmonized = False
    if color_ref_raw and not is_stock:
        ref_img = load_input_image(color_ref_raw)
        raw_img = _harmonize_cutout_to_ref_oklab(raw_img, ref_img)
        color_harmonized = True

    model = load_model()
    from sprint3d import config as s3d_config

    s3d_config.EXPORT = s3d_config.ExportSettings(decimation_target=decimation_target, texture_size=texture_size)

    use_teacher_texture = bool(inp.get("use_teacher_texture", not is_stock))
    disable_list: List[str] = ["mesh_prep_worker_thread", "texture_side_stream", "fold_lora_fine_shape"]
    if not is_stock:
        disable_list.append("adaptive_remesh")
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
    teacher_guidance = float(inp.get("teacher_guidance", 5.0))
    teacher_steps = max(4, min(30, int(inp.get("teacher_steps", 12))))
    teacher_tex_steps = max(4, min(20, int(inp.get("teacher_texture_steps", 12))))
    max_tokens = max(24_576, min(65_536, int(inp.get("max_num_tokens", 49_152))))

    ss_seed = seed if seed_all_stages else 42
    lr_seed = ((seed * 1315423911) & 0x7FFFFFFF) if seed_all_stages else 0
    req_sampling = dataclasses.replace(
        model.config.sampling,
        structure_noise_seed=ss_seed,
        coarse_noise_seed=lr_seed,
        teacher_structure_steps=teacher_steps,
        teacher_shape_steps=teacher_steps,
        teacher_texture_steps=teacher_tex_steps,
        hr_max_tokens=max_tokens,
    )

    lift_black_floor = bool(inp.get("lift_black_floor", not is_stock))
    black_floor = float(inp.get("black_floor", 0.16))
    enhance_front = bool(inp.get("enhance_front_texture", not is_stock))
    solid_remesh = bool(inp.get("solid_remesh", not is_stock))
    stage1_cleanup = bool(inp.get("stage1_cleanup", not is_stock))
    heal_void_texels = bool(inp.get("heal_void_texels", not is_stock))

    req_opts: Dict[str, Any] = {
        "mode": mode,
        "lift_black_floor": lift_black_floor,
        "black_floor": black_floor,
        "geom_raw_rgba": _make_lifted_black_floor_rgba(raw_img, black_floor=black_floor) if lift_black_floor else None,
        "front_hi_rgba": _prepare_aligned_hi_rgba(raw_img, target_res=2048) if enhance_front else None,
        "enhance_front_texture": enhance_front,
        "solid_remesh": solid_remesh,
        "remesh_band": float(inp.get("remesh_band", 0.70)),
        "remesh_project": float(inp.get("remesh_project", 0.68)),
        "dc_max_res": int(inp.get("dc_max_res", 1024)),
        "stage1_cleanup": stage1_cleanup,
        "heal_void_texels": heal_void_texels,
        "opaque_alpha": not is_stock,
        "double_sided": not is_stock,
        "hq_diagnostics": {"color_harmonized": color_harmonized, "use_teacher_texture": use_teacher_texture},
    }

    workdir = tempfile.mkdtemp(prefix=f"sprint3d_{job_id}_")
    try:
        in_path = os.path.join(workdir, "input.png")
        raw_img.save(in_path)
        glb_path = os.path.join(workdir, "model.glb")

        t_gen = time.time()
        torch.manual_seed(seed)
        with _request_runtime_scope(model, req_levers, req_sampling, teacher_guidance, req_opts):
            result = model.run(in_path, glb_path, object_id=object_id, seed=seed, work_dir=workdir)

        timings = result["timings"]
        stats = result.get("stats", {})
        e2e = float(timings.get("e2e_s", time.time() - t_gen))
        export_sec = round(float(timings.get("to_glb_s", 0.0)) + float(timings.get("export_s", 0.0)), 2)
        gen_sec = round(max(e2e - export_sec, 0.0), 2)
        glb_bytes = os.path.getsize(glb_path)

        try:
            mesh_stats: Optional[Dict[str, Any]] = _glb_mesh_stats(glb_path)
        except Exception:  # noqa: BLE001
            mesh_stats = None

        out: Dict[str, Any] = {
            "engine": "sprint3d",
            "mode": mode,
            "seed": seed,
            "seed_all_stages": seed_all_stages,
            "pipeline_type": f"sprint3d_{mode}_1536",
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
            "hq_diagnostics": req_opts.get("hq_diagnostics"),
            "disabled_levers": req_levers.disabled(),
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
                raise RuntimeError(f"GLB is {len(gz)} bytes gzipped (> {MAX_INLINE_GZIP_BYTES}); pass upload_url")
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
