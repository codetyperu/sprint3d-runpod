# RunPod Serverless worker for Sprint3D (AlayaLab/sprint3d: distilled-student speed-up of TencentARC/Pixal3D).
# Target: NVIDIA RTX 5090 (Blackwell, sm_120, 32 GB, CUDA 12.8). TEST WORKER, weights are CC BY-NC 4.0.
#
# Steps taken from what actually worked on an RTX PRO 4500 Blackwell (sm_120) pod:
#   env/install.sh with TORCH_CUDA_ARCH_LIST=12.0 SKIP_FA3=1 (~15 min on 16 cores), then triton==3.4.0 --no-deps
#   (triton 3.3.0 from the torch 2.7.0 lock crashes on sm_120: "computeCapability not supported").
# install.sh creates its own conda env (python 3.10, torch 2.7.0+cu128, flash_attn 2.8.3 wheel, natten 0.21.0 wheel,
# FlexGEMM, CuMesh, o-voxel, nvdiffrast, MoGe, utils3d (patched), sprint3d_cumesh/sprint3d_cubvh, Pixal3D submodule @28efad6).
FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

# Pinned commit of https://github.com/AlayaLab/sprint3d that was tested (2026-12-13)
ARG SPRINT3D_COMMIT=1053b33b4564c7d28a9afe31b711ba660c210204
ARG MAX_JOBS=4

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FORCE_CUDA=1 \
    TORCH_CUDA_ARCH_LIST="12.0" \
    SKIP_FA3=1 \
    MAX_JOBS=${MAX_JOBS} \
    CONDA_DIR=/opt/conda

RUN apt-get update && apt-get install -y --no-install-recommends \
        git git-lfs wget curl ca-certificates build-essential \
        libgl1 libglib2.0-0 libegl1 libgles2 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/m.sh \
    && bash /tmp/m.sh -b -p ${CONDA_DIR} && rm /tmp/m.sh

# Sprint3D source (install.sh needs the git checkout: it inits third_party/Pixal3D and builds native/ from it)
RUN git clone https://github.com/AlayaLab/sprint3d.git /opt/sprint3d \
    && git -C /opt/sprint3d checkout ${SPRINT3D_COMMIT}
WORKDIR /opt/sprint3d

# Conda env "sprint3d" + all pinned source builds for sm_120 (~15-30 min depending on build machine cores)
# NOTE: the last block of install.sh ("PYCHECK") imports flex_gemm, whose triton kernels need a GPU driver at import
# time; the RunPod builder has no GPU ("0 active drivers"), so that final self-check is cut out here (build #1 failed on it
# after all packages had been installed successfully). The imports are verified at worker start instead.
RUN git config --global url."https://github.com/eigen-mirror/eigen".insteadOf "https://gitlab.com/libeigen/eigen" \
    && sed -i '/^"$PY" - <<.PYCHECK.$/,/^PYCHECK$/c\true' env/install.sh \
    && ! grep -q PYCHECK env/install.sh \
    && PATH=${CONDA_DIR}/bin:$PATH bash env/install.sh \
    && ${CONDA_DIR}/bin/conda clean -afy \
    && rm -rf /opt/sprint3d/build /root/.cache/pip

ENV PATH=/opt/conda/envs/sprint3d/bin:/opt/conda/bin:$PATH \
    CUDA_HOME=/usr/local/cuda

# triton 3.4.0 (3.3.0 crashes on sm_120); extra runtime deps of the worker. The constraints file pins everything
# already installed so that `pip install runpod` cannot touch torch / numpy / the source-built packages.
RUN python -m pip install --no-deps "triton==3.4.0" \
    && python -m pip list --format=freeze | grep -v -i "^triton==" > /tmp/constraints.txt \
    && (python -m pip install -c /tmp/constraints.txt runpod hf_transfer \
        || python -m pip install --no-deps runpod hf_transfer aiohttp aiohttp-retry backoff requests tomli tomlkit \
              tqdm-loggable py-cpuinfo prettytable colorama paramiko cryptography urllib3 watchdog boto3 click) \
    && python -m pip install --no-deps comfy-kitchen \
    && python -c "import runpod, torch, comfy_kitchen; print('imports ok (GPU-free subset)', torch.__version__)" \
    && rm -f /tmp/constraints.txt

# Weights that are baked into the image (small, public, sha256-checked by download_weights.py):
#   dinov3 (1.2 GB, camenduru mirror), moge2 (1.3 GB), naf (3 MB)
# The big ones (TencentARC/Pixal3D 24 GB, AlayaLab/sprint3d students 5.2 GB) come from RunPod Cached Models at runtime,
# with snapshot_download fallback (see handler.py). RMBG-2.0 (gated, CC BY-NC) is NOT used: input must be an RGBA cutout.
ENV SPRINT3D_WEIGHTS=/opt/sprint3d-weights \
    SPRINT3D_PIXAL3D_SRC=/opt/sprint3d/third_party/Pixal3D \
    TORCH_HOME=/opt/models/torch \
    HF_HUB_ENABLE_HF_TRANSFER=1
RUN mkdir -p ${SPRINT3D_WEIGHTS} ${TORCH_HOME} \
    && python scripts/download_weights.py --only dinov3,moge2,naf --root ${SPRINT3D_WEIGHTS}

# NAF model code at the pinned commit (torch.hub), so cold starts need no GitHub access. Non-fatal if it fails.
RUN python -c "import json, torch; src = {s['name']: s for s in json.load(open('/opt/sprint3d/weights/sources.json'))['sources']}; c = src['naf']['code']; torch.hub.load(c['repo'] + ':' + c['commit'], 'naf', pretrained=False, device='cpu', trust_repo=True, skip_validation=True); print('baked NAF code', c['commit'])" \
    || echo "WARNING: NAF hub bake failed, it will be fetched at runtime"

RUN python /opt/sprint3d/scripts/download_weights.py --only students --root ${SPRINT3D_WEIGHTS} \
    && rm -rf ${SPRINT3D_WEIGHTS}/students/.cache /root/.cache/huggingface

# Upgrade third_party/Pixal3D with TencentARC/Pixal3D@f7cf384 Multi-View pipeline & DinoV3ProjMultiViewFeatureExtractor
COPY pixal3d_mv_overlay/ /opt/sprint3d/third_party/Pixal3D/

# In-container Node 22 + external native/WASM deps for glb_postprocess_cli.cjs (4K MV ZNCC/3D-relief + rotateGlbY180 + Meshopt/WebP)
RUN python -m pip install nodejs-wheel==22.20.0 \
    && node -v && npm -v \
    && npm install --prefix /opt/glb-post --no-audit --no-fund \
        sharp@0.35.6 meshoptimizer@1.3.0 \
        @gltf-transform/core@4.5.1 @gltf-transform/extensions@4.5.1 @gltf-transform/functions@4.5.1 \
        adm-zip@0.5.18 \
    && NODE_PATH=/opt/glb-post/node_modules node -e "require('sharp'); require('meshoptimizer'); require('@gltf-transform/core'); require('@gltf-transform/extensions'); require('@gltf-transform/functions'); require('adm-zip'); console.log('Baked glb-post deps ok')"

WORKDIR /app
COPY cellocut_remesh.py flex_gemm_autotune.json glb_postprocess_cli.cjs handler.py /app/

ENV PYTHONPATH=/app:/opt/sprint3d/src \
    SPRINT3D_OFFLOAD=1 \
    PRELOAD_MODEL_ON_BOOT=1 \
    WARMUP_ON_BOOT=1

CMD ["python", "-u", "/app/handler.py"]
