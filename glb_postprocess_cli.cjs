/******/ (() => { // webpackBootstrap
/******/ 	"use strict";
/******/ 	var __webpack_modules__ = ({

/***/ 24:
/***/ ((module) => {

module.exports = require("node:fs");

/***/ }),

/***/ 98:
/***/ ((module) => {

module.exports = require("@gltf-transform/core");

/***/ }),

/***/ 176:
/***/ (function(__unused_webpack_module, exports, __webpack_require__) {


var __importDefault = (this && this.__importDefault) || function (mod) {
    return (mod && mod.__esModule) ? mod : { "default": mod };
};
Object.defineProperty(exports, "__esModule", ({ value: true }));
exports.normalizePaintedGlbPbr = normalizePaintedGlbPbr;
const sharp_1 = __importDefault(__webpack_require__(288));
const METALLIC_PROMPT_RE = /\b(bronze|gold|silver|metal|metallic|steel|chrome|brass|copper|iron|titanium|armor|robot|cyberpunk)\b|бронз|золот|серебр|метал|сталь|хром|латун|медь|желез|титан|доспех|рыцар|робот|киберпанк/i;
function parseGlbV2(glbBuffer) {
    if (glbBuffer.length < 20)
        return null;
    if (glbBuffer.readUInt32LE(0) !== 0x46546c67 || glbBuffer.readUInt32LE(4) !== 2)
        return null;
    let offset = 12;
    let gltf = null;
    let bin = Buffer.alloc(0);
    while (offset + 8 <= glbBuffer.length) {
        const chunkLen = glbBuffer.readUInt32LE(offset);
        const chunkType = glbBuffer.readUInt32LE(offset + 4);
        const chunkData = glbBuffer.subarray(offset + 8, offset + 8 + chunkLen);
        if (chunkType === 0x4e4f534a) {
            gltf = JSON.parse(chunkData.toString('utf8').replace(/\0+$/, ''));
        }
        else if (chunkType === 0x004e4942) {
            bin = chunkData;
        }
        offset += 8 + chunkLen;
    }
    if (!gltf || !Array.isArray(gltf.bufferViews))
        return null;
    return { gltf, bin };
}
function buildGlbV2(gltf, bin) {
    const jsonRaw = Buffer.from(JSON.stringify(gltf), 'utf8');
    const jsonPad = (4 - (jsonRaw.length % 4)) % 4;
    const jsonLen = jsonRaw.length + jsonPad;
    const jsonChunk = Buffer.alloc(jsonLen, 0x20);
    jsonRaw.copy(jsonChunk);
    const binPad = (4 - (bin.length % 4)) % 4;
    const binLen = bin.length + binPad;
    const binChunk = Buffer.alloc(binLen, 0x00);
    bin.copy(binChunk);
    const totalLen = 12 + 8 + jsonLen + 8 + binLen;
    const out = Buffer.alloc(totalLen);
    out.writeUInt32LE(0x46546c67, 0);
    out.writeUInt32LE(2, 4);
    out.writeUInt32LE(totalLen, 8);
    out.writeUInt32LE(jsonLen, 12);
    out.writeUInt32LE(0x4e4f534a, 16);
    jsonChunk.copy(out, 20);
    const binHdrOff = 20 + jsonLen;
    out.writeUInt32LE(binLen, binHdrOff);
    out.writeUInt32LE(0x004e4942, binHdrOff + 4);
    binChunk.copy(out, binHdrOff + 8);
    return out;
}
function medianNonBlackLuma(data, channels) {
    const lumas = [];
    const step = Math.max(1, Math.floor(data.length / channels / 65536)) * channels;
    for (let i = 0; i < data.length; i += step) {
        const r = data[i];
        const g = data[i + 1];
        const b = data[i + 2];
        if (r <= 12 && g <= 12 && b <= 12)
            continue;
        lumas.push(0.299 * r + 0.587 * g + 0.114 * b);
    }
    if (lumas.length === 0)
        return 0;
    lumas.sort((a, b) => a - b);
    return lumas[Math.floor(lumas.length * 0.5)];
}
async function calibrateBaseColorPng(imgBytes, isMetallicPrompt) {
    const { data, info } = await (0, sharp_1.default)(imgBytes).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
    const p50 = medianNonBlackLuma(data, info.channels);
    const targetP50 = isMetallicPrompt ? 76 : 102;
    if (!(p50 > 8 && p50 < targetP50))
        return null;
    const gamma = Math.max(0.56, Math.min(0.92, Math.log(targetP50 / 255) / Math.log(Math.max(18, p50) / 255)));
    const lut = new Uint8Array(256);
    for (let v = 0; v < 256; v++) {
        lut[v] = Math.min(255, Math.max(0, Math.round(255 * Math.pow(v / 255, gamma))));
    }
    const out = Buffer.from(data);
    const satBoost = isMetallicPrompt ? 1.04 : 1.08;
    for (let i = 0; i < out.length; i += info.channels) {
        const r = lut[out[i]];
        const g = lut[out[i + 1]];
        const b = lut[out[i + 2]];
        const luma = 0.299 * r + 0.587 * g + 0.114 * b;
        out[i] = Math.min(255, Math.max(0, Math.round(luma + (r - luma) * satBoost)));
        out[i + 1] = Math.min(255, Math.max(0, Math.round(luma + (g - luma) * satBoost)));
        out[i + 2] = Math.min(255, Math.max(0, Math.round(luma + (b - luma) * satBoost)));
    }
    return (0, sharp_1.default)(out, {
        raw: { width: info.width, height: info.height, channels: info.channels },
    })
        .png({ compressionLevel: 7 })
        .toBuffer();
}
async function clampNonMetallicMrPng(imgBytes) {
    const { data, info } = await (0, sharp_1.default)(imgBytes).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
    const out = Buffer.from(data);
    for (let i = 0; i < out.length; i += info.channels) {
        // glTF metallicRoughness: G = roughness (keep matte >= 138/255), B = metallic (suppress spurious metal reflection on skin/fabric)
        out[i + 1] = Math.max(138, out[i + 1]);
        out[i + 2] = Math.round(out[i + 2] * 0.1);
    }
    return (0, sharp_1.default)(out, {
        raw: { width: info.width, height: info.height, channels: info.channels },
    })
        .png({ compressionLevel: 7 })
        .toBuffer();
}
/**
 * Calibrates painted PBR GLBs so dark delighted albedo displays vibrantly in Three.js
 * and non-metallic surfaces (skin, hair, fabric) do not bake spurious metallic darkening.
 */
async function normalizePaintedGlbPbr(glbBuffer, promptText) {
    try {
        const parsed = parseGlbV2(glbBuffer);
        if (!parsed || !Array.isArray(parsed.gltf.images) || parsed.gltf.images.length === 0) {
            return glbBuffer;
        }
        const { gltf, bin } = parsed;
        const isMetallicPrompt = METALLIC_PROMPT_RE.test(String(promptText || ''));
        if (Array.isArray(gltf.materials)) {
            for (const m of gltf.materials) {
                if (m && typeof m === 'object')
                    m.doubleSided = true;
            }
        }
        const baseColorImgIdx = new Set();
        const mrImgIdx = new Set();
        for (const m of gltf.materials || []) {
            const pbr = m?.pbrMetallicRoughness;
            if (!pbr)
                continue;
            if (typeof pbr.baseColorTexture?.index === 'number') {
                const src = gltf.textures?.[pbr.baseColorTexture.index]?.source;
                if (typeof src === 'number')
                    baseColorImgIdx.add(src);
            }
            if (typeof pbr.metallicRoughnessTexture?.index === 'number') {
                const src = gltf.textures?.[pbr.metallicRoughnessTexture.index]?.source;
                if (typeof src === 'number')
                    mrImgIdx.add(src);
            }
        }
        const imgIdxToReplacement = new Map();
        for (const idx of baseColorImgIdx) {
            const imgDef = gltf.images[idx];
            if (!imgDef || typeof imgDef.bufferView !== 'number')
                continue;
            const bv = gltf.bufferViews[imgDef.bufferView];
            if (!bv)
                continue;
            const raw = bin.subarray(bv.byteOffset || 0, (bv.byteOffset || 0) + bv.byteLength);
            const updated = await calibrateBaseColorPng(raw, isMetallicPrompt);
            if (updated) {
                imgDef.mimeType = 'image/png';
                imgIdxToReplacement.set(idx, updated);
            }
        }
        if (!isMetallicPrompt) {
            for (const idx of mrImgIdx) {
                const imgDef = gltf.images[idx];
                if (!imgDef || typeof imgDef.bufferView !== 'number')
                    continue;
                const bv = gltf.bufferViews[imgDef.bufferView];
                if (!bv)
                    continue;
                const raw = bin.subarray(bv.byteOffset || 0, (bv.byteOffset || 0) + bv.byteLength);
                const updated = await clampNonMetallicMrPng(raw);
                imgDef.mimeType = 'image/png';
                imgIdxToReplacement.set(idx, updated);
            }
        }
        if (imgIdxToReplacement.size === 0) {
            return buildGlbV2(gltf, bin);
        }
        const bvToReplacement = new Map();
        for (const [imgIdx, buf] of imgIdxToReplacement.entries()) {
            bvToReplacement.set(gltf.images[imgIdx].bufferView, buf);
        }
        // Re-pack all bufferViews in offset order with 4-byte alignment
        const orderedBvIndices = gltf.bufferViews
            .map((bv, i) => ({ i, off: bv.byteOffset || 0 }))
            .sort((a, b) => a.off - b.off);
        const parts = [];
        let cursor = 0;
        for (const { i } of orderedBvIndices) {
            const bv = gltf.bufferViews[i];
            const pad = (4 - (cursor % 4)) % 4;
            if (pad > 0) {
                parts.push(Buffer.alloc(pad));
                cursor += pad;
            }
            const slice = bvToReplacement.get(i) ?? bin.subarray(bv.byteOffset || 0, (bv.byteOffset || 0) + bv.byteLength);
            bv.byteOffset = cursor;
            bv.byteLength = slice.length;
            parts.push(slice);
            cursor += slice.length;
        }
        const newBin = Buffer.concat(parts);
        gltf.buffers = gltf.buffers || [{}];
        if (gltf.buffers[0])
            gltf.buffers[0].byteLength = newBin.length;
        return buildGlbV2(gltf, newBin);
    }
    catch (err) {
        console.warn('[paint-glb] normalizePaintedGlbPbr skipped:', err);
        return glbBuffer;
    }
}


/***/ }),

/***/ 231:
/***/ ((module) => {

module.exports = require("@gltf-transform/extensions");

/***/ }),

/***/ 288:
/***/ ((module) => {

module.exports = require("sharp");

/***/ }),

/***/ 328:
/***/ ((module) => {

module.exports = require("meshoptimizer");

/***/ }),

/***/ 481:
/***/ ((module) => {

module.exports = require("node:readline");

/***/ }),

/***/ 497:
/***/ (function(__unused_webpack_module, exports, __webpack_require__) {


var __importDefault = (this && this.__importDefault) || function (mod) {
    return (mod && mod.__esModule) ? mod : { "default": mod };
};
Object.defineProperty(exports, "__esModule", ({ value: true }));
exports.parseGlbToPrintableMesh = parseGlbToPrintableMesh;
exports.parseGlbToPrintableMeshAsync = parseGlbToPrintableMeshAsync;
exports.normalizePositionsForPrinting = normalizePositionsForPrinting;
exports.computeMeshStats = computeMeshStats;
exports.exportBinaryStl = exportBinaryStl;
exports.parseBinaryStl = parseBinaryStl;
exports.exportObjText = exportObjText;
exports.export3mfArchive = export3mfArchive;
exports.parseAsciiStl = parseAsciiStl;
exports.parseStlAuto = parseStlAuto;
exports.parseObjBuffer = parseObjBuffer;
exports.parseAny3DMesh = parseAny3DMesh;
exports.parseAny3DMeshAsync = parseAny3DMeshAsync;
exports.exportMinimalGlb = exportMinimalGlb;
exports.rotateGlbY180 = rotateGlbY180;
const adm_zip_1 = __importDefault(__webpack_require__(650));
const glb_compress_1 = __webpack_require__(950);
function identityMat4() {
    return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
}
function mulMat4(a, b) {
    // Column-major multiplication: a * b (glTF stores column-major matrices)
    const out = new Array(16).fill(0);
    for (let col = 0; col < 4; col++) {
        for (let row = 0; row < 4; row++) {
            out[col * 4 + row] =
                a[0 * 4 + row] * b[col * 4 + 0] +
                    a[1 * 4 + row] * b[col * 4 + 1] +
                    a[2 * 4 + row] * b[col * 4 + 2] +
                    a[3 * 4 + row] * b[col * 4 + 3];
        }
    }
    return out;
}
function trsToMat4(t = [0, 0, 0], r = [0, 0, 0, 1], s = [1, 1, 1]) {
    const [x, y, z, w] = r;
    const x2 = x + x;
    const y2 = y + y;
    const z2 = z + z;
    const xx = x * x2;
    const xy = x * y2;
    const xz = x * z2;
    const yy = y * y2;
    const yz = y * z2;
    const zz = z * z2;
    const wx = w * x2;
    const wy = w * y2;
    const wz = w * z2;
    const [sx, sy, sz] = s;
    return [
        (1 - (yy + zz)) * sx,
        (xy + wz) * sx,
        (xz - wy) * sx,
        0,
        (xy - wz) * sy,
        (1 - (xx + zz)) * sy,
        (yz + wx) * sy,
        0,
        (xz + wy) * sz,
        (yz - wx) * sz,
        (1 - (xx + yy)) * sz,
        0,
        t[0],
        t[1],
        t[2],
        1,
    ];
}
function mat4Det3(m) {
    const a00 = m[0], a01 = m[4], a02 = m[8];
    const a10 = m[1], a11 = m[5], a12 = m[9];
    const a20 = m[2], a21 = m[6], a22 = m[10];
    return (a00 * (a11 * a22 - a12 * a21) -
        a01 * (a10 * a22 - a12 * a20) +
        a02 * (a10 * a21 - a11 * a20));
}
function applyMat4(m, x, y, z) {
    return [
        m[0] * x + m[4] * y + m[8] * z + m[12],
        m[1] * x + m[5] * y + m[9] * z + m[13],
        m[2] * x + m[6] * y + m[10] * z + m[14],
    ];
}
function readScalar(view, byteOffset, componentType, normalized) {
    switch (componentType) {
        case 5120: {
            const v = view.getInt8(byteOffset);
            return normalized ? Math.max(v / 127, -1) : v;
        }
        case 5121: {
            const v = view.getUint8(byteOffset);
            return normalized ? v / 255 : v;
        }
        case 5122: {
            const v = view.getInt16(byteOffset, true);
            return normalized ? Math.max(v / 32767, -1) : v;
        }
        case 5123: {
            const v = view.getUint16(byteOffset, true);
            return normalized ? v / 65535 : v;
        }
        case 5125:
            return view.getUint32(byteOffset, true);
        case 5126:
            return view.getFloat32(byteOffset, true);
        default:
            throw new Error(`Unsupported glTF componentType: ${componentType}`);
    }
}
function componentSize(componentType) {
    switch (componentType) {
        case 5120:
        case 5121:
            return 1;
        case 5122:
        case 5123:
            return 2;
        case 5125:
        case 5126:
            return 4;
        default:
            return 4;
    }
}
function decodeAccessorPositions(gltf, bin, accessorIndex) {
    const acc = gltf.accessors?.[accessorIndex];
    if (!acc || acc.bufferView === undefined) {
        throw new Error('Invalid POSITION accessor in GLB');
    }
    const bv = gltf.bufferViews[acc.bufferView];
    const compSize = componentSize(acc.componentType);
    const stride = bv.byteStride || compSize * 3;
    const baseOffset = (bv.byteOffset || 0) + (acc.byteOffset || 0);
    const dv = new DataView(bin.buffer, bin.byteOffset, bin.byteLength);
    const out = new Float32Array(acc.count * 3);
    const norm = Boolean(acc.normalized);
    for (let i = 0; i < acc.count; i++) {
        const off = baseOffset + i * stride;
        out[i * 3 + 0] = readScalar(dv, off, acc.componentType, norm);
        out[i * 3 + 1] = readScalar(dv, off + compSize, acc.componentType, norm);
        out[i * 3 + 2] = readScalar(dv, off + compSize * 2, acc.componentType, norm);
    }
    return out;
}
function decodeAccessorIndices(gltf, bin, accessorIndex) {
    const acc = gltf.accessors?.[accessorIndex];
    if (!acc || acc.bufferView === undefined) {
        throw new Error('Invalid INDICES accessor in GLB');
    }
    const bv = gltf.bufferViews[acc.bufferView];
    const compSize = componentSize(acc.componentType);
    const stride = bv.byteStride || compSize;
    const baseOffset = (bv.byteOffset || 0) + (acc.byteOffset || 0);
    const dv = new DataView(bin.buffer, bin.byteOffset, bin.byteLength);
    const out = new Uint32Array(acc.count);
    for (let i = 0; i < acc.count; i++) {
        out[i] = readScalar(dv, baseOffset + i * stride, acc.componentType, false);
    }
    return out;
}
function parseGlbToPrintableMesh(glbBuffer, targetHeightMm = 100) {
    if (glbBuffer.length < 20) {
        throw new Error('GLB buffer too small');
    }
    const magic = glbBuffer.readUInt32LE(0);
    const version = glbBuffer.readUInt32LE(4);
    if (magic !== 0x46546c67 || version !== 2) {
        throw new Error('Invalid GLB v2 header');
    }
    let offset = 12;
    let gltfJson = null;
    let binChunk = Buffer.alloc(0);
    while (offset + 8 <= glbBuffer.length) {
        const chunkLength = glbBuffer.readUInt32LE(offset);
        const chunkType = glbBuffer.readUInt32LE(offset + 4);
        const chunkData = glbBuffer.subarray(offset + 8, offset + 8 + chunkLength);
        if (chunkType === 0x4e4f534a) {
            gltfJson = JSON.parse(chunkData.toString('utf8').replace(/\0+$/, ''));
        }
        else if (chunkType === 0x004e4942) {
            binChunk = chunkData;
        }
        offset += 8 + chunkLength;
    }
    if (!gltfJson || !Array.isArray(gltfJson.meshes) || gltfJson.meshes.length === 0) {
        throw new Error('GLB contains no meshes');
    }
    // Growable flat Float32Array output buffer: world transform + Y-up -> Z-up
    // mapping are inlined per vertex (no per-vertex array allocations, no
    // spread-pushes into a plain number[]).
    let outBuf = new Float32Array(Math.max(9000, 65536 * 9));
    let writePos = 0;
    const ensureCapacity = (needed) => {
        if (writePos + needed <= outBuf.length)
            return;
        let newLen = outBuf.length;
        while (newLen < writePos + needed)
            newLen *= 2;
        const next = new Float32Array(newLen);
        next.set(outBuf.subarray(0, writePos));
        outBuf = next;
    };
    const appendMesh = (meshIndex, worldMatrix) => {
        const mesh = gltfJson.meshes[meshIndex];
        if (!mesh?.primitives)
            return;
        const flipWinding = mat4Det3(worldMatrix) < 0;
        for (const prim of mesh.primitives) {
            if (prim.extensions?.KHR_draco_mesh_compression) {
                throw new Error('Draco compressed GLB is not supported by server converter');
            }
            const mode = prim.mode === undefined ? 4 : prim.mode;
            if (mode !== 4 && mode !== 5 && mode !== 6)
                continue;
            const posIdx = prim.attributes?.POSITION;
            if (posIdx === undefined)
                continue;
            const rawPos = decodeAccessorPositions(gltfJson, binChunk, posIdx);
            const vertCount = rawPos.length / 3;
            let idx;
            if (prim.indices !== undefined) {
                idx = decodeAccessorIndices(gltfJson, binChunk, prim.indices);
            }
            else {
                idx = new Uint32Array(vertCount);
                for (let i = 0; i < vertCount; i++)
                    idx[i] = i;
            }
            // Inline applyMat4 (column-major, see lines 95-101) + Y-up -> Z-up:
            // (x, y, z) => (x, -z, y), written directly into outBuf.
            const m0 = worldMatrix[0], m1 = worldMatrix[1], m2 = worldMatrix[2];
            const m4 = worldMatrix[4], m5 = worldMatrix[5], m6 = worldMatrix[6];
            const m8 = worldMatrix[8], m9 = worldMatrix[9], m10 = worldMatrix[10];
            const m12 = worldMatrix[12], m13 = worldMatrix[13], m14 = worldMatrix[14];
            const writeVert = (vi, slot) => {
                const px = rawPos[vi * 3];
                const py = rawPos[vi * 3 + 1];
                const pz = rawPos[vi * 3 + 2];
                const wx = m0 * px + m4 * py + m8 * pz + m12;
                const wy = m1 * px + m5 * py + m9 * pz + m13;
                const wz = m2 * px + m6 * py + m10 * pz + m14;
                outBuf[slot] = wx;
                outBuf[slot + 1] = -wz;
                outBuf[slot + 2] = wy;
            };
            const pushTri = (ia, ib, ic) => {
                ensureCapacity(9);
                if (flipWinding) {
                    writeVert(ia, writePos);
                    writeVert(ic, writePos + 3);
                    writeVert(ib, writePos + 6);
                }
                else {
                    writeVert(ia, writePos);
                    writeVert(ib, writePos + 3);
                    writeVert(ic, writePos + 6);
                }
                writePos += 9;
            };
            if (mode === 4) {
                for (let i = 0; i + 2 < idx.length; i += 3) {
                    pushTri(idx[i], idx[i + 1], idx[i + 2]);
                }
            }
            else if (mode === 5) {
                for (let i = 0; i + 2 < idx.length; i++) {
                    if (i % 2 === 0)
                        pushTri(idx[i], idx[i + 1], idx[i + 2]);
                    else
                        pushTri(idx[i], idx[i + 2], idx[i + 1]);
                }
            }
            else if (mode === 6) {
                for (let i = 1; i + 1 < idx.length; i++) {
                    pushTri(idx[0], idx[i], idx[i + 1]);
                }
            }
        }
    };
    if (Array.isArray(gltfJson.nodes) && gltfJson.nodes.length > 0) {
        const walkNode = (nodeIdx, parentMat) => {
            const node = gltfJson.nodes[nodeIdx];
            if (!node)
                return;
            let local;
            if (Array.isArray(node.matrix) && node.matrix.length === 16) {
                local = node.matrix;
            }
            else {
                local = trsToMat4(node.translation, node.rotation, node.scale);
            }
            const world = mulMat4(parentMat, local);
            if (node.mesh !== undefined) {
                appendMesh(node.mesh, world);
            }
            if (Array.isArray(node.children)) {
                for (const ch of node.children)
                    walkNode(ch, world);
            }
        };
        const sceneIdx = gltfJson.scene ?? 0;
        const scene = gltfJson.scenes?.[sceneIdx];
        const rootNodes = Array.isArray(scene?.nodes) ? scene.nodes : [];
        if (rootNodes.length > 0) {
            for (const rn of rootNodes)
                walkNode(rn, identityMat4());
        }
        else {
            for (let m = 0; m < gltfJson.meshes.length; m++)
                appendMesh(m, identityMat4());
        }
    }
    else {
        for (let m = 0; m < gltfJson.meshes.length; m++)
            appendMesh(m, identityMat4());
    }
    if (writePos === 0) {
        throw new Error('No triangles extracted from GLB');
    }
    // Avoid a second full-size copy when the buffer is mostly wasted capacity.
    const positions = writePos * 2 <= outBuf.length
        ? outBuf.slice(0, writePos)
        : outBuf.subarray(0, writePos);
    // Normalize in place (same math as normalizePositionsForPrinting, which
    // stays non-mutating for external callers).
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < positions.length; i += 3) {
        const x = positions[i];
        const y = positions[i + 1];
        const z = positions[i + 2];
        if (x < minX)
            minX = x;
        if (x > maxX)
            maxX = x;
        if (y < minY)
            minY = y;
        if (y > maxY)
            maxY = y;
        if (z < minZ)
            minZ = z;
        if (z > maxZ)
            maxZ = z;
    }
    const rawDx = Math.max(1e-6, maxX - minX);
    const rawDy = Math.max(1e-6, maxY - minY);
    const rawDz = Math.max(1e-6, maxZ - minZ);
    const rawMax = Math.max(rawDx, rawDy, rawDz);
    const scale = targetHeightMm > 0 ? targetHeightMm / rawMax : 1;
    const cx = (minX + maxX) * 0.5;
    const cy = (minY + maxY) * 0.5;
    for (let i = 0; i < positions.length; i += 3) {
        positions[i] = (positions[i] - cx) * scale;
        positions[i + 1] = (positions[i + 1] - cy) * scale;
        positions[i + 2] = (positions[i + 2] - minZ) * scale;
    }
    const stats = computeMeshStats(positions);
    return { positions, stats };
}
/**
 * Async GLB parsing: decodes meshopt-compressed / quantized GLB into a plain
 * float32 GLB first, then delegates to the synchronous parser.
 */
async function parseGlbToPrintableMeshAsync(glbBuffer, targetHeightMm = 100) {
    const decoded = await (0, glb_compress_1.decodeGlbForMeshServer)(glbBuffer);
    return parseGlbToPrintableMesh(decoded, targetHeightMm);
}
function normalizePositionsForPrinting(positions, targetHeightMm = 100) {
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < positions.length; i += 3) {
        const x = positions[i];
        const y = positions[i + 1];
        const z = positions[i + 2];
        if (x < minX)
            minX = x;
        if (x > maxX)
            maxX = x;
        if (y < minY)
            minY = y;
        if (y > maxY)
            maxY = y;
        if (z < minZ)
            minZ = z;
        if (z > maxZ)
            maxZ = z;
    }
    const rawDx = Math.max(1e-6, maxX - minX);
    const rawDy = Math.max(1e-6, maxY - minY);
    const rawDz = Math.max(1e-6, maxZ - minZ);
    const rawMax = Math.max(rawDx, rawDy, rawDz);
    const scale = targetHeightMm > 0 ? targetHeightMm / rawMax : 1;
    const cx = (minX + maxX) * 0.5;
    const cy = (minY + maxY) * 0.5;
    const out = new Float32Array(positions.length);
    for (let i = 0; i < positions.length; i += 3) {
        out[i] = (positions[i] - cx) * scale;
        out[i + 1] = (positions[i + 1] - cy) * scale;
        out[i + 2] = (positions[i + 2] - minZ) * scale;
    }
    const stats = computeMeshStats(out);
    return { positions: out, stats };
}
function computeMeshStats(positions) {
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    let signedVolMm3 = 0;
    for (let i = 0; i < positions.length; i += 9) {
        const ax = positions[i], ay = positions[i + 1], az = positions[i + 2];
        const bx = positions[i + 3], by = positions[i + 4], bz = positions[i + 5];
        const cx = positions[i + 6], cy = positions[i + 7], cz = positions[i + 8];
        minX = Math.min(minX, ax, bx, cx);
        minY = Math.min(minY, ay, by, cy);
        minZ = Math.min(minZ, az, bz, cz);
        maxX = Math.max(maxX, ax, bx, cx);
        maxY = Math.max(maxY, ay, by, cy);
        maxZ = Math.max(maxZ, az, bz, cz);
        // Signed tetrahedron volume
        const crossX = by * cz - bz * cy;
        const crossY = bz * cx - bx * cz;
        const crossZ = bx * cy - by * cx;
        signedVolMm3 += (ax * crossX + ay * crossY + az * crossZ) / 6;
    }
    const dx = Math.round((maxX - minX) * 10) / 10;
    const dy = Math.round((maxY - minY) * 10) / 10;
    const dz = Math.round((maxZ - minZ) * 10) / 10;
    const rawVolCm3 = Math.abs(signedVolMm3) / 1000;
    const bboxVolCm3 = (dx * dy * dz) / 1000;
    const volumeCm3 = rawVolCm3 >= Math.max(0.5, bboxVolCm3 * 0.05) && rawVolCm3 <= bboxVolCm3 * 1.15
        ? Math.round(rawVolCm3 * 10) / 10
        : Math.round(Math.max(1, bboxVolCm3 * 0.26) * 10) / 10;
    const triangleCount = positions.length / 9;
    const weightGramsPla = Math.max(4, Math.round(volumeCm3 * 0.45 * 1.24));
    const estimatedMinutes = Math.max(20, Math.round(volumeCm3 * 2.1));
    return {
        triangleCount,
        vertexCount: triangleCount * 3,
        dimensionsMm: { x: dx, y: dy, z: dz },
        volumeCm3,
        weightGramsPla,
        estimatedMinutes,
    };
}
function exportBinaryStl(positions, headerLabel = 'STLOnline.ru Printable Mesh') {
    const triCount = Math.floor(positions.length / 9);
    const buf = Buffer.alloc(84 + triCount * 50);
    buf.write(headerLabel.slice(0, 79), 0, 'ascii');
    buf.writeUInt32LE(triCount, 80);
    let off = 84;
    for (let i = 0; i < triCount * 9; i += 9) {
        const ax = positions[i], ay = positions[i + 1], az = positions[i + 2];
        const bx = positions[i + 3], by = positions[i + 4], bz = positions[i + 5];
        const cx = positions[i + 6], cy = positions[i + 7], cz = positions[i + 8];
        const ux = bx - ax, uy = by - ay, uz = bz - az;
        const vx = cx - ax, vy = cy - ay, vz = cz - az;
        let nx = uy * vz - uz * vy;
        let ny = uz * vx - ux * vz;
        let nz = ux * vy - uy * vx;
        const len = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
        nx /= len;
        ny /= len;
        nz /= len;
        buf.writeFloatLE(nx, off);
        buf.writeFloatLE(ny, off + 4);
        buf.writeFloatLE(nz, off + 8);
        buf.writeFloatLE(ax, off + 12);
        buf.writeFloatLE(ay, off + 16);
        buf.writeFloatLE(az, off + 20);
        buf.writeFloatLE(bx, off + 24);
        buf.writeFloatLE(by, off + 28);
        buf.writeFloatLE(bz, off + 32);
        buf.writeFloatLE(cx, off + 36);
        buf.writeFloatLE(cy, off + 40);
        buf.writeFloatLE(cz, off + 44);
        buf.writeUInt16LE(0, off + 48);
        off += 50;
    }
    return buf;
}
function parseBinaryStl(stlBuffer) {
    if (stlBuffer.length < 84)
        throw new Error('Invalid STL buffer');
    const triCount = stlBuffer.readUInt32LE(80);
    const expected = 84 + triCount * 50;
    if (stlBuffer.length < expected) {
        throw new Error(`Truncated STL: expected ${expected}, got ${stlBuffer.length}`);
    }
    const positions = new Float32Array(triCount * 9);
    let off = 84;
    for (let i = 0; i < triCount; i++) {
        const p = i * 9;
        positions[p + 0] = stlBuffer.readFloatLE(off + 12);
        positions[p + 1] = stlBuffer.readFloatLE(off + 16);
        positions[p + 2] = stlBuffer.readFloatLE(off + 20);
        positions[p + 3] = stlBuffer.readFloatLE(off + 24);
        positions[p + 4] = stlBuffer.readFloatLE(off + 28);
        positions[p + 5] = stlBuffer.readFloatLE(off + 32);
        positions[p + 6] = stlBuffer.readFloatLE(off + 36);
        positions[p + 7] = stlBuffer.readFloatLE(off + 40);
        positions[p + 8] = stlBuffer.readFloatLE(off + 44);
        off += 50;
    }
    return { positions, stats: computeMeshStats(positions) };
}
function deduplicateMesh(positions) {
    const map = new Map();
    const vertices = [];
    const triangles = [];
    const getIndex = (x, y, z) => {
        const rx = Math.round(x * 10000) / 10000;
        const ry = Math.round(y * 10000) / 10000;
        const rz = Math.round(z * 10000) / 10000;
        const key = `${rx}|${ry}|${rz}`;
        const existing = map.get(key);
        if (existing !== undefined)
            return existing;
        const idx = vertices.length;
        vertices.push([rx, ry, rz]);
        map.set(key, idx);
        return idx;
    };
    for (let i = 0; i < positions.length; i += 9) {
        const i1 = getIndex(positions[i], positions[i + 1], positions[i + 2]);
        const i2 = getIndex(positions[i + 3], positions[i + 4], positions[i + 5]);
        const i3 = getIndex(positions[i + 6], positions[i + 7], positions[i + 8]);
        if (i1 !== i2 && i2 !== i3 && i1 !== i3) {
            triangles.push([i1, i2, i3]);
        }
    }
    return { vertices, triangles };
}
function exportObjText(positions, objectName = 'STLOnline_Model') {
    const { vertices, triangles } = deduplicateMesh(positions);
    const lines = [`# Exported by STLOnline.ru`, `o ${objectName}`];
    for (const [x, y, z] of vertices) {
        lines.push(`v ${x.toFixed(4)} ${y.toFixed(4)} ${z.toFixed(4)}`);
    }
    for (const [a, b, c] of triangles) {
        lines.push(`f ${a + 1} ${b + 1} ${c + 1}`);
    }
    return Buffer.from(lines.join('\n') + '\n', 'utf8');
}
function export3mfArchive(positions) {
    const { vertices, triangles } = deduplicateMesh(positions);
    const vertXml = vertices
        .map(([x, y, z]) => `<vertex x="${x.toFixed(4)}" y="${y.toFixed(4)}" z="${z.toFixed(4)}"/>`)
        .join('\n          ');
    const triXml = triangles
        .map(([a, b, c]) => `<triangle v1="${a}" v2="${b}" v3="${c}"/>`)
        .join('\n          ');
    const modelXml = `<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xml:lang="ru-RU" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <metadata name="Application">STLOnline.ru</metadata>
  <resources>
    <object id="1" type="model">
      <mesh>
        <vertices>
          ${vertXml}
        </vertices>
        <triangles>
          ${triXml}
        </triangles>
      </mesh>
    </object>
  </resources>
  <build>
    <item objectid="1"/>
  </build>
</model>`;
    const contentTypesXml = `<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>`;
    const relsXml = `<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2015/02/3dmodel"/>
</Relationships>`;
    const zip = new adm_zip_1.default();
    zip.addFile('[Content_Types].xml', Buffer.from(contentTypesXml, 'utf8'));
    zip.addFile('_rels/.rels', Buffer.from(relsXml, 'utf8'));
    zip.addFile('3D/3dmodel.model', Buffer.from(modelXml, 'utf8'));
    return zip.toBuffer();
}
function centerAndMaybeScaleZup(rawPositions, targetIfTinyMm = 100) {
    if (rawPositions.length < 9) {
        throw new Error('3D-модель не содержит треугольников');
    }
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < rawPositions.length; i += 3) {
        const x = rawPositions[i];
        const y = rawPositions[i + 1];
        const z = rawPositions[i + 2];
        if (x < minX)
            minX = x;
        if (x > maxX)
            maxX = x;
        if (y < minY)
            minY = y;
        if (y > maxY)
            maxY = y;
        if (z < minZ)
            minZ = z;
        if (z > maxZ)
            maxZ = z;
    }
    const span = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-6);
    // Scale up meters/cm-unit uploads (< 10 units) or gigantic (> 2000) to comfortable 100mm height/span
    const scale = span < 10 || span > 2000 ? targetIfTinyMm / span : 1;
    const cx = (minX + maxX) * 0.5;
    const cy = (minY + maxY) * 0.5;
    const out = new Float32Array(rawPositions.length);
    for (let i = 0; i < rawPositions.length; i += 3) {
        out[i] = (rawPositions[i] - cx) * scale;
        out[i + 1] = (rawPositions[i + 1] - cy) * scale;
        out[i + 2] = (rawPositions[i + 2] - minZ) * scale;
    }
    return { positions: out, stats: computeMeshStats(out) };
}
function parseAsciiStl(stlText) {
    const coords = [];
    const rx = /vertex\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)/gi;
    let m;
    while ((m = rx.exec(stlText)) !== null) {
        coords.push(Number(m[1]), Number(m[2]), Number(m[3]));
    }
    const triFloats = Math.floor(coords.length / 9) * 9;
    if (triFloats < 9)
        throw new Error('Некорректный ASCII STL файл');
    return centerAndMaybeScaleZup(new Float32Array(coords.slice(0, triFloats)));
}
function parseStlAuto(stlBuffer) {
    if (stlBuffer.length < 84) {
        return parseAsciiStl(stlBuffer.toString('utf8'));
    }
    const triCount = stlBuffer.readUInt32LE(80);
    const expected = 84 + triCount * 50;
    const head = stlBuffer.subarray(0, 80).toString('utf8').trimStart();
    const exactBinary = triCount > 0 && expected === stlBuffer.length;
    const plausibleBinary = !head.startsWith('solid') && triCount > 0 && stlBuffer.length >= expected;
    if (exactBinary || plausibleBinary) {
        const bin = parseBinaryStl(stlBuffer);
        return centerAndMaybeScaleZup(bin.positions);
    }
    try {
        return parseAsciiStl(stlBuffer.toString('utf8'));
    }
    catch {
        if (triCount > 0 && stlBuffer.length >= expected) {
            const bin = parseBinaryStl(stlBuffer);
            return centerAndMaybeScaleZup(bin.positions);
        }
        throw new Error('Не удалось прочитать STL-файл');
    }
}
function parseObjBuffer(objBuffer) {
    const text = objBuffer.toString('utf8');
    const verts = [];
    const tris = [];
    for (const rawLine of text.split(/\r?\n/)) {
        const line = rawLine.trim();
        if (!line || line.startsWith('#'))
            continue;
        if (line.startsWith('v ')) {
            const p = line.split(/\s+/);
            if (p.length >= 4) {
                const x = Number(p[1]);
                const y = Number(p[2]);
                const z = Number(p[3]);
                if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
                    // OBJ is commonly Y-up; map to Z-up (x, -z, y) consistent with PrintEditor3D
                    verts.push([x, -z, y]);
                }
            }
        }
        else if (line.startsWith('f ')) {
            const parts = line.slice(2).trim().split(/\s+/);
            const idxs = [];
            for (const tok of parts) {
                const vStr = tok.split('/')[0];
                let vi = parseInt(vStr, 10);
                if (!Number.isFinite(vi) || vi === 0)
                    continue;
                vi = vi > 0 ? vi - 1 : verts.length + vi;
                if (vi >= 0 && vi < verts.length)
                    idxs.push(vi);
            }
            for (let k = 1; k + 1 < idxs.length; k++) {
                tris.push(...verts[idxs[0]], ...verts[idxs[k]], ...verts[idxs[k + 1]]);
            }
        }
    }
    if (tris.length < 9)
        throw new Error('OBJ-файл не содержит полигонов');
    return centerAndMaybeScaleZup(new Float32Array(tris));
}
function parseAny3DMesh(buf, filename = '') {
    const lower = filename.toLowerCase();
    if (buf.length >= 12 && buf.readUInt32LE(0) === 0x46546c67) {
        return { parsed: parseGlbToPrintableMesh(buf, 100), isGlb: true };
    }
    if (lower.endsWith('.obj') || (!lower.endsWith('.stl') && /^v\s+-?\d/m.test(buf.subarray(0, 4096).toString('utf8')))) {
        return { parsed: parseObjBuffer(buf), isGlb: false };
    }
    return { parsed: parseStlAuto(buf), isGlb: false };
}
/**
 * Async variant of parseAny3DMesh: GLB inputs (magic 'glTF') are decoded
 * (meshopt/quantization) before parsing; other formats use the sync parser.
 */
async function parseAny3DMeshAsync(buffer, filename = '') {
    if (buffer.length >= 12 && buffer.readUInt32LE(0) === 0x46546c67) {
        return { parsed: await parseGlbToPrintableMeshAsync(buffer, 100), isGlb: true };
    }
    return parseAny3DMesh(buffer, filename);
}
function exportMinimalGlb(positionsZup) {
    const vertCount = Math.floor(positionsZup.length / 3);
    const posYup = new Float32Array(vertCount * 3);
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < vertCount * 3; i += 3) {
        // Inverse of parseGlbToPrintableMesh's Y-up -> Z-up: (x, -gz, gy) => gx = x, gy = z, gz = -y
        const x = positionsZup[i];
        const y = positionsZup[i + 2];
        const z = -positionsZup[i + 1];
        posYup[i] = x;
        posYup[i + 1] = y;
        posYup[i + 2] = z;
        if (x < minX)
            minX = x;
        if (x > maxX)
            maxX = x;
        if (y < minY)
            minY = y;
        if (y > maxY)
            maxY = y;
        if (z < minZ)
            minZ = z;
        if (z > maxZ)
            maxZ = z;
    }
    const rawBin = Buffer.from(posYup.buffer, posYup.byteOffset, posYup.byteLength);
    const binPad = (4 - (rawBin.length % 4)) % 4;
    const binChunk = binPad > 0 ? Buffer.concat([rawBin, Buffer.alloc(binPad, 0)]) : rawBin;
    const gltf = {
        asset: { version: '2.0', generator: 'STLOnline' },
        scene: 0,
        scenes: [{ nodes: [0] }],
        nodes: [{ mesh: 0 }],
        meshes: [{ primitives: [{ attributes: { POSITION: 0 }, mode: 4 }] }],
        buffers: [{ byteLength: rawBin.length }],
        bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: rawBin.length, target: 34962 }],
        accessors: [
            {
                bufferView: 0,
                byteOffset: 0,
                componentType: 5126,
                count: vertCount,
                type: 'VEC3',
                min: [minX, minY, minZ],
                max: [maxX, maxY, maxZ],
            },
        ],
    };
    const jsonRaw = Buffer.from(JSON.stringify(gltf), 'utf8');
    const jsonPad = (4 - (jsonRaw.length % 4)) % 4;
    const jsonChunk = jsonPad > 0 ? Buffer.concat([jsonRaw, Buffer.alloc(jsonPad, 0x20)]) : jsonRaw;
    const totalLen = 12 + 8 + jsonChunk.length + 8 + binChunk.length;
    const out = Buffer.alloc(totalLen);
    out.writeUInt32LE(0x46546c67, 0);
    out.writeUInt32LE(2, 4);
    out.writeUInt32LE(totalLen, 8);
    let off = 12;
    out.writeUInt32LE(jsonChunk.length, off);
    out.writeUInt32LE(0x4e4f534a, off + 4);
    jsonChunk.copy(out, off + 8);
    off += 8 + jsonChunk.length;
    out.writeUInt32LE(binChunk.length, off);
    out.writeUInt32LE(0x004e4942, off + 4);
    binChunk.copy(out, off + 8);
    return out;
}
/**
 * Rotates a GLB v2 scene 180 degrees around the +Y axis (`+Z` front) losslessly
 * by wrapping or rotating the root glTF scene nodes without touching the binary buffer.
 */
function rotateGlbY180(glbBuffer) {
    if (glbBuffer.length < 28)
        return glbBuffer;
    const magic = glbBuffer.readUInt32LE(0);
    const version = glbBuffer.readUInt32LE(4);
    if (magic !== 0x46546c67 || version !== 2)
        return glbBuffer;
    const jsonLen = glbBuffer.readUInt32LE(12);
    const jsonType = glbBuffer.readUInt32LE(16);
    if (jsonType !== 0x4e4f534a || 20 + jsonLen > glbBuffer.length)
        return glbBuffer;
    let gltf;
    try {
        gltf = JSON.parse(glbBuffer.subarray(20, 20 + jsonLen).toString('utf8').replace(/\0+$/, ''));
    }
    catch {
        return glbBuffer;
    }
    const restChunks = glbBuffer.subarray(20 + jsonLen);
    if (!Array.isArray(gltf.nodes) || gltf.nodes.length === 0)
        return glbBuffer;
    const sceneIdx = gltf.scene ?? 0;
    const scene = gltf.scenes?.[sceneIdx];
    const rootIndices = Array.isArray(scene?.nodes) && scene.nodes.length > 0 ? [...scene.nodes] : [0];
    const wrapperIdx = gltf.nodes.length;
    gltf.nodes.push({
        name: 'front_align_y180',
        rotation: [0, 1, 0, 0],
        children: rootIndices,
    });
    if (scene) {
        scene.nodes = [wrapperIdx];
    }
    else {
        gltf.scenes = [{ nodes: [wrapperIdx] }];
        gltf.scene = 0;
    }
    const jsonRaw = Buffer.from(JSON.stringify(gltf), 'utf8');
    const jsonPad = (4 - (jsonRaw.length % 4)) % 4;
    const jsonChunk = jsonPad > 0 ? Buffer.concat([jsonRaw, Buffer.alloc(jsonPad, 0x20)]) : jsonRaw;
    const totalLen = 12 + 8 + jsonChunk.length + restChunks.length;
    const out = Buffer.alloc(totalLen);
    out.writeUInt32LE(0x46546c67, 0);
    out.writeUInt32LE(2, 4);
    out.writeUInt32LE(totalLen, 8);
    out.writeUInt32LE(jsonChunk.length, 12);
    out.writeUInt32LE(0x4e4f534a, 16);
    jsonChunk.copy(out, 20);
    restChunks.copy(out, 20 + jsonChunk.length);
    return out;
}


/***/ }),

/***/ 650:
/***/ ((module) => {

module.exports = require("adm-zip");

/***/ }),

/***/ 714:
/***/ ((module) => {

module.exports = require("@gltf-transform/functions");

/***/ }),

/***/ 718:
/***/ (function(__unused_webpack_module, exports, __webpack_require__) {


var __createBinding = (this && this.__createBinding) || (Object.create ? (function(o, m, k, k2) {
    if (k2 === undefined) k2 = k;
    var desc = Object.getOwnPropertyDescriptor(m, k);
    if (!desc || ("get" in desc ? !m.__esModule : desc.writable || desc.configurable)) {
      desc = { enumerable: true, get: function() { return m[k]; } };
    }
    Object.defineProperty(o, k2, desc);
}) : (function(o, m, k, k2) {
    if (k2 === undefined) k2 = k;
    o[k2] = m[k];
}));
var __setModuleDefault = (this && this.__setModuleDefault) || (Object.create ? (function(o, v) {
    Object.defineProperty(o, "default", { enumerable: true, value: v });
}) : function(o, v) {
    o["default"] = v;
});
var __importStar = (this && this.__importStar) || (function () {
    var ownKeys = function(o) {
        ownKeys = Object.getOwnPropertyNames || function (o) {
            var ar = [];
            for (var k in o) if (Object.prototype.hasOwnProperty.call(o, k)) ar[ar.length] = k;
            return ar;
        };
        return ownKeys(o);
    };
    return function (mod) {
        if (mod && mod.__esModule) return mod;
        var result = {};
        if (mod != null) for (var k = ownKeys(mod), i = 0; i < k.length; i++) if (k[i] !== "default") __createBinding(result, mod, k[i]);
        __setModuleDefault(result, mod);
        return result;
    };
})();
var __importDefault = (this && this.__importDefault) || function (mod) {
    return (mod && mod.__esModule) ? mod : { "default": mod };
};
Object.defineProperty(exports, "__esModule", ({ value: true }));
/**
 * Standalone Node CLI entry for GLB post-processing on RunPod.
 *
 * Modes:
 *   1. Legacy JSON-file mode: node glb_postprocess_cli.cjs <jobJsonPath>
 *   2. Flag CLI mode:         node glb_postprocess_cli.cjs --in <rawGlb> --out <outGlb> [...]
 *   3. Persistent daemon:     node glb_postprocess_cli.cjs --daemon
 *      Reads newline-delimited JSON requests
 *      { id, rawGlb, outGlb, viewsDir, viewCount, skipTexture } on stdin and writes
 *      single-line JSON { id, ok, stats, outBytes, error } to stdout.
 *
 * Bundled by scripts/build-glb-worker.cjs into runpod-pixal3d/glb_postprocess_cli.cjs
 * and runpod-sprint3d/glb_postprocess_cli.cjs.
 */
const fs = __importStar(__webpack_require__(24));
const path = __importStar(__webpack_require__(760));
const readline = __importStar(__webpack_require__(481));
const meshoptimizer_1 = __webpack_require__(328);
const sharp_1 = __importDefault(__webpack_require__(288));
const glb_compress_1 = __webpack_require__(950);
const mesh_server_1 = __webpack_require__(497);
const mv_texture_enhancer_1 = __webpack_require__(758);
const paint_glb_1 = __webpack_require__(176);
async function processJob(job) {
    const rawGlbPath = String(job.rawGlbPath || job.rawGlb || '');
    const outGlbPath = String(job.outGlbPath || job.outGlb || '');
    if (!rawGlbPath || !outGlbPath) {
        throw new Error('Missing rawGlb/rawGlbPath or outGlb/outGlbPath');
    }
    const skipTexture = Boolean(job.skipTexture);
    let resolvedViewPaths = [];
    if (!skipTexture) {
        if (Array.isArray(job.viewPaths) && job.viewPaths.length > 0) {
            resolvedViewPaths = job.viewPaths.map(String);
        }
        else if (job.viewsDir && Number(job.viewCount || 0) > 0) {
            const count = Math.min(8, Math.max(0, Math.floor(Number(job.viewCount))));
            for (let i = 0; i < count; i += 1) {
                const vp = path.join(String(job.viewsDir), `v${i}.png`);
                if (fs.existsSync(vp)) {
                    resolvedViewPaths.push(vp);
                }
            }
        }
    }
    const isPaint = Boolean(job.isPaint);
    const isPixal3D = job.isPixal3D !== undefined ? Boolean(job.isPixal3D) : !isPaint;
    let rawGlbBuf = fs.readFileSync(rawGlbPath);
    const mvBuffers = resolvedViewPaths.map((p) => fs.readFileSync(p));
    // Step 1: multiview 4K texture enhancement (same guard as glb-worker-entry).
    if (isPixal3D && !skipTexture && mvBuffers.length >= 2) {
        try {
            rawGlbBuf = await (0, mv_texture_enhancer_1.enhanceGlbWithMultiview4K)(rawGlbBuf, mvBuffers);
        }
        catch (mvErr) {
            console.warn('[glb-postprocess-cli] enhanceGlbWithMultiview4K skipped:', mvErr?.message || mvErr);
        }
    }
    // Step 2: Pixal3D/Sprint3D models come out facing -Z; rotate 180 deg around Y (matches glb-worker-entry).
    let glbBuf;
    if (isPixal3D) {
        glbBuf = (0, mesh_server_1.rotateGlbY180)(rawGlbBuf);
    }
    else if (isPaint) {
        glbBuf = await (0, paint_glb_1.normalizePaintedGlbPbr)(rawGlbBuf, job.prompt || undefined);
    }
    else {
        glbBuf = rawGlbBuf;
    }
    // Step 3: parse for print stats (same as glb-worker-entry).
    const parsed = (0, mesh_server_1.parseGlbToPrintableMesh)(glbBuf, 100);
    // Step 4: meshopt + WebP compression (same as glb-worker-entry).
    const compressedGlb = await (0, glb_compress_1.compressGlbBuffer)(glbBuf);
    fs.writeFileSync(outGlbPath, compressedGlb);
    return {
        stats: parsed.stats,
        outBytes: compressedGlb.length,
    };
}
function parseFlagArgs(argv) {
    const job = {};
    for (let i = 0; i < argv.length; i += 1) {
        const arg = argv[i];
        if (arg === '--in' && i + 1 < argv.length) {
            job.rawGlb = argv[++i];
        }
        else if (arg === '--out' && i + 1 < argv.length) {
            job.outGlb = argv[++i];
        }
        else if (arg === '--views-dir' && i + 1 < argv.length) {
            job.viewsDir = argv[++i];
        }
        else if (arg === '--view-count' && i + 1 < argv.length) {
            job.viewCount = Number(argv[++i]);
        }
        else if (arg === '--skip-texture') {
            job.skipTexture = true;
        }
        else if (arg === '--no-pixal3d') {
            job.isPixal3D = false;
        }
        else if (arg === '--paint') {
            job.isPaint = true;
        }
        else if (arg === '--prompt' && i + 1 < argv.length) {
            job.prompt = argv[++i];
        }
    }
    return job;
}
async function runDaemon() {
    const origStdoutWrite = process.stdout.write.bind(process.stdout);
    const toStderr = (...args) => {
        console.error(...args);
    };
    console.log = toStderr;
    console.info = toStderr;
    console.debug = toStderr;
    console.warn = toStderr;
    // Pre-warm WASM meshoptimizer and native sharp/libvips once on daemon boot.
    try {
        await meshoptimizer_1.MeshoptEncoder.ready;
        await meshoptimizer_1.MeshoptDecoder.ready;
        await (0, sharp_1.default)({
            create: {
                width: 2,
                height: 2,
                channels: 4,
                background: { r: 0, g: 0, b: 0, alpha: 255 },
            },
        })
            .webp({ quality: 82 })
            .toBuffer();
    }
    catch (warmErr) {
        console.error('[glb-postprocess-cli] Daemon pre-warm notice:', warmErr?.message || warmErr);
    }
    const rl = readline.createInterface({
        input: process.stdin,
        crlfDelay: Infinity,
        terminal: false,
    });
    for await (const rawLine of rl) {
        const line = rawLine.trim();
        if (!line)
            continue;
        let reqId = null;
        try {
            const req = JSON.parse(line);
            reqId = req?.id ?? null;
            if (req?.ping) {
                origStdoutWrite(JSON.stringify({ id: reqId, ok: true, stats: null, error: null }) + '\n');
                continue;
            }
            const res = await processJob(req);
            origStdoutWrite(JSON.stringify({
                id: reqId,
                ok: true,
                stats: res.stats,
                outBytes: res.outBytes,
                error: null,
            }) + '\n');
        }
        catch (err) {
            origStdoutWrite(JSON.stringify({
                id: reqId,
                ok: false,
                stats: null,
                error: err?.message || String(err),
            }) + '\n');
        }
    }
    process.exit(0);
}
async function main() {
    const argv = process.argv.slice(2);
    if (argv.includes('--daemon')) {
        await runDaemon();
        return;
    }
    const firstArg = argv[0];
    if (!firstArg) {
        throw new Error('Usage: node glb_postprocess_cli.cjs <jobJsonPath> | --in <rawGlb> --out <outGlb> | --daemon');
    }
    if (firstArg.startsWith('--')) {
        const job = parseFlagArgs(argv);
        const res = await processJob(job);
        console.log(JSON.stringify({ ok: true, stats: res.stats, outBytes: res.outBytes }));
        return;
    }
    const jobJsonPath = firstArg;
    const job = JSON.parse(fs.readFileSync(jobJsonPath, 'utf8'));
    const resultPath = `${jobJsonPath}.result.json`;
    const res = await processJob(job);
    fs.writeFileSync(resultPath, JSON.stringify({
        ok: true,
        stats: res.stats,
        outBytes: res.outBytes,
    }));
}
main()
    .then(() => {
    process.exit(0);
})
    .catch((err) => {
    console.error('[glb-postprocess-cli] Fatal:', err?.message || err);
    process.exit(1);
});


/***/ }),

/***/ 758:
/***/ (function(__unused_webpack_module, exports, __webpack_require__) {


var __importDefault = (this && this.__importDefault) || function (mod) {
    return (mod && mod.__esModule) ? mod : { "default": mod };
};
Object.defineProperty(exports, "__esModule", ({ value: true }));
exports.enhanceGlbWithMultiview4K = enhanceGlbWithMultiview4K;
const sharp_1 = __importDefault(__webpack_require__(288));
const CANONICAL_CAMERA_ANGLE_X = 0.3490658503988659;
const CANONICAL_RADIUS = 3.1192049980163574;
const TAN_HALF = Math.tan(CANONICAL_CAMERA_ANGLE_X / 2.0);
const PHOTO_RES = 2048;
const ZBUF_RES = 1024;
const BASE_RES = 512;
function mapMeshToPhoto(vp, pu, pv) {
    // Bilinear sample of the local 16x16 registration grid (node centers at (g + 0.5) / 16).
    const gx = clamp(pu * 16 - 0.5, 0, 15);
    const gy = clamp(pv * 16 - 0.5, 0, 15);
    const x0 = Math.min(14, Math.floor(gx));
    const y0 = Math.min(14, Math.floor(gy));
    const tx = gx - x0;
    const ty = gy - y0;
    const i00 = y0 * 16 + x0;
    const i10 = i00 + 1;
    const i01 = i00 + 16;
    const i11 = i01 + 1;
    const du = (vp.localDuGrid[i00] * (1 - tx) + vp.localDuGrid[i10] * tx) * (1 - ty) +
        (vp.localDuGrid[i01] * (1 - tx) + vp.localDuGrid[i11] * tx) * ty;
    const dv = (vp.localDvGrid[i00] * (1 - tx) + vp.localDvGrid[i10] * tx) * (1 - ty) +
        (vp.localDvGrid[i01] * (1 - tx) + vp.localDvGrid[i11] * tx) * ty;
    const u = vp.regCxP + (pu + du - vp.regCxM) * vp.regScaleU + vp.regDu;
    const v = vp.regCyP + (pv + dv - vp.regCyM) * vp.regScaleV + vp.regDv;
    return [clamp(u, 0.002, 0.998), clamp(v, 0.002, 0.998)];
}
function mapToCamX(camIndex, mx, _my, mz) {
    switch (camIndex) {
        case 0:
            return mx;
        case 1:
            return -mz;
        case 2:
            return -mx;
        default:
            return mz;
    }
}
function mapToCamZ(camIndex, mx, _my, mz) {
    switch (camIndex) {
        case 0:
            return mz;
        case 1:
            return mx;
        case 2:
            return -mz;
        default:
            return -mx;
    }
}
function parseGlbV2(glbBuffer) {
    if (glbBuffer.length < 20)
        return null;
    if (glbBuffer.readUInt32LE(0) !== 0x46546c67 || glbBuffer.readUInt32LE(4) !== 2)
        return null;
    let offset = 12;
    let gltf = null;
    let bin = Buffer.alloc(0);
    while (offset + 8 <= glbBuffer.length) {
        const chunkLen = glbBuffer.readUInt32LE(offset);
        const chunkType = glbBuffer.readUInt32LE(offset + 4);
        const chunkData = glbBuffer.subarray(offset + 8, offset + 8 + chunkLen);
        if (chunkType === 0x4e4f534a) {
            gltf = JSON.parse(chunkData.toString('utf8').replace(/\0+$/, ''));
        }
        else if (chunkType === 0x004e4942) {
            bin = chunkData;
        }
        offset += 8 + chunkLen;
    }
    if (!gltf || !Array.isArray(gltf.bufferViews) || !Array.isArray(gltf.meshes))
        return null;
    return { gltf, bin };
}
function buildGlbV2(gltf, bin) {
    const jsonRaw = Buffer.from(JSON.stringify(gltf), 'utf8');
    const jsonPad = (4 - (jsonRaw.length % 4)) % 4;
    const jsonLen = jsonRaw.length + jsonPad;
    const jsonChunk = Buffer.alloc(jsonLen, 0x20);
    jsonRaw.copy(jsonChunk);
    const binPad = (4 - (bin.length % 4)) % 4;
    const binLen = bin.length + binPad;
    const binChunk = Buffer.alloc(binLen, 0x00);
    bin.copy(binChunk);
    const totalLen = 12 + 8 + jsonLen + 8 + binLen;
    const out = Buffer.alloc(totalLen);
    out.writeUInt32LE(0x46546c67, 0);
    out.writeUInt32LE(2, 4);
    out.writeUInt32LE(totalLen, 8);
    out.writeUInt32LE(jsonLen, 12);
    out.writeUInt32LE(0x4e4f534a, 16);
    jsonChunk.copy(out, 20);
    const binHdrOff = 20 + jsonLen;
    out.writeUInt32LE(binLen, binHdrOff);
    out.writeUInt32LE(0x004e4942, binHdrOff + 4);
    binChunk.copy(out, binHdrOff + 8);
    return out;
}
function componentByteSize(componentType) {
    switch (componentType) {
        case 5120:
        case 5121:
            return 1;
        case 5122:
        case 5123:
            return 2;
        case 5125:
        case 5126:
        default:
            return 4;
    }
}
function readScalar(dv, off, componentType, normalized) {
    switch (componentType) {
        case 5120: {
            const v = dv.getInt8(off);
            return normalized ? Math.max(v / 127, -1) : v;
        }
        case 5121: {
            const v = dv.getUint8(off);
            return normalized ? v / 255 : v;
        }
        case 5122: {
            const v = dv.getInt16(off, true);
            return normalized ? Math.max(v / 32767, -1) : v;
        }
        case 5123: {
            const v = dv.getUint16(off, true);
            return normalized ? v / 65535 : v;
        }
        case 5125:
            return dv.getUint32(off, true);
        case 5126:
        default:
            return dv.getFloat32(off, true);
    }
}
function decodeVecAccessor(gltf, bin, accessorIdx, comps) {
    const acc = gltf.accessors?.[accessorIdx];
    if (!acc || acc.bufferView === undefined) {
        throw new Error(`Invalid accessor ${accessorIdx}`);
    }
    const bv = gltf.bufferViews[acc.bufferView];
    const compSize = componentByteSize(acc.componentType);
    const stride = bv.byteStride || compSize * comps;
    const baseOff = (bv.byteOffset || 0) + (acc.byteOffset || 0);
    if (acc.componentType === 5126 &&
        stride === 4 * comps &&
        (bin.byteOffset + baseOff) % 4 === 0) {
        return new Float32Array(bin.buffer, bin.byteOffset + baseOff, acc.count * comps);
    }
    const out = new Float32Array(acc.count * comps);
    const dv = new DataView(bin.buffer, bin.byteOffset, bin.byteLength);
    const norm = Boolean(acc.normalized);
    for (let i = 0; i < acc.count; i++) {
        const off = baseOff + i * stride;
        for (let c = 0; c < comps; c++) {
            out[i * comps + c] = readScalar(dv, off + c * compSize, acc.componentType, norm);
        }
    }
    return out;
}
function decodeIndexAccessor(gltf, bin, accessorIdx) {
    const acc = gltf.accessors[accessorIdx];
    const bv = gltf.bufferViews[acc.bufferView];
    const compSize = componentByteSize(acc.componentType);
    const stride = bv.byteStride || compSize;
    const baseOff = (bv.byteOffset || 0) + (acc.byteOffset || 0);
    if (acc.componentType === 5125 && stride === 4 && (bin.byteOffset + baseOff) % 4 === 0) {
        return new Uint32Array(bin.buffer, bin.byteOffset + baseOff, acc.count);
    }
    const out = new Uint32Array(acc.count);
    const dv = new DataView(bin.buffer, bin.byteOffset, bin.byteLength);
    for (let i = 0; i < acc.count; i++) {
        out[i] = readScalar(dv, baseOff + i * stride, acc.componentType, false);
    }
    return out;
}
function computeCanonicalNormals(pos, idx) {
    const nVerts = pos.length / 3;
    const nrms = new Float32Array(pos.length);
    for (let t = 0; t + 2 < idx.length; t += 3) {
        const i0 = idx[t] * 3;
        const i1 = idx[t + 1] * 3;
        const i2 = idx[t + 2] * 3;
        const ax = -pos[i0], ay = pos[i0 + 1], az = -pos[i0 + 2];
        const ux = -pos[i1] - ax, uy = pos[i1 + 1] - ay, uz = -pos[i1 + 2] - az;
        const vx = -pos[i2] - ax, vy = pos[i2 + 1] - ay, vz = -pos[i2 + 2] - az;
        const nx = uy * vz - uz * vy;
        const ny = uz * vx - ux * vz;
        const nz = ux * vy - uy * vx;
        nrms[i0] += nx;
        nrms[i0 + 1] += ny;
        nrms[i0 + 2] += nz;
        nrms[i1] += nx;
        nrms[i1 + 1] += ny;
        nrms[i1 + 2] += nz;
        nrms[i2] += nx;
        nrms[i2 + 1] += ny;
        nrms[i2 + 2] += nz;
    }
    for (let i = 0; i < nVerts; i++) {
        const o = i * 3;
        const len = Math.hypot(nrms[o], nrms[o + 1], nrms[o + 2]) || 1;
        nrms[o] = -nrms[o] / len;
        nrms[o + 1] = nrms[o + 1] / len;
        nrms[o + 2] = -nrms[o + 2] / len;
    }
    return nrms;
}
function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
}
function smoothstep(edge0, edge1, x) {
    const t = clamp((x - edge0) / Math.max(1e-6, edge1 - edge0), 0, 1);
    return t * t * (3 - 2 * t);
}
/**
 * Separable sliding-window minimum or maximum over a 2D Float32 buffer using an O(N) monotonic deque.
 */
function separableMinMax(src, w, h, r, isMax) {
    const tmp = new Float32Array(w * h);
    const dst = new Float32Array(w * h);
    const qIdx = new Int32Array(Math.max(w, h) + 2);
    for (let y = 0; y < h; y++) {
        const row = y * w;
        let head = 0;
        let tail = 0;
        for (let i = 0; i < Math.min(r, w); i++) {
            const val = src[row + i];
            while (tail > head && (isMax ? src[row + qIdx[tail - 1]] <= val : src[row + qIdx[tail - 1]] >= val)) {
                tail--;
            }
            qIdx[tail++] = i;
        }
        for (let x = 0; x < w; x++) {
            const addX = x + r;
            if (addX < w) {
                const val = src[row + addX];
                while (tail > head && (isMax ? src[row + qIdx[tail - 1]] <= val : src[row + qIdx[tail - 1]] >= val)) {
                    tail--;
                }
                qIdx[tail++] = addX;
            }
            if (qIdx[head] < x - r)
                head++;
            tmp[row + x] = src[row + qIdx[head]];
        }
    }
    for (let x = 0; x < w; x++) {
        let head = 0;
        let tail = 0;
        for (let i = 0; i < Math.min(r, h); i++) {
            const val = tmp[i * w + x];
            while (tail > head && (isMax ? tmp[qIdx[tail - 1] * w + x] <= val : tmp[qIdx[tail - 1] * w + x] >= val)) {
                tail--;
            }
            qIdx[tail++] = i;
        }
        for (let y = 0; y < h; y++) {
            const addY = y + r;
            if (addY < h) {
                const val = tmp[addY * w + x];
                while (tail > head && (isMax ? tmp[qIdx[tail - 1] * w + x] <= val : tmp[qIdx[tail - 1] * w + x] >= val)) {
                    tail--;
                }
                qIdx[tail++] = addY;
            }
            if (qIdx[head] < y - r)
                head++;
            dst[y * w + x] = tmp[qIdx[head] * w + x];
        }
    }
    return dst;
}
/**
 * #210/#124 High-contrast lettering & ornament relief: 2 passes of local conformant watertight
 * triangle subdivision (0 T-junctions) + neural-bump pre-flattening + crisp +0.72 mm 3D embossing.
 *
 * CuMesh decimates flat surfaces (like the red heart arch under "BELGOROD") into coarse 0.8-1.8 mm
 * triangles, wider than the 0.65 mm strokes, and leaves lumpy half-melted neural bumps. Vertex-only
 * displacement cannot sharpen strokes narrower than one coarse triangle, so high-contrast zones are
 * first subdivided locally (2 passes, 0 T-junctions, UV-seam safe), the neural mush is ironed flat
 * on the letter base, and the signed relief is re-evaluated and embossed at +0.72 mm.
 * Returns null when nothing is active (caller keeps the original GLB untouched).
 */
function evaluateContrastAtPoint(views, px, py, pz, wnx, wny, wnz) {
    // Canonical transform: mx = -px, my = py, mz = -pz; nx = -wnx, ny = wny, nz = -wnz
    const mx = -px, my = py, mz = -pz;
    const nx = -wnx, ny = wny, nz = -wnz;
    const rgbFine = new Float64Array(3);
    const rgbLow = new Float64Array(3);
    let wSum = 0;
    let wSigned = 0;
    let wMaxContrast = 0;
    // Cross-View Sign Coherence: track how strongly different camera views agree on whether this
    // 3D point is a bright raised feature (signed > 0) vs a dark recessed feature (signed < 0).
    let posWeight = 0;
    let negWeight = 0;
    for (let vi = 0; vi < views.length; vi++) {
        const vp = views[vi];
        const cx = mapToCamX(vp.camIndex, mx, my, mz);
        const cz = mapToCamZ(vp.camIndex, mx, my, mz);
        const cnx = mapToCamX(vp.camIndex, nx, ny, nz);
        const cnz = mapToCamZ(vp.camIndex, nx, ny, nz);
        const pDepth = Math.max(0.05, CANONICAL_RADIUS - cz);
        const rLen = Math.hypot(cx, my, pDepth) || 1;
        const nLen = Math.hypot(cnx, ny, cnz) || 1;
        const cosTheta = (-cx * cnx - my * ny + pDepth * cnz) / (rLen * nLen);
        if (cosTheta <= 0.48)
            continue;
        const pu = 0.5 + cx / (2 * pDepth * TAN_HALF);
        const pv = 0.5 - my / (2 * pDepth * TAN_HALF);
        if (pu <= 0.002 || pu >= 0.998 || pv <= 0.002 || pv >= 0.998)
            continue;
        // Strictly unoccluded front-most surface (no silhouette swelling).
        const zDiffNear = pDepth - sampleFloatNearest(vp.zMinNear, ZBUF_RES, pu, pv);
        const zSlopeBias = 0.0022 / Math.max(0.20, cosTheta);
        const zNearLo = 0.004 + zSlopeBias;
        if (zDiffNear > zNearLo + 0.006)
            continue;
        const zDiffWide = pDepth - sampleFloatBilinear(vp.zMinWide, ZBUF_RES, pu, pv);
        if (zDiffWide >= 0.06)
            continue;
        let [puPhoto, pvPhoto] = mapMeshToPhoto(vp, pu, pv);
        if (vp.camIndex === 1 || vp.camIndex === 3) {
            puPhoto = clamp(puPhoto + vp.uShiftByRow[clamp(Math.floor(pv * ZBUF_RES), 0, ZBUF_RES - 1)], 0.002, 0.998);
        }
        const erodedA = sampleFloatBilinear(vp.erodedAlpha, PHOTO_RES, puPhoto, pvPhoto);
        if (erodedA < 0.92)
            continue; // strictly away from the outer silhouette rim
        // 5-tap cross anti-aliased sample (~1.2px radius on 2048px) prevents sub-triangle aliasing on letter edges
        const duPx = 1.15 / PHOTO_RES;
        sampleRgbBilinear(vp.photoRgb, PHOTO_RES, puPhoto, pvPhoto, rgbFine);
        const rF = rgbFine[0], gF = rgbFine[1], bF = rgbFine[2];
        let lumaFine = 0.4 * (0.299 * rF + 0.587 * gF + 0.114 * bF);
        sampleRgbBilinear(vp.photoRgb, PHOTO_RES, clamp(puPhoto - duPx, 0.002, 0.998), pvPhoto, rgbFine);
        lumaFine += 0.15 * (0.299 * rgbFine[0] + 0.587 * rgbFine[1] + 0.114 * rgbFine[2]);
        sampleRgbBilinear(vp.photoRgb, PHOTO_RES, clamp(puPhoto + duPx, 0.002, 0.998), pvPhoto, rgbFine);
        lumaFine += 0.15 * (0.299 * rgbFine[0] + 0.587 * rgbFine[1] + 0.114 * rgbFine[2]);
        sampleRgbBilinear(vp.photoRgb, PHOTO_RES, puPhoto, clamp(pvPhoto - duPx, 0.002, 0.998), rgbFine);
        lumaFine += 0.15 * (0.299 * rgbFine[0] + 0.587 * rgbFine[1] + 0.114 * rgbFine[2]);
        sampleRgbBilinear(vp.photoRgb, PHOTO_RES, puPhoto, clamp(pvPhoto + duPx, 0.002, 0.998), rgbFine);
        lumaFine += 0.15 * (0.299 * rgbFine[0] + 0.587 * rgbFine[1] + 0.114 * rgbFine[2]);
        sampleRgbBilinear(vp.photoLowRgb, PHOTO_RES, puPhoto, pvPhoto, rgbLow);
        const rL = rgbLow[0], gL = rgbLow[1], bL = rgbLow[2];
        const lumaLow = 0.299 * rL + 0.587 * gL + 0.114 * bL;
        const dL = (lumaFine - lumaLow) / 255;
        const dChroma = Math.max(Math.abs(rF - rL), Math.abs(gF - gL), Math.abs(bF - bL)) / 255;
        // Effective contrast: luminance detail OR strong chroma detail (colored ornaments on flat bases).
        const cMag = Math.max(Math.abs(dL), 0.75 * dChroma);
        if (cMag > wMaxContrast)
            wMaxContrast = cMag;
        if (cMag <= 0.115)
            continue;
        const mag = Math.tanh((cMag - 0.115) * 5.2);
        const signed = (dL >= -0.02 ? 1.0 : -0.35) * mag;
        const wView = (vp.camIndex === 0 ? 2.0 : vp.camIndex === 2 ? 1.4 : 0.6) *
            smoothstep(0.48, 0.78, cosTheta) *
            smoothstep(0.90, 0.98, erodedA);
        wSum += wView;
        wSigned += wView * signed;
        if (signed > 0)
            posWeight += wView;
        else if (signed < 0)
            negWeight += wView;
    }
    // Cross-View Sign Coherence bail-out: two different camera views strongly disagree on whether
    // this point is a raised bright feature vs a recessed dark one -- the exact signature of
    // mismatched random 4-view baubles/tinsel/pine-needle noise (#224 Christmas tree). Real
    // lettering & emblems on smooth surfaces (#210 "БЕЛГОРОД", #209 "HTUOY") stay sign-coherent.
    if (posWeight > 0.35 && negWeight > 0.35) {
        return { contrast: 0, signed: 0, active: false };
    }
    return {
        contrast: wMaxContrast,
        signed: wSum > 0 ? wSigned / wSum : 0,
        active: wMaxContrast > 0.115,
    };
}
/**
 * Local Base-Surface Normal Smoothness Gate (#224 fix): a group sits on a locally smooth printable
 * surface iff the average dot product of its welded normal against its 1-ring neighbor groups'
 * normals is >= 0.89 (mean dihedral angle <= ~27 deg). Flat plaques, curved heart arches (#210
 * "БЕЛГОРОД"), ram bodies and baseball-cap panels (#209 "HTUOY") measure 0.94..0.999 -> 100%
 * preserved; jagged pine-needle tips, fur tufts and tangled branches (#224) twist sharply every
 * 1-2 mm (mean dot < 0.85) -> zero contrast, zero mush embossing.
 * Returns a Uint8Array: 1 = locally smooth (relief allowed), 0 = chaotic speckle (relief blocked).
 */
function computeGroupNormalSmoothness(idx, groupOf, weldNx, weldNy, weldNz, nGroups) {
    const nbrDotSum = new Float64Array(nGroups);
    const nbrDotCnt = new Int32Array(nGroups);
    for (let t = 0; t + 2 < idx.length; t += 3) {
        const ga = groupOf[idx[t]];
        const gb = groupOf[idx[t + 1]];
        const gc = groupOf[idx[t + 2]];
        if (ga !== gb) {
            const d = weldNx[ga] * weldNx[gb] + weldNy[ga] * weldNy[gb] + weldNz[ga] * weldNz[gb];
            nbrDotSum[ga] += d;
            nbrDotCnt[ga]++;
            nbrDotSum[gb] += d;
            nbrDotCnt[gb]++;
        }
        if (gb !== gc) {
            const d = weldNx[gb] * weldNx[gc] + weldNy[gb] * weldNy[gc] + weldNz[gb] * weldNz[gc];
            nbrDotSum[gb] += d;
            nbrDotCnt[gb]++;
            nbrDotSum[gc] += d;
            nbrDotCnt[gc]++;
        }
        if (gc !== ga) {
            const d = weldNx[gc] * weldNx[ga] + weldNy[gc] * weldNy[ga] + weldNz[gc] * weldNz[ga];
            nbrDotSum[gc] += d;
            nbrDotCnt[gc]++;
            nbrDotSum[ga] += d;
            nbrDotCnt[ga]++;
        }
    }
    const smooth = new Uint8Array(nGroups);
    for (let g = 0; g < nGroups; g++) {
        smooth[g] = nbrDotCnt[g] > 0 && nbrDotSum[g] / nbrDotCnt[g] >= 0.89 ? 1 : 0;
    }
    return smooth;
}
/**
 * 2 passes of local conformant watertight triangle subdivision over high-contrast zones only.
 *
 * Zero T-junctions: a 3D edge (gMin, gMax) is split iff ANY triangle sharing that 3D geometric edge
 * votes to split it (endpoint or 3D-edge midpoint contrast > 0.115, edge longer than 0.45%/0.24% of
 * span per pass), so every adjacent triangle -- even across a UV seam -- agrees 100% on the split.
 * Zero UV distortion: midpoint vertices are cached by vertex-index pair (min, max), so adjacent
 * triangles within one UV island reuse the exact same vertex 0.5*(posA+posB), normalize(nA+nB),
 * 0.5*(uvA+uvB); across a UV seam both sides create their midpoint at the exact same 3D position,
 * staying 100.00% geometrically watertight with zero UV stretching.
 */
function subdivideHighContrastZone(pos, nrm, uv, idx, views, meshSpan) {
    const nVerts = pos.length / 3;
    if (nVerts < 3 || idx.length < 3)
        return null;
    const buildGroups = (pts) => {
        const nV = pts.length / 3;
        const posKey = new Map();
        const groupOf = new Int32Array(nV);
        const groupRep = new Int32Array(nV).fill(-1);
        let nGroups = 0;
        for (let i = 0; i < nV; i++) {
            const o = i * 3;
            const key = Math.round(pts[o] * 100000) + '|' + Math.round(pts[o + 1] * 100000) + '|' + Math.round(pts[o + 2] * 100000);
            let g = posKey.get(key);
            if (g === undefined) {
                g = nGroups++;
                posKey.set(key, g);
                groupRep[g] = i;
            }
            groupOf[i] = g;
        }
        return { groupOf, groupRep, nGroups };
    };
    const buildWeldedNormals = (pts, nrms, groupOf, nGroups) => {
        const weldNx = new Float64Array(nGroups);
        const weldNy = new Float64Array(nGroups);
        const weldNz = new Float64Array(nGroups);
        for (let i = 0; i < pts.length / 3; i++) {
            const g = groupOf[i];
            const o = i * 3;
            weldNx[g] += nrms[o];
            weldNy[g] += nrms[o + 1];
            weldNz[g] += nrms[o + 2];
        }
        for (let g = 0; g < nGroups; g++) {
            const len = Math.hypot(weldNx[g], weldNy[g], weldNz[g]) || 1;
            weldNx[g] /= len;
            weldNy[g] /= len;
            weldNz[g] /= len;
        }
        return { weldNx, weldNy, weldNz };
    };
    let curPos = pos;
    let curNrm = nrm;
    let curUv = uv;
    let curIdx = idx;
    let totalAdded = 0;
    for (let pass = 0; pass < 2; pass++) {
        const minEdge = (pass === 0 ? 0.0045 : 0.0024) * meshSpan;
        const nV = curPos.length / 3;
        const { groupOf: gOf, groupRep, nGroups: nG } = buildGroups(curPos);
        const { weldNx, weldNy, weldNz } = buildWeldedNormals(curPos, curNrm, gOf, nG);
        // ---- #224 fix: local base-surface normal smoothness gate (chaotic speckle block) ----
        const smoothGate = computeGroupNormalSmoothness(curIdx, gOf, weldNx, weldNy, weldNz, nG);
        // ---- Per-group contrast signal (recomputed each pass on current geometry) ----
        const groupContrast = new Float32Array(nG);
        let hotGroups = 0;
        for (let g = 0; g < nG; g++) {
            if (!smoothGate[g])
                continue; // chaotic speckle zone: zero contrast, zero relief
            const rep = groupRep[g];
            if (rep < 0)
                continue;
            const o = rep * 3;
            const ev = evaluateContrastAtPoint(views, curPos[o], curPos[o + 1], curPos[o + 2], weldNx[g], weldNy[g], weldNz[g]);
            groupContrast[g] = ev.contrast;
            if (groupContrast[g] > 0.115)
                hotGroups++;
        }
        // ---- #224 fix: 22% chaotic-speckle coverage bailout on the first pass ----
        if (pass === 0 && hotGroups > 0.22 * nG)
            return null;
        // ---- Vote per 3D edge (gMin, gMax): ANY adjacent triangle votes to split ----
        const edgeVote = new Map();
        const edgeKey = (a, b) => (a < b ? a * 2000003 + b : b * 2000003 + a);
        const voteSplit = (gA, gB) => {
            const k = edgeKey(gA, gB);
            if (edgeVote.get(k))
                return;
            const repA = groupRep[gA];
            const repB = groupRep[gB];
            if (repA < 0 || repB < 0)
                return;
            const oA = repA * 3, oB = repB * 3;
            const dx = curPos[oA] - curPos[oB];
            const dy = curPos[oA + 1] - curPos[oB + 1];
            const dz = curPos[oA + 2] - curPos[oB + 2];
            const len3d = Math.sqrt(dx * dx + dy * dy + dz * dz);
            if (len3d <= minEdge)
                return; // don't over-split tiny edges
            // Endpoint contrast check.
            if ((groupContrast[gA] || 0) > 0.115 || (groupContrast[gB] || 0) > 0.115) {
                edgeVote.set(k, true);
                return;
            }
            // 3D edge midpoint contrast check.
            const pmx = 0.5 * (curPos[oA] + curPos[oB]);
            const pmy = 0.5 * (curPos[oA + 1] + curPos[oB + 1]);
            const pmz = 0.5 * (curPos[oA + 2] + curPos[oB + 2]);
            let mnx = weldNx[gA] + weldNx[gB];
            let mny = weldNy[gA] + weldNy[gB];
            let mnz = weldNz[gA] + weldNz[gB];
            const mLen = Math.hypot(mnx, mny, mnz) || 1;
            mnx /= mLen;
            mny /= mLen;
            mnz /= mLen;
            const evMid = evaluateContrastAtPoint(views, pmx, pmy, pmz, mnx, mny, mnz);
            if (evMid.contrast > 0.115)
                edgeVote.set(k, true);
        };
        for (let t = 0; t + 2 < curIdx.length; t += 3) {
            const i0 = curIdx[t], i1 = curIdx[t + 1], i2 = curIdx[t + 2];
            const g0 = gOf[i0], g1 = gOf[i1], g2 = gOf[i2];
            // Only triangles touching a high-contrast zone vote.
            if ((groupContrast[g0] || 0) <= 0.115 && (groupContrast[g1] || 0) <= 0.115 && (groupContrast[g2] || 0) <= 0.115)
                continue;
            voteSplit(g0, g1);
            voteSplit(g1, g2);
            voteSplit(g2, g0);
        }
        if (edgeVote.size === 0)
            break;
        // ---- Conformant split with midpoint cache by vertex-index pair ----
        const midCache = new Map();
        const midKey = (a, b) => (a < b ? a * 2000003 + b : b * 2000003 + a);
        // BUG #1 FIX: curPos/curNrm/curUv are fixed-length Float32Arrays -- writing past .length
        // silently fails, so midpoints must be pushed into growable JS arrays and re-packed at
        // the end of the pass.
        const posList = Array.from(curPos);
        const nrmList = Array.from(curNrm);
        const uvList = Array.from(curUv);
        const getMidpoint = (iA, iB) => {
            const k = midKey(iA, iB);
            const cached = midCache.get(k);
            if (cached !== undefined)
                return cached;
            const oA = iA * 3, oB = iB * 3;
            const newIdx = posList.length / 3;
            const mx = 0.5 * (curPos[oA] + curPos[oB]);
            const my = 0.5 * (curPos[oA + 1] + curPos[oB + 1]);
            const mz = 0.5 * (curPos[oA + 2] + curPos[oB + 2]);
            let mnx = curNrm[oA] + curNrm[oB];
            let mny = curNrm[oA + 1] + curNrm[oB + 1];
            let mnz = curNrm[oA + 2] + curNrm[oB + 2];
            const mLen = Math.hypot(mnx, mny, mnz) || 1;
            const uA = iA * 2, uB = iB * 2;
            posList.push(mx, my, mz);
            nrmList.push(mnx / mLen, mny / mLen, mnz / mLen);
            uvList.push(0.5 * (curUv[uA] + curUv[uB]), 0.5 * (curUv[uA + 1] + curUv[uB + 1]));
            midCache.set(k, newIdx);
            return newIdx;
        };
        const splitFlag = (iA, iB) => {
            const gA = gOf[iA], gB = gOf[iB];
            return !!edgeVote.get(edgeKey(gA, gB));
        };
        const newTris = [];
        const baseTriCount = curIdx.length / 3;
        const triCap = baseTriCount + 220000;
        for (let t = 0; t + 2 < curIdx.length; t += 3) {
            const i0 = curIdx[t], i1 = curIdx[t + 1], i2 = curIdx[t + 2];
            const s01 = splitFlag(i0, i1);
            const s12 = splitFlag(i1, i2);
            const s20 = splitFlag(i2, i0);
            const nSplit = (s01 ? 1 : 0) + (s12 ? 1 : 0) + (s20 ? 1 : 0);
            if (nSplit === 0) {
                newTris.push(i0, i1, i2);
                continue;
            }
            if (newTris.length / 3 > triCap) {
                newTris.push(i0, i1, i2);
                continue;
            }
            if (nSplit === 3) {
                const m01 = getMidpoint(i0, i1);
                const m12 = getMidpoint(i1, i2);
                const m20 = getMidpoint(i2, i0);
                newTris.push(i0, m01, m20, m01, i1, m12, m20, m12, i2, m01, m12, m20);
            }
            else if (nSplit === 2) {
                // Rotate so the two split edges are 01 and 12 with midpoints m01, m12.
                if (s01 && s12) {
                    const m01 = getMidpoint(i0, i1);
                    const m12 = getMidpoint(i1, i2);
                    newTris.push(i0, m01, m12, m01, i1, m12, i0, m12, i2);
                }
                else if (s12 && s20) {
                    const m12 = getMidpoint(i1, i2);
                    const m20 = getMidpoint(i2, i0);
                    newTris.push(i1, m12, m20, m12, i2, m20, i1, m20, i0);
                }
                else {
                    // s20 && s01 -> rotate to (i2, i0, i1) so split edges are 01 and 12.
                    const m20 = getMidpoint(i2, i0);
                    const m01 = getMidpoint(i0, i1);
                    newTris.push(i2, m20, m01, m20, i0, m01, i2, m01, i1);
                }
            }
            else {
                // 1 split edge: rotate so it is edge 01 with midpoint m01.
                if (s01) {
                    const m01 = getMidpoint(i0, i1);
                    newTris.push(i0, m01, i2, m01, i1, i2);
                }
                else if (s12) {
                    const m12 = getMidpoint(i1, i2);
                    newTris.push(i1, m12, i0, m12, i2, i0);
                }
                else {
                    const m20 = getMidpoint(i2, i0);
                    newTris.push(i2, m20, i1, m20, i0, i1);
                }
            }
        }
        const addedTris = newTris.length / 3 - baseTriCount;
        if (addedTris <= 0)
            break;
        curPos = new Float32Array(posList);
        curNrm = new Float32Array(nrmList);
        curUv = new Float32Array(uvList);
        curIdx = new Uint32Array(newTris);
        totalAdded += addedTris;
        if (totalAdded > 180000)
            break;
    }
    if (totalAdded === 0)
        return null;
    return { pos: curPos, nrm: curNrm, uv: curUv, idx: curIdx, addedTris: totalAdded };
}
/**
 * #210/#124 High-contrast 3D relief pipeline: subdivides high-contrast zones (2 conformant passes),
 * pre-flattens neural mush on the letter base, then embosses crisp +0.72 mm signed relief.
 * Returns the updated (pos, nrm, uv, idx) arrays; the caller appends fresh bufferViews.
 */
function applyHighContrast3DRelief(gltf, _bin, posIn, idxIn, nrmIn, uvIn, views) {
    const prim = prim0(gltf);
    const posAcc = gltf.accessors?.[prim.attributes.POSITION];
    if (!posAcc || posAcc.componentType !== 5126 || posAcc.type !== 'VEC3')
        return null;
    const nVertsIn = posIn.length / 3;
    if (nVertsIn < 3 || idxIn.length < 3)
        return null;
    // ---- Bounding-box span (amplitude + subdivision edge thresholds) ----
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < nVertsIn; i++) {
        const o = i * 3;
        if (posIn[o] < minX)
            minX = posIn[o];
        if (posIn[o] > maxX)
            maxX = posIn[o];
        if (posIn[o + 1] < minY)
            minY = posIn[o + 1];
        if (posIn[o + 1] > maxY)
            maxY = posIn[o + 1];
        if (posIn[o + 2] < minZ)
            minZ = posIn[o + 2];
        if (posIn[o + 2] > maxZ)
            maxZ = posIn[o + 2];
    }
    const meshSpan = Math.max(maxX - minX, maxY - minY, maxZ - minZ);
    if (!(meshSpan > 0))
        return null;
    // ---- 2 passes of local conformant watertight subdivision over high-contrast zones ----
    const sub = subdivideHighContrastZone(posIn, nrmIn, uvIn, idxIn, views, meshSpan);
    const pos = sub ? sub.pos : posIn;
    const nrm = sub ? sub.nrm : nrmIn;
    const uv = sub ? sub.uv : uvIn;
    const idx = sub ? sub.idx : idxIn;
    const addedTris = sub ? sub.addedTris : 0;
    const nVerts = pos.length / 3;
    // ---- Rebuild 3D position groups on the (possibly subdivided) mesh ----
    const posKey = new Map();
    const groupRep = new Int32Array(nVerts).fill(-1);
    const groupOf = new Int32Array(nVerts);
    let nGroups = 0;
    for (let i = 0; i < nVerts; i++) {
        const o = i * 3;
        const key = Math.round(pos[o] * 100000) + '|' + Math.round(pos[o + 1] * 100000) + '|' + Math.round(pos[o + 2] * 100000);
        let g = posKey.get(key);
        if (g === undefined) {
            g = nGroups++;
            posKey.set(key, g);
            groupRep[g] = i;
        }
        groupOf[i] = g;
    }
    // ---- Welded unit 3D surface normal per unique 3D position (average nrm across twins) ----
    const weldNx = new Float64Array(nGroups);
    const weldNy = new Float64Array(nGroups);
    const weldNz = new Float64Array(nGroups);
    for (let i = 0; i < nVerts; i++) {
        const g = groupOf[i];
        const o = i * 3;
        weldNx[g] += nrm[o];
        weldNy[g] += nrm[o + 1];
        weldNz[g] += nrm[o + 2];
    }
    for (let g = 0; g < nGroups; g++) {
        const len = Math.hypot(weldNx[g], weldNy[g], weldNz[g]) || 1;
        weldNx[g] /= len;
        weldNy[g] /= len;
        weldNz[g] /= len;
    }
    // ---- #224 fix: local base-surface normal smoothness gate (chaotic speckle block) ----
    const smoothGate = computeGroupNormalSmoothness(idx, groupOf, weldNx, weldNy, weldNz, nGroups);
    // ---- Evaluate signed relief signal + active mask per unique 3D position ----
    const groupDisp = new Float32Array(nGroups);
    let activeMask = new Uint8Array(nGroups);
    let anyActive = false;
    let activeCount = 0;
    for (let g = 0; g < nGroups; g++) {
        if (!smoothGate[g])
            continue; // chaotic speckle zone: no embossing
        const rep = groupRep[g];
        const o = rep * 3;
        const ev = evaluateContrastAtPoint(views, pos[o], pos[o + 1], pos[o + 2], weldNx[g], weldNy[g], weldNz[g]);
        groupDisp[g] = ev.signed;
        if (ev.contrast > 0.09) {
            activeMask[g] = 1;
            anyActive = true;
            activeCount++;
        }
    }
    // ---- #224 fix: chaotic-speckle coverage bailout (raised 22% -> 29% so rich
    // folk-ornament/text models like #210 BELGOROD at 750k tris keep physical 3D relief) ----
    if (activeCount > 0.29 * nGroups)
        return null;
    if (!anyActive && addedTris === 0)
        return null;
    // ---- Dilate activeMask by 2 mesh-edge rings (letter's immediate base on the arch) ----
    for (let ring = 0; ring < 2; ring++) {
        const nbrSum = new Float32Array(nGroups);
        for (let t = 0; t + 2 < idx.length; t += 3) {
            const ga = groupOf[idx[t]];
            const gb = groupOf[idx[t + 1]];
            const gc = groupOf[idx[t + 2]];
            if (ga !== gb) {
                nbrSum[ga] += activeMask[gb];
                nbrSum[gb] += activeMask[ga];
            }
            if (gb !== gc) {
                nbrSum[gb] += activeMask[gc];
                nbrSum[gc] += activeMask[gb];
            }
            if (gc !== ga) {
                nbrSum[gc] += activeMask[ga];
                nbrSum[ga] += activeMask[gc];
            }
        }
        const nextMask = new Uint8Array(nGroups);
        for (let g = 0; g < nGroups; g++) {
            nextMask[g] = activeMask[g] || nbrSum[g] > 0 ? 1 : 0;
        }
        activeMask = nextMask;
    }
    // ---- Pre-flatten neural mush bumps ONLY on activeMask groups (3 normal-component Laplacian passes) ----
    // For each activeMask[g]: average 3D position avgP of its 1-ring neighbor groups, project
    // (avgP - p_g) onto weldN[g], and move p_g += 0.55 * dot(avgP - p_g, weldN[g]) * weldN[g].
    // This irons flat the ugly half-melted neural bumps while keeping the macro arch curvature intact
    // (only the normal component moves; tangential structure is preserved).
    for (let pass = 0; pass < 3; pass++) {
        const nbrSumX = new Float64Array(nGroups);
        const nbrSumY = new Float64Array(nGroups);
        const nbrSumZ = new Float64Array(nGroups);
        const nbrCnt = new Int32Array(nGroups);
        for (let t = 0; t + 2 < idx.length; t += 3) {
            const ga = groupOf[idx[t]];
            const gb = groupOf[idx[t + 1]];
            const gc = groupOf[idx[t + 2]];
            // BUG #2 FIX (part 1): read NEIGHBOR POSITIONS via group representatives, not raw twin
            // vertices -- twins that were never moved would otherwise drag the average back.
            const oa = groupRep[ga] * 3, ob = groupRep[gb] * 3, oc = groupRep[gc] * 3;
            if (ga !== gb) {
                if (activeMask[ga]) {
                    nbrSumX[ga] += pos[ob];
                    nbrSumY[ga] += pos[ob + 1];
                    nbrSumZ[ga] += pos[ob + 2];
                    nbrCnt[ga]++;
                }
                if (activeMask[gb]) {
                    nbrSumX[gb] += pos[oa];
                    nbrSumY[gb] += pos[oa + 1];
                    nbrSumZ[gb] += pos[oa + 2];
                    nbrCnt[gb]++;
                }
            }
            if (gb !== gc) {
                if (activeMask[gb]) {
                    nbrSumX[gb] += pos[oc];
                    nbrSumY[gb] += pos[oc + 1];
                    nbrSumZ[gb] += pos[oc + 2];
                    nbrCnt[gb]++;
                }
                if (activeMask[gc]) {
                    nbrSumX[gc] += pos[ob];
                    nbrSumY[gc] += pos[ob + 1];
                    nbrSumZ[gc] += pos[ob + 2];
                    nbrCnt[gc]++;
                }
            }
            if (gc !== ga) {
                if (activeMask[gc]) {
                    nbrSumX[gc] += pos[oa];
                    nbrSumY[gc] += pos[oa + 1];
                    nbrSumZ[gc] += pos[oa + 2];
                    nbrCnt[gc]++;
                }
                if (activeMask[ga]) {
                    nbrSumX[ga] += pos[oc];
                    nbrSumY[ga] += pos[oc + 1];
                    nbrSumZ[ga] += pos[oc + 2];
                    nbrCnt[ga]++;
                }
            }
        }
        // BUG #2 FIX (part 2): compute one shift per group, then apply it to ALL vertices of the
        // group (representative AND every UV-seam twin) so the mesh stays 100.00% watertight.
        const groupShift = new Float64Array(nGroups);
        for (let g = 0; g < nGroups; g++) {
            if (!activeMask[g] || nbrCnt[g] === 0)
                continue;
            const rep = groupRep[g];
            const o = rep * 3;
            const avgX = nbrSumX[g] / nbrCnt[g];
            const avgY = nbrSumY[g] / nbrCnt[g];
            const avgZ = nbrSumZ[g] / nbrCnt[g];
            const dot = (avgX - pos[o]) * weldNx[g] + (avgY - pos[o + 1]) * weldNy[g] + (avgZ - pos[o + 2]) * weldNz[g];
            groupShift[g] = 0.55 * dot;
        }
        for (let i = 0; i < nVerts; i++) {
            const g = groupOf[i];
            const k = groupShift[g];
            if (k === 0)
                continue;
            const o = i * 3;
            pos[o] += k * weldNx[g];
            pos[o + 1] += k * weldNy[g];
            pos[o + 2] += k * weldNz[g];
        }
    }
    // ---- Re-evaluate signed relief at the smoothed 3D positions ----
    for (let g = 0; g < nGroups; g++) {
        const rep = groupRep[g];
        const o = rep * 3;
        const ev = evaluateContrastAtPoint(views, pos[o], pos[o + 1], pos[o + 2], weldNx[g], weldNy[g], weldNz[g]);
        groupDisp[g] = ev.signed;
    }
    // ---- 1 light bevel pass: 0.72*self + 0.28*avg over mesh edges ----
    {
        const nbrSum = new Float64Array(nGroups);
        const nbrCnt = new Int32Array(nGroups);
        for (let t = 0; t + 2 < idx.length; t += 3) {
            const ga = groupOf[idx[t]];
            const gb = groupOf[idx[t + 1]];
            const gc = groupOf[idx[t + 2]];
            if (ga !== gb) {
                nbrSum[ga] += groupDisp[gb];
                nbrCnt[ga]++;
                nbrSum[gb] += groupDisp[ga];
                nbrCnt[gb]++;
            }
            if (gb !== gc) {
                nbrSum[gb] += groupDisp[gc];
                nbrCnt[gb]++;
                nbrSum[gc] += groupDisp[gb];
                nbrCnt[gc]++;
            }
            if (gc !== ga) {
                nbrSum[gc] += groupDisp[ga];
                nbrCnt[gc]++;
                nbrSum[ga] += groupDisp[gc];
                nbrCnt[ga]++;
            }
        }
        const nextDisp = new Float32Array(nGroups);
        for (let g = 0; g < nGroups; g++) {
            const avg = nbrCnt[g] > 0 ? nbrSum[g] / nbrCnt[g] : groupDisp[g];
            nextDisp[g] = 0.72 * groupDisp[g] + 0.28 * avg;
        }
        groupDisp.set(nextDisp);
    }
    // ---- Crisp +0.72 mm relief displacement along welded normals (watertight: twins share one vector) ----
    const maxAmp = 0.0072 * meshSpan; // 100 mm print -> +0.72 mm raised letters
    let displaced = 0;
    for (let i = 0; i < nVerts; i++) {
        const g = groupOf[i];
        const disp = groupDisp[g] * maxAmp;
        if (disp === 0)
            continue;
        displaced++;
        const o = i * 3;
        pos[o] += disp * weldNx[g];
        pos[o + 1] += disp * weldNy[g];
        pos[o + 2] += disp * weldNz[g];
    }
    if (displaced === 0 && addedTris === 0)
        return null;
    // ---- Recompute smooth vertex normals ----
    const newNrm = computeCanonicalNormals(pos, idx);
    console.log('[mv-tex-4k] 3D micro-relief: ' + nGroups + ' unique positions, ' + displaced + ' displaced vertices, ' +
        '+' + addedTris + ' subdivided triangles, span=' + meshSpan.toFixed(4) + ' maxAmp=' + maxAmp.toFixed(5));
    return { pos, nrm: newNrm, uv, idx, displaced, addedTris };
}
function prim0(gltf) {
    return gltf.meshes[0].primitives[0];
}
/**
 * Separable O(N) box blur over a 2D Float32 buffer using sliding accumulators with clamped borders.
 */
function separableBoxBlur(src, w, h, r) {
    const tmp = new Float32Array(w * h);
    const dst = new Float32Array(w * h);
    const win = 2 * r + 1;
    const inv = 1 / win;
    for (let y = 0; y < h; y++) {
        const row = y * w;
        let sum = src[row] * (r + 1);
        for (let k = 1; k <= r; k++)
            sum += src[row + Math.min(w - 1, k)];
        for (let x = 0; x < w; x++) {
            tmp[row + x] = sum * inv;
            const outX = Math.max(0, x - r);
            const inX = Math.min(w - 1, x + r + 1);
            sum += src[row + inX] - src[row + outX];
        }
    }
    for (let x = 0; x < w; x++) {
        let sum = tmp[x] * (r + 1);
        for (let k = 1; k <= r; k++)
            sum += tmp[Math.min(h - 1, k) * w + x];
        for (let y = 0; y < h; y++) {
            dst[y * w + x] = sum * inv;
            const outY = Math.max(0, y - r);
            const inY = Math.min(h - 1, y + r + 1);
            sum += tmp[inY * w + x] - tmp[outY * w + x];
        }
    }
    return dst;
}
function sampleFloatBilinear(buf, res, u, v) {
    const fx = clamp(u * res - 0.5, 0, res - 1);
    const fy = clamp(v * res - 0.5, 0, res - 1);
    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    const x1 = Math.min(res - 1, x0 + 1);
    const y1 = Math.min(res - 1, y0 + 1);
    const tx = fx - x0;
    const ty = fy - y0;
    const a00 = buf[y0 * res + x0];
    const a10 = buf[y0 * res + x1];
    const a01 = buf[y1 * res + x0];
    const a11 = buf[y1 * res + x1];
    return (a00 * (1 - tx) + a10 * tx) * (1 - ty) + (a01 * (1 - tx) + a11 * tx) * ty;
}
function sampleFloatNearest(buf, res, u, v) {
    const x = clamp(Math.floor(u * res), 0, res - 1);
    const y = clamp(Math.floor(v * res), 0, res - 1);
    return buf[y * res + x];
}
/**
 * Cliff-safe bilinear Z-buffer sampler: on smooth continuous slopes (2x2 depth spread <= 0.014,
 * e.g. steep 3D nose sidewalls, snouts, fenders) returns exact bilinear depth (zero false
 * self-occlusion); across true overhanging depth cliffs (spread > 0.014, e.g. nostril rim over
 * cheek, jaw over neck/hair, or silhouette border) returns the foreground minimum so foreground
 * edges never bleed across depth discontinuities.
 */
function sampleZSlopeSafe(zbuf, res, u, v) {
    const fx = clamp(u * res - 0.5, 0, res - 1);
    const fy = clamp(v * res - 0.5, 0, res - 1);
    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    const x1 = Math.min(res - 1, x0 + 1);
    const y1 = Math.min(res - 1, y0 + 1);
    const z00 = zbuf[y0 * res + x0];
    const z10 = zbuf[y0 * res + x1];
    const z01 = zbuf[y1 * res + x0];
    const z11 = zbuf[y1 * res + x1];
    const zMin = Math.min(z00, z10, z01, z11);
    const zMax = Math.max(z00, z10, z01, z11);
    if (zMax >= 1e8 || zMax - zMin > 0.014) {
        return { z: zMin, isCliff: true };
    }
    const tx = fx - x0;
    const ty = fy - y0;
    const zBil = (z00 * (1 - tx) + z10 * tx) * (1 - ty) +
        (z01 * (1 - tx) + z11 * tx) * ty;
    return { z: zBil, isCliff: false };
}
function sampleRgbBilinear(rgb, res, u, v, outRgb) {
    const fx = clamp(u * res - 0.5, 0, res - 1);
    const fy = clamp(v * res - 0.5, 0, res - 1);
    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    const x1 = Math.min(res - 1, x0 + 1);
    const y1 = Math.min(res - 1, y0 + 1);
    const tx = fx - x0;
    const ty = fy - y0;
    const w00 = (1 - tx) * (1 - ty);
    const w10 = tx * (1 - ty);
    const w01 = (1 - tx) * ty;
    const w11 = tx * ty;
    const o00 = (y0 * res + x0) * 3;
    const o10 = (y0 * res + x1) * 3;
    const o01 = (y1 * res + x0) * 3;
    const o11 = (y1 * res + x1) * 3;
    outRgb[0] = rgb[o00] * w00 + rgb[o10] * w10 + rgb[o01] * w01 + rgb[o11] * w11;
    outRgb[1] = rgb[o00 + 1] * w00 + rgb[o10 + 1] * w10 + rgb[o01 + 1] * w01 + rgb[o11 + 1] * w11;
    outRgb[2] = rgb[o00 + 2] * w00 + rgb[o10 + 2] * w10 + rgb[o01 + 2] * w01 + rgb[o11 + 2] * w11;
}
/**
 * Zero-allocation Catmull-Rom bicubic RGB sampler.
 */
function sampleRgbBicubic(rgb, res, u, v, outRgb) {
    const fx = clamp(u * res - 0.5, 0, res - 1);
    const fy = clamp(v * res - 0.5, 0, res - 1);
    const ix = Math.floor(fx);
    const iy = Math.floor(fy);
    const tx = fx - ix;
    const ty = fy - iy;
    const tx2 = tx * tx;
    const tx3 = tx2 * tx;
    const wx0 = -0.5 * tx + tx2 - 0.5 * tx3;
    const wx1 = 1 - 2.5 * tx2 + 1.5 * tx3;
    const wx2 = 0.5 * tx + 2 * tx2 - 1.5 * tx3;
    const wx3 = -0.5 * tx2 + 0.5 * tx3;
    const ty2 = ty * ty;
    const ty3 = ty2 * ty;
    const wy0 = -0.5 * ty + ty2 - 0.5 * ty3;
    const wy1 = 1 - 2.5 * ty2 + 1.5 * ty3;
    const wy2 = 0.5 * ty + 2 * ty2 - 1.5 * ty3;
    const wy3 = -0.5 * ty2 + 0.5 * ty3;
    const maxIdx = res - 1;
    const x0 = Math.max(0, ix - 1) * 3;
    const x1 = ix * 3;
    const x2 = Math.min(maxIdx, ix + 1) * 3;
    const x3 = Math.min(maxIdx, ix + 2) * 3;
    const r0 = Math.max(0, iy - 1) * res * 3;
    const r1 = iy * res * 3;
    const r2 = Math.min(maxIdx, iy + 1) * res * 3;
    const r3 = Math.min(maxIdx, iy + 2) * res * 3;
    const rSum = wy0 * (rgb[r0 + x0] * wx0 + rgb[r0 + x1] * wx1 + rgb[r0 + x2] * wx2 + rgb[r0 + x3] * wx3) +
        wy1 * (rgb[r1 + x0] * wx0 + rgb[r1 + x1] * wx1 + rgb[r1 + x2] * wx2 + rgb[r1 + x3] * wx3) +
        wy2 * (rgb[r2 + x0] * wx0 + rgb[r2 + x1] * wx1 + rgb[r2 + x2] * wx2 + rgb[r2 + x3] * wx3) +
        wy3 * (rgb[r3 + x0] * wx0 + rgb[r3 + x1] * wx1 + rgb[r3 + x2] * wx2 + rgb[r3 + x3] * wx3);
    const gSum = wy0 * (rgb[r0 + x0 + 1] * wx0 + rgb[r0 + x1 + 1] * wx1 + rgb[r0 + x2 + 1] * wx2 + rgb[r0 + x3 + 1] * wx3) +
        wy1 * (rgb[r1 + x0 + 1] * wx0 + rgb[r1 + x1 + 1] * wx1 + rgb[r1 + x2 + 1] * wx2 + rgb[r1 + x3 + 1] * wx3) +
        wy2 * (rgb[r2 + x0 + 1] * wx0 + rgb[r2 + x1 + 1] * wx1 + rgb[r2 + x2 + 1] * wx2 + rgb[r2 + x3 + 1] * wx3) +
        wy3 * (rgb[r3 + x0 + 1] * wx0 + rgb[r3 + x1 + 1] * wx1 + rgb[r3 + x2 + 1] * wx2 + rgb[r3 + x3 + 1] * wx3);
    const bSum = wy0 * (rgb[r0 + x0 + 2] * wx0 + rgb[r0 + x1 + 2] * wx1 + rgb[r0 + x2 + 2] * wx2 + rgb[r0 + x3 + 2] * wx3) +
        wy1 * (rgb[r1 + x0 + 2] * wx0 + rgb[r1 + x1 + 2] * wx1 + rgb[r1 + x2 + 2] * wx2 + rgb[r1 + x3 + 2] * wx3) +
        wy2 * (rgb[r2 + x0 + 2] * wx0 + rgb[r2 + x1 + 2] * wx1 + rgb[r2 + x2 + 2] * wx2 + rgb[r2 + x3 + 2] * wx3) +
        wy3 * (rgb[r3 + x0 + 2] * wx0 + rgb[r3 + x1 + 2] * wx1 + rgb[r3 + x2 + 2] * wx2 + rgb[r3 + x3 + 2] * wx3);
    outRgb[0] = clamp(rSum, 0, 255);
    outRgb[1] = clamp(gSum, 0, 255);
    outRgb[2] = clamp(bSum, 0, 255);
}
function rasterizeCameraZBuffer(pos, idx, camIndex) {
    const nVerts = pos.length / 3;
    const projX = new Float32Array(nVerts);
    const projY = new Float32Array(nVerts);
    const projZ = new Float32Array(nVerts);
    for (let i = 0; i < nVerts; i++) {
        const o = i * 3;
        const mx = -pos[o], my = pos[o + 1], mz = -pos[o + 2];
        const cx = mapToCamX(camIndex, mx, my, mz);
        const cz = mapToCamZ(camIndex, mx, my, mz);
        const depth = Math.max(0.05, CANONICAL_RADIUS - cz);
        projX[i] = (0.5 + cx / (2 * depth * TAN_HALF)) * ZBUF_RES;
        projY[i] = (0.5 - my / (2 * depth * TAN_HALF)) * ZBUF_RES;
        projZ[i] = depth;
    }
    const total = ZBUF_RES * ZBUF_RES;
    const zbuf = new Float32Array(total);
    zbuf.fill(1e9);
    for (let t = 0; t + 2 < idx.length; t += 3) {
        const i0 = idx[t];
        const i1 = idx[t + 1];
        const i2 = idx[t + 2];
        const x0 = projX[i0], y0 = projY[i0], z0 = projZ[i0];
        const x1 = projX[i1], y1 = projY[i1], z1 = projZ[i1];
        const x2 = projX[i2], y2 = projY[i2], z2 = projZ[i2];
        const area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        if (Math.abs(area) < 1e-4)
            continue;
        const minX = Math.max(0, Math.floor(Math.min(x0, x1, x2)));
        const maxX = Math.min(ZBUF_RES - 1, Math.ceil(Math.max(x0, x1, x2)));
        const minY = Math.max(0, Math.floor(Math.min(y0, y1, y2)));
        const maxY = Math.min(ZBUF_RES - 1, Math.ceil(Math.max(y0, y1, y2)));
        if (maxX < minX || maxY < minY)
            continue;
        const invArea = 1 / area;
        for (let py = minY; py <= maxY; py++) {
            const sy = py + 0.5;
            const rowOff = py * ZBUF_RES;
            for (let px = minX; px <= maxX; px++) {
                const sx = px + 0.5;
                const w0 = ((x1 - sx) * (y2 - sy) - (y1 - sy) * (x2 - sx)) * invArea;
                const w1 = ((x2 - sx) * (y0 - sy) - (y2 - sy) * (x0 - sx)) * invArea;
                const w2 = 1 - w0 - w1;
                if (w0 < -0.001 || w1 < -0.001 || w2 < -0.001)
                    continue;
                const z = w0 * z0 + w1 * z1 + w2 * z2;
                const p = rowOff + px;
                if (z < zbuf[p]) {
                    zbuf[p] = z;
                }
            }
        }
    }
    return zbuf;
}
/**
 * Rasterizes the base texture (tex_slat) luminance into a 512x512 camera-frame buffer in the same
 * projection as the z-buffer: visible pixels store 0.299R+0.587G+0.114B of the nearest texel
 * (UV interpolated with barycentrics), background pixels store -1.
 */
function rasterizeCameraBaseLuma(pos, idx, uv, baseRgba, texW, texH, camIndex, res = BASE_RES) {
    const nVerts = pos.length / 3;
    const projX = new Float32Array(nVerts);
    const projY = new Float32Array(nVerts);
    const projZ = new Float32Array(nVerts);
    for (let i = 0; i < nVerts; i++) {
        const o = i * 3;
        const mx = -pos[o], my = pos[o + 1], mz = -pos[o + 2];
        const cx = mapToCamX(camIndex, mx, my, mz);
        const cz = mapToCamZ(camIndex, mx, my, mz);
        const depth = Math.max(0.05, CANONICAL_RADIUS - cz);
        projX[i] = (0.5 + cx / (2 * depth * TAN_HALF)) * res;
        projY[i] = (0.5 - my / (2 * depth * TAN_HALF)) * res;
        projZ[i] = depth;
    }
    const total = res * res;
    const luma = new Float32Array(total);
    luma.fill(-1);
    const zbuf = new Float32Array(total);
    zbuf.fill(1e9);
    for (let t = 0; t + 2 < idx.length; t += 3) {
        const i0 = idx[t];
        const i1 = idx[t + 1];
        const i2 = idx[t + 2];
        const x0 = projX[i0], y0 = projY[i0], z0 = projZ[i0];
        const x1 = projX[i1], y1 = projY[i1], z1 = projZ[i1];
        const x2 = projX[i2], y2 = projY[i2], z2 = projZ[i2];
        const area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        if (Math.abs(area) < 1e-4)
            continue;
        const minX = Math.max(0, Math.floor(Math.min(x0, x1, x2)));
        const maxX = Math.min(res - 1, Math.ceil(Math.max(x0, x1, x2)));
        const minY = Math.max(0, Math.floor(Math.min(y0, y1, y2)));
        const maxY = Math.min(res - 1, Math.ceil(Math.max(y0, y1, y2)));
        if (maxX < minX || maxY < minY)
            continue;
        const invArea = 1 / area;
        const u0 = uv[i0 * 2], v0 = uv[i0 * 2 + 1];
        const u1 = uv[i1 * 2], v1 = uv[i1 * 2 + 1];
        const u2 = uv[i2 * 2], v2 = uv[i2 * 2 + 1];
        for (let py = minY; py <= maxY; py++) {
            const sy = py + 0.5;
            const rowOff = py * res;
            for (let px = minX; px <= maxX; px++) {
                const sx = px + 0.5;
                const w0 = ((x1 - sx) * (y2 - sy) - (y1 - sy) * (x2 - sx)) * invArea;
                const w1 = ((x2 - sx) * (y0 - sy) - (y2 - sy) * (x0 - sx)) * invArea;
                const w2 = 1 - w0 - w1;
                if (w0 < -0.001 || w1 < -0.001 || w2 < -0.001)
                    continue;
                const z = w0 * z0 + w1 * z1 + w2 * z2;
                const p = rowOff + px;
                if (z >= zbuf[p])
                    continue;
                zbuf[p] = z;
                const tu = clamp(w0 * u0 + w1 * u1 + w2 * u2, 0, 1) * texW;
                const tv = clamp(w0 * v0 + w1 * v1 + w2 * v2, 0, 1) * texH;
                const txi = clamp(Math.floor(tu), 0, texW - 1);
                const tyi = clamp(Math.floor(tv), 0, texH - 1);
                const bOff = (tyi * texW + txi) * 4;
                luma[p] = 0.299 * baseRgba[bOff] + 0.587 * baseRgba[bOff + 1] + 0.114 * baseRgba[bOff + 2];
            }
        }
    }
    return luma;
}
/**
 * Rasterizes pure 3D mesh geometry signals into 512x512 camera-frame buffers (completely independent
 * of baseRgba, so pre-baked or washed-out base textures can never mislead registration):
 *  - geomShade: wrap-around studio normal shading (bright on ridges/nose/lips, dark in nostrils/sockets/creases)
 *  - geomEdge: interior 3D normal-curvature + internal depth-step magnitude (eyelids, nostrils, lips, seams, logos)
 *  - geomGy: signed vertical shading derivative (distinguishes top-of-feature vs bottom-of-feature polarity)
 * Background pixels store -1 in geomShade/geomEdge and -999 in geomGy.
 */
function rasterizeCameraGeomSignals(pos, nrm, idx, camIndex, res = BASE_RES) {
    const nVerts = pos.length / 3;
    const projX = new Float32Array(nVerts);
    const projY = new Float32Array(nVerts);
    const projZ = new Float32Array(nVerts);
    const camNx = new Float32Array(nVerts);
    const camNy = new Float32Array(nVerts);
    const camNz = new Float32Array(nVerts);
    for (let i = 0; i < nVerts; i++) {
        const o = i * 3;
        const mx = -pos[o], my = pos[o + 1], mz = -pos[o + 2];
        const nx = -nrm[o], ny = nrm[o + 1], nz = -nrm[o + 2];
        const cx = mapToCamX(camIndex, mx, my, mz);
        const cz = mapToCamZ(camIndex, mx, my, mz);
        const depth = Math.max(0.05, CANONICAL_RADIUS - cz);
        projX[i] = (0.5 + cx / (2 * depth * TAN_HALF)) * res;
        projY[i] = (0.5 - my / (2 * depth * TAN_HALF)) * res;
        projZ[i] = depth;
        camNx[i] = mapToCamX(camIndex, nx, ny, nz);
        camNy[i] = ny;
        camNz[i] = mapToCamZ(camIndex, nx, ny, nz);
    }
    const total = res * res;
    const zbuf = new Float32Array(total);
    zbuf.fill(1e9);
    const nbuf = new Float32Array(total * 3);
    for (let t = 0; t + 2 < idx.length; t += 3) {
        const i0 = idx[t];
        const i1 = idx[t + 1];
        const i2 = idx[t + 2];
        const x0 = projX[i0], y0 = projY[i0], z0 = projZ[i0];
        const x1 = projX[i1], y1 = projY[i1], z1 = projZ[i1];
        const x2 = projX[i2], y2 = projY[i2], z2 = projZ[i2];
        const area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        if (Math.abs(area) < 1e-4)
            continue;
        const minX = Math.max(0, Math.floor(Math.min(x0, x1, x2)));
        const maxX = Math.min(res - 1, Math.ceil(Math.max(x0, x1, x2)));
        const minY = Math.max(0, Math.floor(Math.min(y0, y1, y2)));
        const maxY = Math.min(res - 1, Math.ceil(Math.max(y0, y1, y2)));
        if (maxX < minX || maxY < minY)
            continue;
        const invArea = 1 / area;
        const nx0 = camNx[i0], ny0 = camNy[i0], nz0 = camNz[i0];
        const nx1 = camNx[i1], ny1 = camNy[i1], nz1 = camNz[i1];
        const nx2 = camNx[i2], ny2 = camNy[i2], nz2 = camNz[i2];
        for (let py = minY; py <= maxY; py++) {
            const sy = py + 0.5;
            const rowOff = py * res;
            for (let px = minX; px <= maxPxHelper(maxX); px++) {
                const sx = px + 0.5;
                const w0 = ((x1 - sx) * (y2 - sy) - (y1 - sy) * (x2 - sx)) * invArea;
                const w1 = ((x2 - sx) * (y0 - sy) - (y2 - sy) * (x0 - sx)) * invArea;
                const w2 = 1 - w0 - w1;
                if (w0 < -0.001 || w1 < -0.001 || w2 < -0.001)
                    continue;
                const z = w0 * z0 + w1 * z1 + w2 * z2;
                const p = rowOff + px;
                if (z >= zbuf[p])
                    continue;
                zbuf[p] = z;
                let inx = w0 * nx0 + w1 * nx1 + w2 * nx2;
                let iny = w0 * ny0 + w1 * ny1 + w2 * ny2;
                let inz = w0 * nz0 + w1 * nz1 + w2 * nz2;
                const nl = Math.hypot(inx, iny, inz) || 1;
                const po = p * 3;
                nbuf[po] = inx / nl;
                nbuf[po + 1] = iny / nl;
                nbuf[po + 2] = inz / nl;
            }
        }
    }
    const geomShade = new Float32Array(total);
    geomShade.fill(-1);
    const geomEdge = new Float32Array(total);
    geomEdge.fill(-1);
    const geomGy = new Float32Array(total);
    geomGy.fill(-999);
    // Local 7x7 foreground depth average so wrap-around studio relief shading highlights true 3D
    // ridges/cavities (nose tip, nostrils, eye sockets, lips, chin, emblems) WITHOUT darkening
    // smooth left/right cylinder cheeks (prevents horizontal ZNCC pull toward dark hair!).
    for (let y = 0; y < res; y++) {
        const row = y * res;
        for (let x = 0; x < res; x++) {
            const p = row + x;
            if (zbuf[p] >= 1e8)
                continue;
            let zSum = 0;
            let zCnt = 0;
            const y0 = Math.max(0, y - 3), y1 = Math.min(res - 1, y + 3);
            const x0 = Math.max(0, x - 3), x1 = Math.min(res - 1, x + 3);
            for (let yy = y0; yy <= y1; yy += 2) {
                const rr = yy * res;
                for (let xx = x0; xx <= x1; xx += 2) {
                    const zv = zbuf[rr + xx];
                    if (zv < 1e8 && Math.abs(zv - zbuf[p]) < 0.09) {
                        zSum += zv;
                        zCnt++;
                    }
                }
            }
            const zMean = zCnt > 0 ? zSum / zCnt : zbuf[p];
            // Positive ridge = closer to camera than neighborhood (zbuf[p] < zMean); negative = cavity/nostril/crease.
            const ridge = clamp((zMean - zbuf[p]) * 26, -0.35, 0.35);
            const po = p * 3;
            const ny = nbuf[po + 1];
            const nz = nbuf[po + 2];
            geomShade[p] = clamp((0.52 + 0.24 * ny + 0.14 * Math.max(0, nz) + ridge) * 255, 0, 255);
        }
    }
    for (let y = 1; y < res - 1; y++) {
        const row = y * res;
        for (let x = 1; x < res - 1; x++) {
            const p = row + x;
            if (zbuf[p] >= 1e8)
                continue;
            // Interior check (2-neighbor ring inside silhouette) so outer rim does not overpower facial/panel creases.
            if (zbuf[p - 1] >= 1e8 ||
                zbuf[p + 1] >= 1e8 ||
                zbuf[p - res] >= 1e8 ||
                zbuf[p + res] >= 1e8) {
                geomEdge[p] = 0;
                continue;
            }
            const l = (p - 1) * 3, r = (p + 1) * 3, u = (p - res) * 3, d = (p + res) * 3;
            const nGrad = Math.hypot(nbuf[r] - nbuf[l], nbuf[r + 1] - nbuf[l + 1], nbuf[r + 2] - nbuf[l + 2]) +
                Math.hypot(nbuf[d] - nbuf[u], nbuf[d + 1] - nbuf[u + 1], nbuf[d + 2] - nbuf[u + 2]);
            const zGrad = Math.min(0.075, Math.hypot(zbuf[p + 1] - zbuf[p - 1], zbuf[p + res] - zbuf[p - res]));
            geomEdge[p] = Math.min(255, nGrad * 105 + zGrad * 1800);
            geomGy[p] = geomShade[p + res] - geomShade[p - res];
        }
    }
    return { geomShade, geomEdge, geomGy, z512: zbuf };
}
function maxPxHelper(v) {
    return v;
}
/**
 * Computes a clipping-immune 2D similarity registration (scale + translation) between the rasterized
 * mesh silhouette and the photo cutout on 256x256 grids. Combines binary silhouette IoU with
 * unclipped boundary-contour Chamfer agreement and 3D interior normal/depth edge overlap + gentle
 * scale regularization, so partially clipped extremities (curly hair, antlers, antennae, plumes)
 * can NEVER squeeze or drag the solid object body off its 1:1 canonical alignment.
 */
function compute2dRegistration(zbuf, rawAlpha, photoRgb, geomEdge512, camIndex) {
    const REG_RES = 256;
    const identity = {
        scaleU: 1, scaleV: 1, du: 0, dv: 0,
        cxM: 0.5, cyM: 0.5, cxP: 0.5, cyP: 0.5,
    };
    const meshMask = new Uint8Array(REG_RES * REG_RES);
    const photoMask = new Uint8Array(REG_RES * REG_RES);
    const zStep = ZBUF_RES / REG_RES; // 4
    const pStep = PHOTO_RES / REG_RES; // 8
    let mMinX = REG_RES, mMaxX = -1, mMinY = REG_RES, mMaxY = -1, mCount = 0;
    for (let gy = 0; gy < REG_RES; gy++) {
        const zy = Math.min(ZBUF_RES - 1, Math.floor((gy + 0.5) * zStep));
        for (let gx = 0; gx < REG_RES; gx++) {
            const zx = Math.min(ZBUF_RES - 1, Math.floor((gx + 0.5) * zStep));
            if (zbuf[zy * ZBUF_RES + zx] < 1e8) {
                meshMask[gy * REG_RES + gx] = 1;
                mCount++;
                if (gx < mMinX)
                    mMinX = gx;
                if (gx > mMaxX)
                    mMaxX = gx;
                if (gy < mMinY)
                    mMinY = gy;
                if (gy > mMaxY)
                    mMaxY = gy;
            }
        }
    }
    const photoLuma256 = new Float32Array(REG_RES * REG_RES);
    photoLuma256.fill(-1);
    let pMinX = REG_RES, pMaxX = -1, pMinY = REG_RES, pMaxY = -1, pCount = 0;
    for (let gy = 0; gy < REG_RES; gy++) {
        const py = Math.min(PHOTO_RES - 1, Math.floor((gy + 0.5) * pStep));
        for (let gx = 0; gx < REG_RES; gx++) {
            const px = Math.min(PHOTO_RES - 1, Math.floor((gx + 0.5) * pStep));
            const pi = py * PHOTO_RES + px;
            if (rawAlpha[pi] >= 0.5) {
                const idx256 = gy * REG_RES + gx;
                photoMask[idx256] = 1;
                const po = pi * 3;
                photoLuma256[idx256] = 0.299 * photoRgb[po] + 0.587 * photoRgb[po + 1] + 0.114 * photoRgb[po + 2];
                pCount++;
                if (gx < pMinX)
                    pMinX = gx;
                if (gx > pMaxX)
                    pMaxX = gx;
                if (gy < pMinY)
                    pMinY = gy;
                if (gy > pMaxY)
                    pMaxY = gy;
            }
        }
    }
    const total = REG_RES * REG_RES;
    const mFrac = mCount / total;
    const pFrac = pCount / total;
    if (mFrac < 0.015 || mFrac > 0.92 || pFrac < 0.015 || pFrac > 0.92)
        return identity;
    // Build compact list of mesh silhouette boundary pixels + dilated photo boundary proximity field
    // (1.0 on exact boundary, 0.70 at 1px, 0.30 at 2px) so unclipped solid contours (plinth, shoulders,
    // face profile, chassis) strongly anchor 1:1 scale even if wispy curls/antlers vanished in 3D.
    const meshBndCoords = [];
    const rawPhotoBnd = new Uint8Array(total);
    for (let y = 1; y < REG_RES - 1; y++) {
        const r = y * REG_RES;
        for (let x = 1; x < REG_RES - 1; x++) {
            const p = r + x;
            if (meshMask[p] &&
                (!meshMask[p - 1] || !meshMask[p + 1] || !meshMask[p - REG_RES] || !meshMask[p + REG_RES])) {
                meshBndCoords.push(p);
            }
            if (photoMask[p] &&
                (!photoMask[p - 1] || !photoMask[p + 1] || !photoMask[p - REG_RES] || !photoMask[p + REG_RES])) {
                rawPhotoBnd[p] = 1;
            }
        }
    }
    const photoBndProx = new Float32Array(total);
    for (let y = 2; y < REG_RES - 2; y++) {
        const r = y * REG_RES;
        for (let x = 2; x < REG_RES - 2; x++) {
            const p = r + x;
            if (rawPhotoBnd[p]) {
                photoBndProx[p] = 1.0;
                continue;
            }
            let best = 0;
            for (let dy = -2; dy <= 2; dy++) {
                const nr = (y + dy) * REG_RES;
                for (let dx = -2; dx <= 2; dx++) {
                    if (!rawPhotoBnd[nr + x + dx])
                        continue;
                    const d2 = dx * dx + dy * dy;
                    const w = d2 <= 2 ? 0.72 : 0.32;
                    if (w > best)
                        best = w;
                }
            }
            photoBndProx[p] = best;
        }
    }
    // Interior 3D normal/depth edge hot pixels (downsampled 2x from geomEdge512) vs photo gradient proximity.
    const meshEdgeCoords = [];
    for (let y = 2; y < REG_RES - 2; y++) {
        const gy512 = y * 2;
        for (let x = 2; x < REG_RES - 2; x++) {
            const gx512 = x * 2;
            const e = Math.max(geomEdge512[gy512 * BASE_RES + gx512], geomEdge512[gy512 * BASE_RES + gx512 + 1], geomEdge512[(gy512 + 1) * BASE_RES + gx512]);
            if (e >= 42)
                meshEdgeCoords.push(y * REG_RES + x);
        }
    }
    const photoEdgeNorm = new Float32Array(total);
    for (let y = 1; y < REG_RES - 1; y++) {
        const r = y * REG_RES;
        for (let x = 1; x < REG_RES - 1; x++) {
            const p = r + x;
            if (photoLuma256[p] < 0 ||
                photoLuma256[p - 1] < 0 ||
                photoLuma256[p + 1] < 0 ||
                photoLuma256[p - REG_RES] < 0 ||
                photoLuma256[p + REG_RES] < 0) {
                continue;
            }
            const g = Math.hypot(photoLuma256[p + 1] - photoLuma256[p - 1], photoLuma256[p + REG_RES] - photoLuma256[p - REG_RES]);
            photoEdgeNorm[p] = clamp(g / 42, 0, 1);
        }
    }
    const evalIoU = (scaleU, scaleV, cxM, cyM, cxP, cyP, du, dv) => {
        let inter = 0;
        let uni = 0;
        for (let y = 0; y < REG_RES; y++) {
            const vM = (y + 0.5) / REG_RES;
            const vP = cyP + (vM - cyM) * scaleV + dv;
            const py = vP >= 0 && vP < 1 ? Math.floor(vP * REG_RES) : -1;
            const pRow = py >= 0 ? py * REG_RES : -1;
            const mRow = y * REG_RES;
            for (let x = 0; x < REG_RES; x++) {
                const uM = (x + 0.5) / REG_RES;
                const uP = cxP + (uM - cxM) * scaleU + du;
                const m = meshMask[mRow + x];
                const ph = pRow >= 0 && uP >= 0 && uP < 1 ? photoMask[pRow + Math.floor(uP * REG_RES)] : 0;
                if (m && ph)
                    inter++;
                if (m || ph)
                    uni++;
            }
        }
        return uni > 0 ? inter / uni : 0;
    };
    let idBndScore = 0;
    {
        let bHit = 0, bCnt = 0;
        const bStep = meshBndCoords.length > 900 ? 2 : 1;
        for (let i = 0; i < meshBndCoords.length; i += bStep) {
            bHit += photoBndProx[meshBndCoords[i]];
            bCnt++;
        }
        idBndScore = bCnt > 0 ? bHit / bCnt : 0;
    }
    const evalComposite = (scaleU, scaleV, cxM, cyM, cxP, cyP, du, dv) => {
        const iou = evalIoU(scaleU, scaleV, cxM, cyM, cxP, cyP, du, dv);
        let bndHit = 0;
        const bndStep = meshBndCoords.length > 900 ? 2 : 1;
        let bndCnt = 0;
        for (let i = 0; i < meshBndCoords.length; i += bndStep) {
            const p = meshBndCoords[i];
            const mx = p % REG_RES;
            const my = (p - mx) / REG_RES;
            const uP = cxP + ((mx + 0.5) / REG_RES - cxM) * scaleU + du;
            const vP = cyP + ((my + 0.5) / REG_RES - cyM) * scaleV + dv;
            bndCnt++;
            if (uP >= 0 && uP < 1 && vP >= 0 && vP < 1) {
                bndHit += photoBndProx[Math.floor(vP * REG_RES) * REG_RES + Math.floor(uP * REG_RES)];
            }
        }
        const bndScore = bndCnt > 0 ? bndHit / bndCnt : 0;
        // Never allow a scale squeeze (scale != 1) to degrade unclipped boundary contour alignment.
        if ((Math.abs(scaleU - 1) > 1e-4 || Math.abs(scaleV - 1) > 1e-4) && bndScore < idBndScore - 0.003) {
            return -1;
        }
        let edgeHit = 0;
        let edgeCnt = 0;
        const eStep = meshEdgeCoords.length > 900 ? 2 : 1;
        for (let i = 0; i < meshEdgeCoords.length; i += eStep) {
            const p = meshEdgeCoords[i];
            const mx = p % REG_RES;
            const my = (p - mx) / REG_RES;
            const uP = cxP + ((mx + 0.5) / REG_RES - cxM) * scaleU + du;
            const vP = cyP + ((my + 0.5) / REG_RES - cyM) * scaleV + dv;
            edgeCnt++;
            if (uP >= 0 && uP < 1 && vP >= 0 && vP < 1) {
                edgeHit += photoEdgeNorm[Math.floor(vP * REG_RES) * REG_RES + Math.floor(uP * REG_RES)];
            }
        }
        const edgeScore = edgeCnt >= 24 ? edgeHit / edgeCnt : 0;
        // Canonical-scale prior stops asymmetric one-sided hair/antler clipping from squeezing scale > 1.
        const scalePenalty = 0.14 * (Math.abs(scaleU - 1) + Math.abs(scaleV - 1));
        return 0.52 * iou + 0.36 * bndScore + 0.12 * edgeScore - scalePenalty;
    };
    const idIoU = evalIoU(1, 1, 0.5, 0.5, 0.5, 0.5, 0, 0);
    const idScore = evalComposite(1, 1, 0.5, 0.5, 0.5, 0.5, 0, 0);
    const bboxCxM = (mMinX + mMaxX + 1) / (2 * REG_RES);
    const bboxCyM = (mMinY + mMaxY + 1) / (2 * REG_RES);
    const bboxCxP = (pMinX + pMaxX + 1) / (2 * REG_RES);
    const bboxCyP = (pMinY + pMaxY + 1) / (2 * REG_RES);
    const bboxScaleU = clamp((pMaxX - pMinX + 1) / Math.max(1, mMaxX - mMinX + 1), 0.91, 1.09);
    const bboxScaleV = clamp((pMaxY - pMinY + 1) / Math.max(1, mMaxY - mMinY + 1), 0.91, 1.09);
    // Evaluate BOTH canonical center (immune to one-sided top/side hair clipping!) AND bbox center.
    let bestCxM = 0.5, bestCyM = 0.5, bestCxP = 0.5, bestCyP = 0.5;
    let bestScaleU = 1, bestScaleV = 1, bestDu = 0, bestDv = 0;
    let bestScore = idScore;
    const anchors = [
        [0.5, 0.5, 0.5, 0.5, 1.0, 1.0],
        [bboxCxM, bboxCyM, bboxCxP, bboxCyP, bboxScaleU, bboxScaleV],
    ];
    for (const [acxM, acyM, acxP, acyP, asU, asV] of anchors) {
        for (let dv = -0.032; dv <= 0.032 + 1e-9; dv += 0.008) {
            for (let du = -0.032; du <= 0.032 + 1e-9; du += 0.008) {
                const s = evalComposite(asU, asV, acxM, acyM, acxP, acyP, du, dv);
                if (s > bestScore) {
                    bestScore = s;
                    bestCxM = acxM;
                    bestCyM = acyM;
                    bestCxP = acxP;
                    bestCyP = acyP;
                    bestScaleU = asU;
                    bestScaleV = asV;
                    bestDu = du;
                    bestDv = dv;
                }
            }
        }
    }
    // Scale refinement across both unit scale and current best scale.
    const candU = [1.0, clamp(bestScaleU - 0.02, 0.91, 1.09), clamp(bestScaleU - 0.01, 0.91, 1.09), bestScaleU, clamp(bestScaleU + 0.01, 0.91, 1.09), clamp(bestScaleU + 0.02, 0.91, 1.09)];
    const candV = [1.0, clamp(bestScaleV - 0.02, 0.91, 1.09), clamp(bestScaleV - 0.01, 0.91, 1.09), bestScaleV, clamp(bestScaleV + 0.01, 0.91, 1.09), clamp(bestScaleV + 0.02, 0.91, 1.09)];
    for (const sV of candV) {
        for (const sU of candU) {
            const s = evalComposite(sU, sV, bestCxM, bestCyM, bestCxP, bestCyP, bestDu, bestDv);
            if (s > bestScore) {
                bestScore = s;
                bestScaleU = sU;
                bestScaleV = sV;
            }
        }
    }
    // Fine translation search around the best (scale, translation).
    for (let dv = bestDv - 0.010; dv <= bestDv + 0.010 + 1e-9; dv += 0.002) {
        for (let du = bestDu - 0.010; du <= bestDu + 0.010 + 1e-9; du += 0.002) {
            const duC = clamp(du, -0.06, 0.06);
            const dvC = clamp(dv, -0.06, 0.06);
            const s = evalComposite(bestScaleU, bestScaleV, bestCxM, bestCyM, bestCxP, bestCyP, duC, dvC);
            if (s > bestScore) {
                bestScore = s;
                bestDu = duC;
                bestDv = dvC;
            }
        }
    }
    const bestIoU = evalIoU(bestScaleU, bestScaleV, bestCxM, bestCyM, bestCxP, bestCyP, bestDu, bestDv);
    if (bestIoU >= 0.60 && bestScore >= idScore + 0.0012) {
        console.log('[mv-tex-4k] cam' + camIndex + ' reg: scaleU=' + bestScaleU.toFixed(4) +
            ' scaleV=' + bestScaleV.toFixed(4) +
            ' du=' + bestDu.toFixed(4) + ' dv=' + bestDv.toFixed(4) +
            ' cxM=' + bestCxM.toFixed(4) + ' cyM=' + bestCyM.toFixed(4) +
            ' cxP=' + bestCxP.toFixed(4) + ' cyP=' + bestCyP.toFixed(4) +
            ' iou=' + bestIoU.toFixed(4) + ' idIoU=' + idIoU.toFixed(4));
        return {
            scaleU: bestScaleU, scaleV: bestScaleV, du: bestDu, dv: bestDv,
            cxM: bestCxM, cyM: bestCyM, cxP: bestCxP, cyP: bestCyP,
        };
    }
    return identity;
}
/**
 * Local 3D-geometry + content registration on 512x512: for each of the 16x16 grid nodes searches
 * a pixel shift ([-16..+16] coarse-to-fine, parabolic subpixel, +/-64px at 2048) maximizing a
 * combined ZNCC of pure 3D mesh normal/curvature signals (geomShade + geomEdge + signed geomGy)
 * and base texture signals against the globally registered photo, with gentle quadratic displacement
 * regularization and 6-pass anchored diffusion. Returns mesh-frame UV offsets (clamped to +/-0.030).
 */
function computeLocalContentRegistration(baseLuma512, geomShade512, geomEdge512, geomGy512, z512, photoRgb, rawAlpha, reg, camIndex) {
    const RES = BASE_RES; // 512
    const GRID = 16;
    const HALF = 24; // 48x48 window radius
    // Warp photo luminance + alpha into mesh frame at 512x512 via the global 2D registration.
    const photoLuma = new Float32Array(RES * RES);
    const photoAlpha = new Float32Array(RES * RES);
    for (let y = 0; y < RES; y++) {
        const vM = (y + 0.5) / RES;
        for (let x = 0; x < RES; x++) {
            const uM = (x + 0.5) / RES;
            const uP = reg.cxP + (uM - reg.cxM) * reg.scaleU + reg.du;
            const vP = reg.cyP + (vM - reg.cyM) * reg.scaleV + reg.dv;
            const p = y * RES + x;
            if (uP < 0 || uP >= 1 || vP < 0 || vP >= 1) {
                photoLuma[p] = -1;
                photoAlpha[p] = 0;
                continue;
            }
            const px = Math.min(PHOTO_RES - 1, Math.floor(uP * PHOTO_RES));
            const py = Math.min(PHOTO_RES - 1, Math.floor(vP * PHOTO_RES));
            const pi = py * PHOTO_RES + px;
            const a = rawAlpha[pi];
            photoAlpha[p] = a;
            if (a < 0.85) {
                photoLuma[p] = -1;
            }
            else {
                const o = pi * 3;
                photoLuma[p] = 0.299 * photoRgb[o] + 0.587 * photoRgb[o + 1] + 0.114 * photoRgb[o + 2];
            }
        }
    }
    // Normalized gradient magnitude (Sobel) + signed vertical derivative; background (-1) yields 0 / -999.
    const gradMag = (src) => {
        const g = new Float32Array(RES * RES);
        for (let y = 1; y < RES - 1; y++) {
            for (let x = 1; x < RES - 1; x++) {
                const p = y * RES + x;
                if (src[p] < 0)
                    continue;
                const tl = src[p - RES - 1], tc = src[p - RES], tr = src[p - RES + 1];
                const ml = src[p - 1], mr = src[p + 1];
                const bl = src[p + RES - 1], bc = src[p + RES], br = src[p + RES + 1];
                if (tl < 0 || tc < 0 || tr < 0 || ml < 0 || mr < 0 || bl < 0 || bc < 0 || br < 0)
                    continue;
                const gxv = tl + 2 * ml + bl - (tr + 2 * mr + br);
                const gyv = tl + 2 * tc + tr - (bl + 2 * bc + br);
                g[p] = Math.hypot(gxv, gyv);
            }
        }
        return g;
    };
    const baseGrad = gradMag(baseLuma512);
    const photoGrad = gradMag(photoLuma);
    const photoGy = new Float32Array(RES * RES);
    photoGy.fill(-999);
    for (let y = 1; y < RES - 1; y++) {
        const row = y * RES;
        for (let x = 1; x < RES - 1; x++) {
            const p = row + x;
            if (photoLuma[p] >= 0 && photoLuma[p - RES] >= 0 && photoLuma[p + RES] >= 0) {
                photoGy[p] = photoLuma[p + RES] - photoLuma[p - RES];
            }
        }
    }
    // Depth-bilateral ZNCC over a window: only correlates pixels on the SAME 3D depth layer
    // (|z512[bp] - zRef| <= 0.042) so background hair behind a cheek or torso behind an arm never
    // drags foreground surface registration across an internal depth cliff.
    const znccScore = (cx, cy, dx, dy, zRef, baseArr, phArr, minValid = 0) => {
        let n = 0;
        let sb = 0, sp = 0, sbp = 0, sbb = 0, spp = 0;
        for (let wy = -HALF; wy <= HALF; wy++) {
            const by = cy + wy;
            if (by < 0 || by >= RES)
                continue;
            const py = by + dy;
            if (py < 0 || py >= RES)
                continue;
            const bRow = by * RES;
            const pRow = py * RES;
            for (let wx = -HALF; wx <= HALF; wx++) {
                const bx = cx + wx;
                if (bx < 0 || bx >= RES)
                    continue;
                const pxx = bx + dx;
                if (pxx < 0 || pxx >= RES)
                    continue;
                const bp = bRow + bx;
                const pp = pRow + pxx;
                if (baseLuma512[bp] < 0 || photoLuma[pp] < 0)
                    continue;
                if (Math.abs(z512[bp] - zRef) > 0.042)
                    continue;
                const bv = baseArr[bp];
                const pv = phArr[pp];
                if (bv < minValid || pv < minValid)
                    continue;
                n++;
                sb += bv;
                sp += pv;
                sbp += bv * pv;
                sbb += bv * bv;
                spp += pv * pv;
            }
        }
        if (n < 220)
            return -1;
        const inv = 1 / n;
        const mb = sb * inv;
        const mp = sp * inv;
        const vb = sbb * inv - mb * mb;
        const vp = spp * inv - mp * mp;
        const cv = sbp * inv - mb * mp;
        const denom = Math.sqrt(Math.max(1e-9, vb) * Math.max(1e-9, vp));
        return denom > 0 ? clamp(cv / denom, -1, 1) : -1;
    };
    const evalNodeScore = (cx, cy, dx, dy, zRef, wGeom) => {
        let baseS = -1;
        if (wGeom < 0.99) {
            const zl = znccScore(cx, cy, dx, dy, zRef, baseLuma512, photoLuma, 0);
            const zg = znccScore(cx, cy, dx, dy, zRef, baseGrad, photoGrad, 0);
            if (zl >= -0.5 && zg >= -0.5)
                baseS = 0.50 * zl + 0.50 * zg;
        }
        let geomS = -1;
        if (wGeom > 0.01) {
            const zs = znccScore(cx, cy, dx, dy, zRef, geomShade512, photoLuma, 0);
            const ze = znccScore(cx, cy, dx, dy, zRef, geomEdge512, photoGrad, 0);
            const zy = znccScore(cx, cy, dx, dy, zRef, geomGy512, photoGy, -900);
            if (zs >= -0.5 && ze >= -0.5) {
                geomS = zy >= -0.5 ? 0.38 * zs + 0.34 * ze + 0.28 * zy : 0.52 * zs + 0.48 * ze;
            }
        }
        let raw;
        if (baseS < -0.5 && geomS < -0.5)
            return -1;
        if (geomS < -0.5)
            raw = baseS;
        else if (baseS < -0.5)
            raw = geomS;
        else
            raw = (1 - wGeom) * baseS + wGeom * geomS;
        // Gentle anisotropic elastic prior: horizontal shift penalized stronger than vertical proportion alignment.
        const prior = 0.022 * ((dx * dx) / 36) + 0.014 * ((dy * dy) / 256);
        return raw - prior;
    };
    const duGrid = new Float32Array(GRID * GRID);
    const dvGrid = new Float32Array(GRID * GRID);
    const confGrid = new Float32Array(GRID * GRID);
    let activeNodes = 0;
    let maxDuPx = 0;
    let maxDvPx = 0;
    for (let gy = 0; gy < GRID; gy++) {
        for (let gx = 0; gx < GRID; gx++) {
            const node = gy * GRID + gx;
            const cx = Math.round(((gx + 0.5) / GRID) * RES - 0.5);
            const cy = Math.round(((gy + 0.5) / GRID) * RES - 0.5);
            // Foreground coverage check: base texture visible AND photo alpha >= 0.85 in >= 30% of window.
            let cover = 0;
            let winN = 0;
            for (let wy = -HALF; wy <= HALF; wy += 2) {
                const by = cy + wy;
                if (by < 0 || by >= RES)
                    continue;
                for (let wx = -HALF; wx <= HALF; wx += 2) {
                    const bx = cx + wx;
                    if (bx < 0 || bx >= RES)
                        continue;
                    winN++;
                    const p = by * RES + bx;
                    if (baseLuma512[p] >= 0 && photoAlpha[p] >= 0.85)
                        cover++;
                }
            }
            if (winN === 0 || cover / winN < 0.30)
                continue;
            // Reference depth of the foreground surface layer at or nearest to the node center (cx, cy).
            let zRef = z512[cy * RES + cx];
            if (zRef >= 1e8) {
                let bestD2 = 1e9;
                for (let wy = -8; wy <= 8; wy += 2) {
                    const by = cy + wy;
                    if (by < 0 || by >= RES)
                        continue;
                    for (let wx = -8; wx <= 8; wx += 2) {
                        const bx = cx + wx;
                        if (bx < 0 || bx >= RES)
                            continue;
                        const zv = z512[by * RES + bx];
                        const d2 = wx * wx + wy * wy;
                        if (zv < 1e8 && d2 < bestD2) {
                            bestD2 = d2;
                            zRef = zv;
                        }
                    }
                }
            }
            if (zRef >= 1e8)
                continue;
            // Measure both base texture contrast and 3D surface normal shading curvature on the zRef layer.
            let sum = 0, sum2 = 0, gSum = 0, gSum2 = 0, cnt = 0;
            for (let wy = -HALF; wy <= HALF; wy++) {
                const by = cy + wy;
                if (by < 0 || by >= RES)
                    continue;
                for (let wx = -HALF; wx <= HALF; wx++) {
                    const bx = cx + wx;
                    if (bx < 0 || bx >= RES)
                        continue;
                    const p = by * RES + bx;
                    if (Math.abs(z512[p] - zRef) > 0.042)
                        continue;
                    const v = baseLuma512[p];
                    const gv = geomShade512[p];
                    if (v < 0 || gv < 0)
                        continue;
                    sum += v;
                    sum2 += v * v;
                    gSum += gv;
                    gSum2 += gv * gv;
                    cnt++;
                }
            }
            if (cnt < 260)
                continue;
            const mean = sum / cnt;
            const std = Math.sqrt(Math.max(0, sum2 / cnt - mean * mean));
            const gMean = gSum / cnt;
            const gStd = Math.sqrt(Math.max(0, gSum2 / cnt - gMean * gMean));
            if (std < 6.5 && gStd < 5.0)
                continue;
            // On cam0, baseRgba may already hold an unaligned front projection from GPU; weight pure 3D
            // mesh geometry primarily whenever real 3D normal relief exists (face, snout, emblem, fenders).
            const geomRichness = smoothstep(4.2, 12.5, gStd);
            const wGeom = camIndex === 0 ? 0.86 * geomRichness : 0.52 * geomRichness;
            // Coarse search: full vertical reach [-16..+16] (+/-64px at 2048px) for cross-view proportion
            // drift, while bounding horizontal reach to [-6..+6] (+/-24px; side views already have
            // uShiftByRow) so dark hair beside a cheek/jaw can never pull sideways onto skin.
            const maxDxSearch = 6;
            let bestDx = 0, bestDy = 0, bestScore = -1;
            for (let dy = -16; dy <= 16; dy += 2) {
                for (let dx = -maxDxSearch; dx <= maxDxSearch; dx += 2) {
                    const s = evalNodeScore(cx, cy, dx, dy, zRef, wGeom);
                    if (s > bestScore) {
                        bestScore = s;
                        bestDx = dx;
                        bestDy = dy;
                    }
                }
            }
            const zeroScore = evalNodeScore(cx, cy, 0, 0, zRef, wGeom);
            // Fine search: [-2..+2] step 1 around the coarse best.
            for (let dy = bestDy - 2; dy <= bestDy + 2; dy++) {
                for (let dx = Math.max(-maxDxSearch - 1, bestDx - 2); dx <= Math.min(maxDxSearch + 1, bestDx + 2); dx++) {
                    const s = evalNodeScore(cx, cy, dx, dy, zRef, wGeom);
                    if (s > bestScore) {
                        bestScore = s;
                        bestDx = dx;
                        bestDy = dy;
                    }
                }
            }
            // Parabolic subpixel interpolation around the fine best.
            let subDx = bestDx;
            let subDy = bestDy;
            const sL = evalNodeScore(cx, cy, bestDx - 1, bestDy, zRef, wGeom);
            const sR = evalNodeScore(cx, cy, bestDx + 1, bestDy, zRef, wGeom);
            if (sL > -0.5 && sR > -0.5) {
                const den = sL - 2 * bestScore + sR;
                if (den < -1e-6)
                    subDx = bestDx + clamp(0.5 * (sL - sR) / den, -1, 1);
            }
            const sU = evalNodeScore(cx, cy, bestDx, bestDy - 1, zRef, wGeom);
            const sD = evalNodeScore(cx, cy, bestDx, bestDy + 1, zRef, wGeom);
            if (sU > -0.5 && sD > -0.5) {
                const den = sU - 2 * bestScore + sD;
                if (den < -1e-6)
                    subDy = bestDy + clamp(0.5 * (sU - sD) / den, -1, 1);
            }
            const minPeak = wGeom >= 0.55 ? 0.24 : 0.42;
            const minGain = wGeom >= 0.55 ? 0.022 : 0.032;
            if (bestScore < minPeak || zeroScore < -0.5 || bestScore < zeroScore + minGain)
                continue;
            const conf = clamp((bestScore - zeroScore) * (wGeom >= 0.55 ? 5.5 : 4.0), 0, 1);
            duGrid[node] = subDx / RES;
            dvGrid[node] = subDy / RES;
            confGrid[node] = conf;
            activeNodes++;
            const duPx = Math.abs(subDx / RES) * PHOTO_RES;
            const dvPx = Math.abs(subDy / RES) * PHOTO_RES;
            if (duPx > maxDuPx)
                maxDuPx = duPx;
            if (dvPx > maxDvPx)
                maxDvPx = dvPx;
        }
    }
    // Anchored weighted diffusion (6 passes): propagate confident node shifts smoothly across
    // cheeks, forehead, jaw, and torso without diluting confident 3D feature anchors.
    const CLAMP_U = 0.010;
    const CLAMP_V = 0.030;
    const rawDu = new Float32Array(duGrid);
    const rawDv = new Float32Array(dvGrid);
    const rawConf = new Float32Array(confGrid);
    for (let pass = 0; pass < 6; pass++) {
        const ndu = new Float32Array(duGrid);
        const ndv = new Float32Array(dvGrid);
        const nconf = new Float32Array(confGrid);
        for (let gy = 0; gy < GRID; gy++) {
            for (let gx = 0; gx < GRID; gx++) {
                const node = gy * GRID + gx;
                let wSum = 0, duAcc = 0, dvAcc = 0, maxNeighborConf = 0;
                for (let oy = -1; oy <= 1; oy++) {
                    const ny = gy + oy;
                    if (ny < 0 || ny >= GRID)
                        continue;
                    for (let ox = -1; ox <= 1; ox++) {
                        const nx = gx + ox;
                        if (nx < 0 || nx >= GRID)
                            continue;
                        const nn = ny * GRID + nx;
                        const c = confGrid[nn];
                        if (c <= 1e-4)
                            continue;
                        const spatial = (ox === 0 && oy === 0) ? 2.5 : (ox === 0 || oy === 0 ? 1.0 : 0.6);
                        const w = c * spatial;
                        wSum += w;
                        duAcc += w * duGrid[nn];
                        dvAcc += w * dvGrid[nn];
                        if (c > maxNeighborConf)
                            maxNeighborConf = c;
                    }
                }
                if (rawConf[node] > 1e-4) {
                    const anchorW = rawConf[node] * 3.6;
                    ndu[node] = (duAcc + anchorW * rawDu[node]) / (wSum + anchorW);
                    ndv[node] = (dvAcc + anchorW * rawDv[node]) / (wSum + anchorW);
                    nconf[node] = rawConf[node];
                }
                else if (wSum > 1e-4) {
                    ndu[node] = (duAcc / wSum) * 0.88;
                    ndv[node] = (dvAcc / wSum) * 0.88;
                    nconf[node] = maxNeighborConf * 0.60;
                }
            }
        }
        duGrid.set(ndu);
        dvGrid.set(ndv);
        confGrid.set(nconf);
    }
    for (let i = 0; i < duGrid.length; i++) {
        duGrid[i] = clamp(duGrid[i], -CLAMP_U, CLAMP_U);
        dvGrid[i] = clamp(dvGrid[i], -CLAMP_V, CLAMP_V);
    }
    console.log('[mv-tex-4k] cam' + camIndex + ' localReg: active=' + activeNodes + '/256' +
        ' maxDu=' + maxDuPx.toFixed(1) + 'px maxDv=' + maxDvPx.toFixed(1) + 'px');
    return { duGrid, dvGrid };
}
/**
 * Strips residual peripheral cool-slate studio backdrop pockets (#D4DCE6 / #B8C2CE) trapped inside
 * thin outer hair/branch/spoke loops before RGB edge decontamination so dark filaments never get
 * light grey-blue backdrop streaks bled or projected onto 3D surfaces.
 */
function stripResidualStudioBackdropWebs(photoRgb, rawAlpha) {
    const W = PHOTO_RES;
    const H = PHOTO_RES;
    const total = W * H;
    // Detect peripheral pockets within 36px of transparent background where pixels match the
    // desaturated cool-slate turnaround backdrop (#D4DCE6..#96A2B2: b >= g >= r, b - r in [8..28], sat <= 30)
    // AND sit adjacent to much darker high-contrast filaments (luma <= 95).
    const isCoolWebCand = new Uint8Array(total);
    const isDarkFilament = new Uint8Array(total);
    for (let p = 0; p < total; p++) {
        if (rawAlpha[p] < 0.05)
            continue;
        const o = p * 3;
        const r = photoRgb[o], g = photoRgb[o + 1], b = photoRgb[o + 2];
        const luma = 0.299 * r + 0.587 * g + 0.114 * b;
        if (luma <= 95 && rawAlpha[p] >= 0.45) {
            isDarkFilament[p] = 1;
            continue;
        }
        const sat = Math.max(r, g, b) - Math.min(r, g, b);
        const br = b - r;
        if (sat <= 30 && br >= 8 && br <= 30 && b >= g && g >= r - 2 && luma >= 125 && luma <= 232) {
            isCoolWebCand[p] = 1;
        }
    }
    const visited = new Uint8Array(total);
    const q = new Int32Array(total);
    const comp = [];
    const maxPocketPx = Math.round(total * 0.015); // <= 1.5% of canvas (never touches grey bodies/plinths)
    for (let start = 0; start < total; start++) {
        if (!isCoolWebCand[start] || visited[start])
            continue;
        comp.length = 0;
        let head = 0, tail = 0;
        visited[start] = 1;
        q[tail++] = start;
        let touchesAir = 0;
        let touchesDark = 0;
        let perim = 0;
        while (head < tail) {
            const cur = q[head++];
            comp.push(cur);
            const x = cur % W;
            const y = (cur - x) / W;
            const nbs = [
                x > 0 ? cur - 1 : -1,
                x + 1 < W ? cur + 1 : -1,
                y > 0 ? cur - W : -1,
                y + 1 < H ? cur + W : -1,
            ];
            for (const np of nbs) {
                if (np < 0)
                    continue;
                if (isCoolWebCand[np]) {
                    if (!visited[np]) {
                        visited[np] = 1;
                        q[tail++] = np;
                    }
                }
                else {
                    perim++;
                    if (rawAlpha[np] < 0.20)
                        touchesAir++;
                    else if (isDarkFilament[np])
                        touchesDark++;
                }
            }
        }
        if (comp.length > 0 &&
            comp.length <= maxPocketPx &&
            perim > 0 &&
            touchesDark >= Math.max(4, Math.floor(perim * 0.32)) &&
            (touchesAir >= 2 || (touchesDark / perim >= 0.68 && comp.length <= Math.round(total * 0.005)))) {
            for (const cp of comp) {
                rawAlpha[cp] = 0;
            }
        }
    }
}
async function prepareViewData(viewBuf, camIndex, pos, nrm, idx, uv, baseRgba, texW, texH) {
    const rawRgba = await (0, sharp_1.default)(viewBuf, { failOn: 'none' })
        .rotate()
        .resize(PHOTO_RES, PHOTO_RES, { fit: 'fill', kernel: sharp_1.default.kernel.lanczos3 })
        .ensureAlpha()
        .raw()
        .toBuffer();
    const pTotal = PHOTO_RES * PHOTO_RES;
    const photoRgb = new Uint8Array(pTotal * 3);
    const rawAlpha = new Float32Array(pTotal);
    for (let i = 0, s = 0, d = 0; i < pTotal; i++, s += 4, d += 3) {
        photoRgb[d] = rawRgba[s];
        photoRgb[d + 1] = rawRgba[s + 1];
        photoRgb[d + 2] = rawRgba[s + 2];
        rawAlpha[i] = rawRgba[s + 3] / 255.0;
    }
    stripResidualStudioBackdropWebs(photoRgb, rawAlpha);
    // Decontaminate boundary cutout pixels (6 passes outward propagation from solid interior)
    let solid = new Uint8Array(pTotal);
    for (let i = 0; i < pTotal; i++) {
        if (rawAlpha[i] >= 0.94)
            solid[i] = 1;
    }
    let nextSolid = new Uint8Array(solid);
    for (let pass = 0; pass < 6; pass++) {
        let anyGrown = false;
        for (let y = 0; y < PHOTO_RES; y++) {
            const row = y * PHOTO_RES;
            for (let x = 0; x < PHOTO_RES; x++) {
                const p = row + x;
                if (solid[p])
                    continue;
                let sr = 0, sg = 0, sb = 0, n = 0;
                if (x > 0 && solid[p - 1]) {
                    const o = (p - 1) * 3;
                    sr += photoRgb[o];
                    sg += photoRgb[o + 1];
                    sb += photoRgb[o + 2];
                    n++;
                }
                if (x + 1 < PHOTO_RES && solid[p + 1]) {
                    const o = (p + 1) * 3;
                    sr += photoRgb[o];
                    sg += photoRgb[o + 1];
                    sb += photoRgb[o + 2];
                    n++;
                }
                if (y > 0 && solid[p - PHOTO_RES]) {
                    const o = (p - PHOTO_RES) * 3;
                    sr += photoRgb[o];
                    sg += photoRgb[o + 1];
                    sb += photoRgb[o + 2];
                    n++;
                }
                if (y + 1 < PHOTO_RES && solid[p + PHOTO_RES]) {
                    const o = (p + PHOTO_RES) * 3;
                    sr += photoRgb[o];
                    sg += photoRgb[o + 1];
                    sb += photoRgb[o + 2];
                    n++;
                }
                if (n > 0) {
                    const o = p * 3;
                    photoRgb[o] = Math.round(sr / n);
                    photoRgb[o + 1] = Math.round(sg / n);
                    photoRgb[o + 2] = Math.round(sb / n);
                    nextSolid[p] = 1;
                    anyGrown = true;
                }
            }
        }
        if (!anyGrown)
            break;
        solid = nextSolid;
        if (pass < 5)
            nextSolid = new Uint8Array(solid);
    }
    const isSide = camIndex === 1 || camIndex === 3;
    const erodeR = camIndex === 0 ? 4 : 10;
    const blurR = camIndex === 0 ? 4 : 8;
    let erodedAlpha = separableMinMax(rawAlpha, PHOTO_RES, PHOTO_RES, erodeR, false);
    erodedAlpha = separableBoxBlur(erodedAlpha, PHOTO_RES, PHOTO_RES, blurR);
    const zbuf = rasterizeCameraZBuffer(pos, idx, camIndex);
    const geomSig = rasterizeCameraGeomSignals(pos, nrm, idx, camIndex);
    const reg = compute2dRegistration(zbuf, rawAlpha, photoRgb, geomSig.geomEdge, camIndex);
    const baseLuma512 = rasterizeCameraBaseLuma(pos, idx, uv, baseRgba, texW, texH, camIndex);
    const localReg = computeLocalContentRegistration(baseLuma512, geomSig.geomShade, geomSig.geomEdge, geomSig.geomGy, geomSig.z512, photoRgb, rawAlpha, reg, camIndex);
    // Keep per-row U shift strictly on side profiles (90°/270°); front/back use 2D similarity + 3D-guided local reg.
    const uShiftByRow = isSide ? computeSideRowShiftU(zbuf, rawAlpha, reg) : new Float32Array(ZBUF_RES);
    const zMinNear = separableMinMax(zbuf, ZBUF_RES, ZBUF_RES, 1, false);
    let zMinWide;
    if (isSide) {
        // Suppress thin (<10px) foreground details (e.g. side mirrors) before dilating large foreground bodies.
        const zOpened = separableMinMax(zbuf, ZBUF_RES, ZBUF_RES, 5, true);
        zMinWide = separableMinMax(zOpened, ZBUF_RES, ZBUF_RES, 28, false);
    }
    else {
        zMinWide = separableMinMax(zbuf, ZBUF_RES, ZBUF_RES, 12, false);
    }
    zMinWide = separableBoxBlur(zMinWide, ZBUF_RES, ZBUF_RES, 3);
    const zFgOnly = new Float32Array(ZBUF_RES * ZBUF_RES);
    for (let p = 0; p < zbuf.length; p++) {
        zFgOnly[p] = zbuf[p] < 1e8 ? zbuf[p] : -1e9;
    }
    const zMaxInternal = isSide
        ? separableMinMax(zFgOnly, ZBUF_RES, ZBUF_RES, 10, true)
        : zFgOnly;
    const photoLowBuf = await (0, sharp_1.default)(Buffer.from(photoRgb.buffer, photoRgb.byteOffset, photoRgb.byteLength), { raw: { width: PHOTO_RES, height: PHOTO_RES, channels: 3 } })
        .blur(isSide ? 2.5 : 9)
        .raw()
        .toBuffer();
    const photoLowRgb = new Uint8Array(photoLowBuf.buffer, photoLowBuf.byteOffset, photoLowBuf.byteLength);
    return {
        camIndex,
        photoRgb,
        photoLowRgb,
        erodedAlpha,
        uShiftByRow,
        zbuf,
        zMinNear,
        zMinWide,
        zMaxInternal,
        gainR: 1.0,
        gainG: 1.0,
        gainB: 1.0,
        regScaleU: reg.scaleU,
        regScaleV: reg.scaleV,
        regDu: reg.du,
        regDv: reg.dv,
        regCxM: reg.cxM,
        regCyM: reg.cyM,
        regCxP: reg.cxP,
        regCyP: reg.cyP,
        localDuGrid: localReg.duGrid,
        localDvGrid: localReg.dvGrid,
    };
}
function measureClosedRowSpan1D(isFg, width, maxGap) {
    let minX = -1;
    let maxX = -1;
    let fgCount = 0;
    let gap = 0;
    let hasRun = false;
    for (let x = 0; x < width; x++) {
        if (isFg(x)) {
            if (!hasRun) {
                minX = x;
                hasRun = true;
            }
            else if (gap > 0 && gap <= maxGap) {
                fgCount += gap;
            }
            gap = 0;
            fgCount++;
            maxX = x;
        }
        else if (hasRun) {
            gap++;
        }
    }
    if (!hasRun)
        return null;
    const span = maxX - minX + 1;
    return { minX, maxX, span, fill: fgCount / span };
}
function boxBlur1DF32(src, radius) {
    const n = src.length;
    const dst = new Float32Array(n);
    if (n === 0 || radius <= 0) {
        dst.set(src);
        return dst;
    }
    const win = 2 * radius + 1;
    const inv = 1 / win;
    let sum = src[0] * (radius + 1);
    for (let k = 1; k <= radius; k++) {
        sum += src[Math.min(n - 1, k)];
    }
    for (let i = 0; i < n; i++) {
        dst[i] = sum * inv;
        const outI = Math.max(0, i - radius);
        const inI = Math.min(n - 1, i + radius + 1);
        sum += src[inI] - src[outI];
    }
    return dst;
}
/**
 * Computes a Lipschitz-bounded per-row horizontal U shift registering a 2D side view silhouette to the
 * rasterized 3D mesh silhouette so side-view projection never paints double features (e.g. a second ear).
 */
function computeSideRowShiftU(zbuf, rawAlpha, reg) {
    const out = new Float32Array(ZBUF_RES);
    let meshMinX = ZBUF_RES;
    let meshMaxX = -1;
    let meshMinY = ZBUF_RES;
    let meshMaxY = -1;
    for (let y = 0; y < ZBUF_RES; y++) {
        const row = y * ZBUF_RES;
        for (let x = 0; x < ZBUF_RES; x++) {
            if (zbuf[row + x] < 1e8) {
                if (x < meshMinX)
                    meshMinX = x;
                if (x > meshMaxX)
                    meshMaxX = x;
                if (y < meshMinY)
                    meshMinY = y;
                if (y > meshMaxY)
                    meshMaxY = y;
            }
        }
    }
    if (meshMaxX < meshMinX)
        return out;
    const meshH = meshMaxY - meshMinY + 1;
    if (meshH < 128)
        return out;
    const rawShift = new Float32Array(ZBUF_RES);
    const validY = [];
    const photoGap = Math.max(3, Math.round(3 * (PHOTO_RES / ZBUF_RES)));
    for (let y = 0; y < ZBUF_RES; y++) {
        const zRow = y * ZBUF_RES;
        const vMesh = (y + 0.5) / ZBUF_RES;
        const vPhoto = clamp(reg.cyP + (vMesh - reg.cyM) * reg.scaleV + reg.dv, 0, 0.9995);
        const pRow = Math.min(PHOTO_RES - 1, Math.floor(vPhoto * PHOTO_RES)) * PHOTO_RES;
        const sm = measureClosedRowSpan1D((x) => zbuf[zRow + x] < 1e8, ZBUF_RES, 3);
        const sp = measureClosedRowSpan1D((x) => rawAlpha[pRow + x] >= 0.5, PHOTO_RES, photoGap);
        if (!sm || !sp)
            continue;
        const meshSpanU = sm.span / ZBUF_RES;
        const photoSpanU = sp.span / PHOTO_RES;
        if (meshSpanU < 0.03 || photoSpanU < 0.03)
            continue;
        if (sm.fill < 0.84 || sp.fill < 0.84)
            continue;
        const ratio = photoSpanU / Math.max(1e-4, meshSpanU * reg.scaleU);
        if (ratio < 0.82 || ratio > 1.22)
            continue;
        const cMeshU = (0.5 * (sm.minX + sm.maxX) + 0.5) / ZBUF_RES;
        const cPhotoU = (0.5 * (sp.minX + sp.maxX) + 0.5) / PHOTO_RES;
        const expectedPhotoU = reg.cxP + (cMeshU - reg.cxM) * reg.scaleU + reg.du;
        rawShift[y] = clamp(cPhotoU - expectedPhotoU, -0.035, 0.035);
        validY.push(y);
    }
    // Wide scenes with two objects (#113 girl + husky on bench) leave a gap between figures in the middle;
    // closed rows exist only on the head (top) and bench (bottom), so require far fewer valid rows.
    if (validY.length < Math.max(40, 0.22 * meshH))
        return out;
    const sorted = validY.map((y) => rawShift[y]).sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    const med = sorted.length % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
    const firstY = validY[0];
    const lastY = validY[validY.length - 1];
    const sigmaOut = 0.04 * ZBUF_RES;
    let interp = new Float32Array(ZBUF_RES);
    let ptr = 0;
    for (let y = 0; y < ZBUF_RES; y++) {
        let v;
        if (y <= firstY) {
            v = rawShift[firstY];
        }
        else if (y >= lastY) {
            v = rawShift[lastY];
        }
        else {
            while (ptr + 1 < validY.length && validY[ptr + 1] < y)
                ptr++;
            const y0 = validY[ptr];
            const y1 = validY[ptr + 1];
            const t = y1 > y0 ? (y - y0) / (y1 - y0) : 0;
            v = rawShift[y0] * (1 - t) + rawShift[y1] * t;
        }
        const distOut = Math.max(0, firstY - y, y - lastY);
        const decay = Math.exp(-0.5 * (distOut / sigmaOut) ** 2);
        interp[y] = med + (v - med) * decay;
    }
    const blurR = Math.max(1, Math.round(0.014 * ZBUF_RES));
    interp = boxBlur1DF32(interp, blurR);
    interp = boxBlur1DF32(interp, blurR);
    interp = boxBlur1DF32(interp, blurR);
    const deadzone = 0.002;
    for (let y = 0; y < ZBUF_RES; y++) {
        const s = interp[y];
        const mag = Math.max(0, Math.abs(s) - deadzone);
        const eff = s < 0 ? -mag : s > 0 ? mag : 0;
        out[y] = clamp(eff, -0.035, 0.035);
    }
    const maxStep = 0.00018;
    for (let y = 1; y < ZBUF_RES; y++) {
        out[y] = clamp(out[y], out[y - 1] - maxStep, out[y - 1] + maxStep);
    }
    for (let y = ZBUF_RES - 2; y >= 0; y--) {
        out[y] = clamp(out[y], out[y + 1] - maxStep, out[y + 1] + maxStep);
    }
    return out;
}
function calibrateColorGains(views, pos, nrm, uv, baseRgba, texW, texH) {
    const nVerts = pos.length / 3;
    const step = Math.max(1, Math.floor(nVerts / 24000));
    const rgbTmp = new Float64Array(3);
    const front = views[0];
    let sumPr = 0, sumPg = 0, sumPb = 0;
    let sumBr = 0, sumBg = 0, sumBb = 0;
    let frontCnt = 0;
    for (let i = 0; i < nVerts; i += step) {
        const o = i * 3;
        const mx = -pos[o], my = pos[o + 1], mz = -pos[o + 2];
        const nx = -nrm[o], ny = nrm[o + 1], nz = -nrm[o + 2];
        const cx = mapToCamX(front.camIndex, mx, my, mz);
        const cz = mapToCamZ(front.camIndex, mx, my, mz);
        const cnx = mapToCamX(front.camIndex, nx, ny, nz);
        const cnz = mapToCamZ(front.camIndex, nx, ny, nz);
        const pDepth = Math.max(0.05, CANONICAL_RADIUS - cz);
        const rLen = Math.hypot(cx, my, pDepth) || 1;
        const nLen = Math.hypot(cnx, ny, cnz) || 1;
        const cosTheta = (-cx * cnx - my * ny + pDepth * cnz) / (rLen * nLen);
        if (cosTheta < 0.72)
            continue;
        const pu = 0.5 + cx / (2 * pDepth * TAN_HALF);
        const pv = 0.5 - my / (2 * pDepth * TAN_HALF);
        if (pu <= 0.01 || pu >= 0.99 || pv <= 0.01 || pv >= 0.99)
            continue;
        if (pDepth - sampleFloatNearest(front.zMinNear, ZBUF_RES, pu, pv) > 0.01)
            continue;
        if (pDepth - sampleFloatBilinear(front.zMinWide, ZBUF_RES, pu, pv) >= 0.12)
            continue;
        const [puPhoto, pvPhoto] = mapMeshToPhoto(front, pu, pv);
        if (sampleFloatBilinear(front.erodedAlpha, PHOTO_RES, puPhoto, pvPhoto) < 0.85)
            continue;
        sampleRgbBilinear(front.photoRgb, PHOTO_RES, puPhoto, pvPhoto, rgbTmp);
        const tu = clamp(Math.floor(uv[i * 2] * texW), 0, texW - 1);
        const tv = clamp(Math.floor(uv[i * 2 + 1] * texH), 0, texH - 1);
        const bOff = (tv * texW + tu) * 4;
        sumPr += rgbTmp[0];
        sumPg += rgbTmp[1];
        sumPb += rgbTmp[2];
        sumBr += baseRgba[bOff];
        sumBg += baseRgba[bOff + 1];
        sumBb += baseRgba[bOff + 2];
        frontCnt++;
    }
    let baseGainR = 1.0, baseGainG = 1.0, baseGainB = 1.0;
    if (frontCnt > 200) {
        baseGainR = clamp(sumPr / Math.max(1, sumBr), 0.85, 1.18);
        baseGainG = clamp(sumPg / Math.max(1, sumBg), 0.85, 1.18);
        baseGainB = clamp(sumPb / Math.max(1, sumBb), 0.85, 1.18);
    }
    for (let vIdx = 1; vIdx < views.length; vIdx++) {
        const vp = views[vIdx];
        let sPr = 0, sPg = 0, sPb = 0;
        let sBr = 0, sBg = 0, sBb = 0;
        let c = 0;
        for (let i = 0; i < nVerts; i += step) {
            const o = i * 3;
            const mx = -pos[o], my = pos[o + 1], mz = -pos[o + 2];
            const nx = -nrm[o], ny = nrm[o + 1], nz = -nrm[o + 2];
            const cx = mapToCamX(vp.camIndex, mx, my, mz);
            const cz = mapToCamZ(vp.camIndex, mx, my, mz);
            const cnx = mapToCamX(vp.camIndex, nx, ny, nz);
            const cnz = mapToCamZ(vp.camIndex, nx, ny, nz);
            const pDepth = Math.max(0.05, CANONICAL_RADIUS - cz);
            const rLen = Math.hypot(cx, my, pDepth) || 1;
            const nLen = Math.hypot(cnx, ny, cnz) || 1;
            const cosTheta = (-cx * cnx - my * ny + pDepth * cnz) / (rLen * nLen);
            if (cosTheta < 0.72)
                continue;
            const pu = 0.5 + cx / (2 * pDepth * TAN_HALF);
            const pv = 0.5 - my / (2 * pDepth * TAN_HALF);
            if (pu <= 0.01 || pu >= 0.99 || pv <= 0.01 || pv >= 0.99)
                continue;
            if (pDepth - sampleFloatNearest(vp.zMinNear, ZBUF_RES, pu, pv) > 0.01)
                continue;
            if (pDepth - sampleFloatBilinear(vp.zMinWide, ZBUF_RES, pu, pv) >= 0.12)
                continue;
            const [puReg, pvPhoto] = mapMeshToPhoto(vp, pu, pv);
            const puPhoto = clamp(puReg + vp.uShiftByRow[clamp(Math.floor(pv * ZBUF_RES), 0, ZBUF_RES - 1)], 0.002, 0.998);
            if (sampleFloatBilinear(vp.erodedAlpha, PHOTO_RES, puPhoto, pvPhoto) < 0.85)
                continue;
            sampleRgbBilinear(vp.photoRgb, PHOTO_RES, puPhoto, pvPhoto, rgbTmp);
            const tu = clamp(Math.floor(uv[i * 2] * texW), 0, texW - 1);
            const tv = clamp(Math.floor(uv[i * 2 + 1] * texH), 0, texH - 1);
            const bOff = (tv * texW + tu) * 4;
            sPr += rgbTmp[0];
            sPg += rgbTmp[1];
            sPb += rgbTmp[2];
            sBr += Math.min(255, baseRgba[bOff] * baseGainR);
            sBg += Math.min(255, baseRgba[bOff + 1] * baseGainG);
            sBb += Math.min(255, baseRgba[bOff + 2] * baseGainB);
            c++;
        }
        if (c > 150) {
            vp.gainR = clamp(sBr / Math.max(1, sPr), 0.92, 1.08);
            vp.gainG = clamp(sBg / Math.max(1, sPg), 0.92, 1.08);
            vp.gainB = clamp(sBb / Math.max(1, sPb), 0.92, 1.08);
        }
    }
    return [baseGainR, baseGainG, baseGainB];
}
// Per-point projection candidates (max 4 cameras), module-level to keep evaluatePointProjection allocation-free.
const candCos = new Float64Array(8);
const candW = new Float64Array(8);
const candNorm = new Float64Array(8);
const candR = new Float64Array(8);
const candG = new Float64Array(8);
const candB = new Float64Array(8);
let candCount = 0;
/** Pure incidence cosine of camera slot camIdx at a surface point (no visibility / alpha tests). */
function geometricViewCos(camIdx, pmx, pmy, pmz, pnx, pny, pnz) {
    let cx;
    let cz;
    let cnx;
    let cnz;
    if (camIdx === 0) {
        cx = pmx;
        cz = pmz;
        cnx = pnx;
        cnz = pnz;
    }
    else if (camIdx === 2) {
        cx = -pmx;
        cz = -pmz;
        cnx = -pnx;
        cnz = -pnz;
    }
    else if (camIdx === 1) {
        cx = -pmz;
        cz = pmx;
        cnx = -pnz;
        cnz = pnx;
    }
    else {
        cx = pmz;
        cz = -pmx;
        cnx = pnz;
        cnz = -pnx;
    }
    const pDepth = Math.max(0.05, CANONICAL_RADIUS - cz);
    const rayLen = Math.hypot(cx, pmy, pDepth) || 1;
    return (-cx * cnx - pmy * pny + pDepth * cnz) / rayLen;
}
function pushProjectionCandidate(cosTheta, w, wNorm, r, g, b) {
    if (candCount >= 8)
        return;
    candCos[candCount] = cosTheta;
    candW[candCount] = w;
    candNorm[candCount] = wNorm;
    candR[candCount] = r;
    candG[candCount] = g;
    candB[candCount] = b;
    candCount++;
}
/**
 * Evaluates multi-view projection at a single 3D surface point (pmx, pmy, pmz) with normal (pnx, pny, pnz)
 * into outProj [wSum, wMax, mvR, mvG, mvB] with zero heap allocations.
 */
function evaluatePointProjection(views, pmx, pmy, pmz, pnx, pny, pnz, bR, bG, bB, useBicubic, rgbTmp, lowTmp, outProj) {
    let wSum = 0;
    let wMax = 0;
    let accR = 0;
    let accG = 0;
    let accB = 0;
    let frontCos = 0;
    let frontQual = 0;
    let frontHullCos = 0;
    let frontThinSpanPx = 9999;
    let fbWeight = 0;
    let fbMaxNorm = 0;
    let fbAccR = 0;
    let fbAccG = 0;
    let fbAccB = 0;
    candCount = 0;
    // Pass 0: Front (0°) and Back (180°) hemispheres
    for (let vi = 0; vi < views.length; vi++) {
        const vp = views[vi];
        const camIdx = vp.camIndex;
        if (camIdx !== 0 && camIdx !== 2)
            continue;
        let cx = 0;
        let cz = 0;
        let cnx = 0;
        let cnz = 0;
        if (camIdx === 0) {
            if (pnz < 0.04)
                continue;
            cx = pmx;
            cz = pmz;
            cnx = pnx;
            cnz = pnz;
        }
        else {
            if (-pnz < 0.08)
                continue;
            cx = -pmx;
            cz = -pmz;
            cnx = -pnx;
            cnz = -pnz;
        }
        const cosMin = camIdx === 0 ? Number(process.env.MV_TEX_FRONT_COSMIN || 0.14) : 0.20;
        const pDepth = Math.max(0.05, CANONICAL_RADIUS - cz);
        const rayLen = Math.hypot(cx, pmy, pDepth) || 1;
        const cosTheta = (-cx * cnx - pmy * pny + pDepth * cnz) / rayLen;
        if (cosTheta <= cosMin)
            continue;
        const pu = 0.5 + cx / (2 * pDepth * TAN_HALF);
        const pv = 0.5 - pmy / (2 * pDepth * TAN_HALF);
        if (pu <= 0.002 || pu >= 0.998 || pv <= 0.002 || pv >= 0.998)
            continue;
        // Cliff-safe slope-compensated visibility (#266): smooth continuous slopes (nose sidewalls)
        // get exact bilinear Z with zero chalk-white dropout, while overhanging depth cliffs (nostril
        // wing over cheek, jaw over hair/neck) get strict zMinNear occlusion so dark shadows/hair
        // never bleed onto background skin.
        const zSample = sampleZSlopeSafe(vp.zbuf, ZBUF_RES, pu, pv);
        const zDiffNear = pDepth - sampleFloatNearest(vp.zMinNear, ZBUF_RES, pu, pv);
        let wVis;
        if (zSample.isCliff) {
            const zSlopeBias = 0.0020 / Math.max(0.22, cosTheta);
            const zNearLo = 0.0035 + zSlopeBias;
            const zNearHi = 0.0105 + zSlopeBias * 1.25;
            if (zDiffNear > zNearHi)
                continue;
            wVis = 1 - smoothstep(zNearLo, zNearHi, zDiffNear);
        }
        else {
            const tanSlope = Math.min(5.0, Math.sqrt(Math.max(0, 1 - cosTheta * cosTheta)) / Math.max(0.14, cosTheta));
            const zBilDiff = pDepth - zSample.z;
            const zBilTol = 0.0032 + 0.0014 * tanSlope;
            if (zBilDiff > zBilTol * 2.0)
                continue;
            const zPenHi = 0.022 + 0.0040 * tanSlope;
            if (zDiffNear > zPenHi)
                continue;
            wVis = (1 - smoothstep(zBilTol * 0.8, zBilTol * 2.0, zBilDiff)) *
                (1 - 0.65 * smoothstep(0.010 + 0.0025 * tanSlope, zPenHi, zDiffNear));
        }
        const zDiffWide = pDepth - sampleFloatBilinear(vp.zMinWide, ZBUF_RES, pu, pv);
        if (zDiffWide >= 0.12)
            continue;
        const wOcc = 1 - smoothstep(0.065, 0.12, zDiffWide);
        const [puPhoto, pvPhoto] = mapMeshToPhoto(vp, pu, pv);
        if (camIdx === 0) {
            frontHullCos = cosTheta * wVis * wOcc;
        }
        const erodedA = sampleFloatBilinear(vp.erodedAlpha, PHOTO_RES, puPhoto, pvPhoto);
        if (erodedA <= 0.35)
            continue;
        const wAlpha = smoothstep(0.35, 0.92, erodedA);
        if (useBicubic && cosTheta > 0.55) {
            sampleRgbBicubic(vp.photoRgb, PHOTO_RES, puPhoto, pvPhoto, rgbTmp);
        }
        else {
            sampleRgbBilinear(vp.photoRgb, PHOTO_RES, puPhoto, pvPhoto, rgbTmp);
        }
        const sR = clamp(rgbTmp[0] * vp.gainR, 0, 255);
        const sG = clamp(rgbTmp[1] * vp.gainG, 0, 255);
        const sB = clamp(rgbTmp[2] * vp.gainB, 0, 255);
        let effR = sR;
        let effG = sG;
        let effB = sB;
        // Always guard grazing angles (cosTheta < 0.30) even when erodedA == 1.0, because internal
        // foreground-over-foreground silhouettes (e.g. skin jawline against opaque dark hair behind it!)
        // have erodedA == 1.0; whiteWash still overrides chalk-white baseRgba on steep nose slopes.
        if (camIdx === 2 || cosTheta < 0.30 || erodedA < 0.78) {
            sampleRgbBilinear(vp.photoLowRgb, PHOTO_RES, puPhoto, pvPhoto, lowTmp);
            const lR = clamp(lowTmp[0] * vp.gainR, 0, 255);
            const lG = clamp(lowTmp[1] * vp.gainG, 0, 255);
            const lB = clamp(lowTmp[2] * vp.gainB, 0, 255);
            const lumaLow = 0.299 * lR + 0.587 * lG + 0.114 * lB;
            const lumaBase = 0.299 * bR + 0.587 * bG + 0.114 * bB;
            const satBase = Math.max(bR, bG, bB) - Math.min(bR, bG, bB);
            const whiteWash = smoothstep(204, 230, lumaBase) *
                (1 - smoothstep(12, 26, satBase)) *
                smoothstep(0.20, 0.52, cosTheta);
            const mismatch = Math.max(Math.abs(lumaLow - lumaBase) / 255, (Math.abs(lR - bR) + Math.abs(lG - bG) + Math.abs(lB - bB)) / 765);
            const grazeFactor = camIdx === 2
                ? 1.0
                : Math.max(1 - smoothstep(0.14, 0.30, cosTheta), 1 - smoothstep(0.40, 0.78, erodedA));
            const trust = Math.max(whiteWash, 1 - grazeFactor * smoothstep(camIdx === 0 ? 0.20 : 0.16, camIdx === 0 ? 0.38 : 0.30, mismatch));
            const detKeep = trust * trust;
            effR = clamp(bR * (1 - trust) + lR * trust + (sR - lR) * detKeep, 0, 255);
            effG = clamp(bG * (1 - trust) + lG * trust + (sG - lG) * detKeep, 0, 255);
            effB = clamp(bB * (1 - trust) + lB * trust + (sB - lB) * detKeep, 0, 255);
        }
        const ang = camIdx === 0
            ? smoothstep(Number(process.env.MV_TEX_FRONT_ANG_LO || 0.14), Number(process.env.MV_TEX_FRONT_ANG_HI || 0.48), cosTheta)
            : smoothstep(0.20, 0.72, cosTheta);
        const camBoost = camIdx === 0 ? TUNE_FRONT_BOOST : 1.30;
        const w = ang * ang * camBoost * wAlpha * wVis * wOcc;
        if (w <= 0.005)
            continue;
        if (camIdx === 0) {
            frontCos = cosTheta;
            frontQual = wAlpha * wVis * wOcc;
            // Measure local horizontal opaque width around the front-visible point so
            // thin protruding features (finger, glasses frame, antenna, ear tip) can
            // keep front ownership against staggered side-view ghost blending.
            if (frontQual >= 0.30 && cosTheta >= 0.24) {
                const px0 = clamp(Math.round(puPhoto * (PHOTO_RES - 1)), 0, PHOTO_RES - 1);
                const py0 = clamp(Math.round(pvPhoto * (PHOTO_RES - 1)), 0, PHOTO_RES - 1);
                const rowBase = py0 * PHOTO_RES;
                let leftSteps = 0;
                let rightSteps = 0;
                for (let dx = 1; dx <= 26 && px0 - dx >= 0; dx++) {
                    if (vp.erodedAlpha[rowBase + px0 - dx] > 0.25)
                        leftSteps = dx;
                    else
                        break;
                }
                for (let dx = 1; dx <= 26 && px0 + dx < PHOTO_RES; dx++) {
                    if (vp.erodedAlpha[rowBase + px0 + dx] > 0.25)
                        rightSteps = dx;
                    else
                        break;
                }
                frontThinSpanPx = leftSteps + rightSteps + 1;
            }
        }
        fbWeight += w;
        fbAccR += w * effR;
        fbAccG += w * effG;
        fbAccB += w * effB;
        const wNormCand = w / camBoost;
        if (wNormCand > fbMaxNorm)
            fbMaxNorm = wNormCand;
        pushProjectionCandidate(cosTheta, w, wNormCand, effR, effG, effB);
    }
    // Smooth C1 wide Front ownership & visual-hull rim suppression plus trust-weighted consensus.
    let wFrontSuppress = 1 - smoothstep(TUNE_SUPP_LO, TUNE_SUPP_HI, Math.max(frontCos * frontQual, frontHullCos));
    // Thin protruding front-visible feature (<= 46px wide at 2048px): keep front
    // ownership so Pass 1 side views cannot ghost-blend staggered far-hand seams.
    if (frontThinSpanPx <= 46) {
        wFrontSuppress *= 0.12;
    }
    const fbTrust = fbWeight > 0.005 ? smoothstep(0.025, 0.22, fbMaxNorm) : 0;
    const fbR = fbWeight > 0.005 ? fbAccR / fbWeight : 0;
    const fbG = fbWeight > 0.005 ? fbAccG / fbWeight : 0;
    const fbB = fbWeight > 0.005 ? fbAccB / fbWeight : 0;
    const lumaFB = fbWeight > 0.005 ? 0.299 * fbR + 0.587 * fbG + 0.114 * fbB : 0;
    // Pass 1: Side views (90° and 270°) with frequency-separated albedo/detail blending
    if (wFrontSuppress > 0.005) {
        for (let vi = 0; vi < views.length; vi++) {
            const vp = views[vi];
            const camIdx = vp.camIndex;
            if (camIdx !== 1 && camIdx !== 3)
                continue;
            let cx = 0;
            let cz = 0;
            let cnx = 0;
            let cnz = 0;
            if (camIdx === 1) {
                if (pnx < 0.28)
                    continue;
                cx = -pmz;
                cz = pmx;
                cnx = -pnz;
                cnz = pnx;
            }
            else {
                if (-pnx < 0.28)
                    continue;
                cx = pmz;
                cz = -pmx;
                cnx = pnz;
                cnz = -pnx;
            }
            const pDepth = Math.max(0.05, CANONICAL_RADIUS - cz);
            const rayLen = Math.hypot(cx, pmy, pDepth) || 1;
            const cosTheta = (-cx * cnx - pmy * pny + pDepth * cnz) / rayLen;
            if (cosTheta <= 0.32)
                continue;
            const pu = 0.5 + cx / (2 * pDepth * TAN_HALF);
            const pv = 0.5 - pmy / (2 * pDepth * TAN_HALF);
            if (pu <= 0.002 || pu >= 0.998 || pv <= 0.002 || pv >= 0.998)
                continue;
            const zSampleSide = sampleZSlopeSafe(vp.zbuf, ZBUF_RES, pu, pv);
            const zDiffNear = pDepth - sampleFloatNearest(vp.zMinNear, ZBUF_RES, pu, pv);
            let wVis;
            if (zSampleSide.isCliff) {
                if (zDiffNear > 0.014)
                    continue;
                wVis = 1 - smoothstep(0.005, 0.014, zDiffNear);
            }
            else {
                const sideTanSlope = Math.min(4.5, Math.sqrt(Math.max(0, 1 - cosTheta * cosTheta)) / Math.max(0.25, cosTheta));
                const zBilDiff = pDepth - zSampleSide.z;
                const zBilTol = 0.0035 + 0.0014 * sideTanSlope;
                if (zBilDiff > zBilTol * 2.0 || zDiffNear > 0.020 + 0.0038 * sideTanSlope)
                    continue;
                wVis = (1 - smoothstep(zBilTol * 0.8, zBilTol * 2.0, zBilDiff)) *
                    (1 - 0.55 * smoothstep(0.009, 0.020 + 0.0038 * sideTanSlope, zDiffNear));
            }
            const zDiffWide = pDepth - sampleFloatBilinear(vp.zMinWide, ZBUF_RES, pu, pv);
            if (zDiffWide >= 0.12)
                continue;
            const wOcc = 1 - smoothstep(0.065, 0.12, zDiffWide);
            const internalCliff = sampleFloatNearest(vp.zMaxInternal, ZBUF_RES, pu, pv) - pDepth;
            if (internalCliff >= 0.145)
                continue;
            const wInternalRim = 1 - smoothstep(0.085, 0.145, internalCliff);
            const [puReg, pvPhoto] = mapMeshToPhoto(vp, pu, pv);
            const puPhoto = clamp(puReg + vp.uShiftByRow[clamp(Math.floor(pv * ZBUF_RES), 0, ZBUF_RES - 1)], 0.002, 0.998);
            const erodedA = sampleFloatBilinear(vp.erodedAlpha, PHOTO_RES, puPhoto, pvPhoto);
            if (erodedA <= 0.35)
                continue;
            const wAlpha = smoothstep(0.35, 0.92, erodedA);
            if (useBicubic && cosTheta > 0.58) {
                sampleRgbBicubic(vp.photoRgb, PHOTO_RES, puPhoto, pvPhoto, rgbTmp);
            }
            else {
                sampleRgbBilinear(vp.photoRgb, PHOTO_RES, puPhoto, pvPhoto, rgbTmp);
            }
            const sR = clamp(rgbTmp[0] * vp.gainR, 0, 255);
            const sG = clamp(rgbTmp[1] * vp.gainG, 0, 255);
            const sB = clamp(rgbTmp[2] * vp.gainB, 0, 255);
            sampleRgbBilinear(vp.photoLowRgb, PHOTO_RES, puPhoto, pvPhoto, lowTmp);
            const lR = clamp(lowTmp[0] * vp.gainR, 0, 255);
            const lG = clamp(lowTmp[1] * vp.gainG, 0, 255);
            const lB = clamp(lowTmp[2] * vp.gainB, 0, 255);
            const detR = sR - lR;
            const detG = sG - lG;
            const detB = sB - lB;
            const lumaLow = 0.299 * lR + 0.587 * lG + 0.114 * lB;
            const lumaBase = 0.299 * bR + 0.587 * bG + 0.114 * bB;
            const satBase = Math.max(bR, bG, bB) - Math.min(bR, bG, bB);
            // Raw voxel base sometimes bakes white background onto dark vehicle windows; trust photo 100% there.
            // Steep slopes (nose wings, cosTheta < 0.5) are excluded so white wash never overrides geometry.
            const whiteBaseWashout = smoothstep(204, 230, lumaBase) *
                (1 - smoothstep(12, 26, satBase)) *
                smoothstep(0.28, 0.62, cosTheta);
            const lumaDiff = Math.abs(lumaLow - lumaBase) / 255;
            const rgbDiff = (Math.abs(lR - bR) + Math.abs(lG - bG) + Math.abs(lB - bB)) / 765;
            const chromaDiff = Math.abs((lR - lB) - (bR - bB)) / 255;
            const baseMismatch = Math.max(lumaDiff, rgbDiff, 0.85 * chromaDiff);
            const lumaSharp = 0.299 * sR + 0.587 * sG + 0.114 * sB;
            const sharpDiff = Math.max(Math.abs(lumaSharp - lumaBase) / 255, (Math.abs(sR - bR) + Math.abs(sG - bG) + Math.abs(sB - bB)) / 765);
            const effMismatch = Math.max(baseMismatch, 0.82 * sharpDiff);
            const albedoTrust = Math.max(whiteBaseWashout, 1 - smoothstep(0.12, 0.26, effMismatch));
            if (albedoTrust <= 0.02)
                continue;
            const lowBlend = Math.max(whiteBaseWashout, 0.55 * albedoTrust);
            const detKeep = 0.85 * albedoTrust * albedoTrust;
            const effR = clamp(bR * (1 - lowBlend) + lR * lowBlend + detR * detKeep, 0, 255);
            const effG = clamp(bG * (1 - lowBlend) + lG * lowBlend + detG * detKeep, 0, 255);
            const effB = clamp(bB * (1 - lowBlend) + lB * lowBlend + detB * detKeep, 0, 255);
            let wConsensus = 1.0;
            if (fbTrust > 0.005) {
                const lumaSide = 0.299 * effR + 0.587 * effG + 0.114 * effB;
                const diffFB = Math.max(Math.abs(lumaSide - lumaFB), (Math.abs(effR - fbR) + Math.abs(effG - fbG) + Math.abs(effB - fbB)) / 3) / 255;
                wConsensus = 1 - fbTrust * smoothstep(0.16, 0.30, diffFB);
                if (wConsensus <= 0.01)
                    continue;
            }
            const ang = smoothstep(0.32, 0.80, cosTheta);
            const camBoost = 0.85;
            const w = ang * ang * ang * camBoost * wAlpha * wVis * wOcc * wInternalRim * wConsensus * wFrontSuppress;
            if (w <= 0.005)
                continue;
            pushProjectionCandidate(cosTheta, w, w / camBoost, effR, effG, effB);
        }
    }
    // View-dominance resolve (case #279): a view whose incidence cosine is far below the best view's
    // cosine is foreshortened and picks up the wrong content (hair / ear shadow / cheek shading smeared
    // across the surface -> dark hard-edged stripes at the front->side hand-off). Weight every candidate
    // by smoothstep(DOM_LO, DOM_HI, cos_i / cos_best) so the hand-off follows the true viewing angle
    // continuously instead of the old narrow front-ownership cut.
    if (candCount > 0) {
        let cosBest = 0;
        for (let ci = 0; ci < candCount; ci++)
            if (candCos[ci] > cosBest)
                cosBest = candCos[ci];
        // Geometric best cosine over ALL cameras (even ones that failed visibility/trust): when the
        // best-facing view is rejected, an oblique leftover view must not take over the whole texel
        // (ear / cheek dark crescents); it is held to 0.6 x the geometric optimum instead.
        let cosGeomBest = 0;
        for (let vi = 0; vi < views.length; vi++) {
            const gc = geometricViewCos(views[vi].camIndex, pmx, pmy, pmz, pnx, pny, pnz);
            if (gc > cosGeomBest)
                cosGeomBest = gc;
        }
        cosBest = Math.max(cosBest, TUNE_DOM_GEOM * cosGeomBest);
        for (let ci = 0; ci < candCount; ci++) {
            const dom = cosBest > 1e-6 ? smoothstep(TUNE_DOM_LO, TUNE_DOM_HI, candCos[ci] / cosBest) : 1;
            const wd = candW[ci] * dom;
            if (wd <= 0.0005)
                continue;
            wSum += wd;
            const wn = candNorm[ci] * dom;
            if (wn > wMax)
                wMax = wn;
            accR += wd * candR[ci];
            accG += wd * candG[ci];
            accB += wd * candB[ci];
        }
    }
    outProj[0] = wSum;
    outProj[1] = wMax;
    if (wSum > 0) {
        const invW = 1 / wSum;
        outProj[2] = accR * invW;
        outProj[3] = accG * invW;
        outProj[4] = accB * invW;
    }
    else {
        outProj[2] = bR;
        outProj[3] = bG;
        outProj[4] = bB;
    }
}
/**
 * Computes per-vertex 3D Laplacian color deltas (mvRgb - calibratedBaseRgb) welded across 3D UV seams
 * and diffused over 18 Jacobi iterations into grazing walls, nostril sides, chins, and deep folds.
 */
function computeHarmonizedVertexDeltas(views, pos, nrm, uv, idx, outRgba, texW, texH) {
    const nVerts = pos.length / 3;
    const vToGeom = new Int32Array(nVerts);
    const geomMap = new Map();
    let nGeom = 0;
    for (let v = 0; v < nVerts; v++) {
        const o = v * 3;
        const qx = Math.round(pos[o] * 32768);
        const qy = Math.round(pos[o + 1] * 32768);
        const qz = Math.round(pos[o + 2] * 32768);
        const key = `${qx},${qy},${qz}`;
        let g = geomMap.get(key);
        if (g === undefined) {
            g = nGeom++;
            geomMap.set(key, g);
        }
        vToGeom[v] = g;
    }
    const gSumR = new Float32Array(nGeom);
    const gSumG = new Float32Array(nGeom);
    const gSumB = new Float32Array(nGeom);
    const gCnt = new Uint16Array(nGeom);
    const rgbTmp = new Float64Array(3);
    const lowTmp = new Float64Array(3);
    const projOut = new Float64Array(5);
    for (let v = 0; v < nVerts; v++) {
        const o = v * 3;
        const mx = -pos[o], my = pos[o + 1], mz = -pos[o + 2];
        let nx = -nrm[o], ny = nrm[o + 1], nz = -nrm[o + 2];
        const nl = Math.hypot(nx, ny, nz) || 1;
        nx /= nl;
        ny /= nl;
        nz /= nl;
        const tu = clamp(Math.floor(uv[v * 2] * texW), 0, texW - 1);
        const tv = clamp(Math.floor(uv[v * 2 + 1] * texH), 0, texH - 1);
        const bOff = (tv * texW + tu) * 4;
        const bR = outRgba[bOff];
        const bG = outRgba[bOff + 1];
        const bB = outRgba[bOff + 2];
        evaluatePointProjection(views, mx, my, mz, nx, ny, nz, bR, bG, bB, false, rgbTmp, lowTmp, projOut);
        if (projOut[1] >= 0.65) {
            const g = vToGeom[v];
            gSumR[g] += clamp(projOut[2] - bR, -28, 28);
            gSumG[g] += clamp(projOut[3] - bG, -28, 28);
            gSumB[g] += clamp(projOut[4] - bB, -28, 28);
            gCnt[g]++;
        }
    }
    let gDR = new Float32Array(nGeom);
    let gDG = new Float32Array(nGeom);
    let gDB = new Float32Array(nGeom);
    const gPinned = new Uint8Array(nGeom);
    let gHasVal = new Uint8Array(nGeom);
    for (let g = 0; g < nGeom; g++) {
        if (gCnt[g] > 0) {
            const inv = 1 / gCnt[g];
            gDR[g] = gSumR[g] * inv;
            gDG[g] = gSumG[g] * inv;
            gDB[g] = gSumB[g] * inv;
            gPinned[g] = 1;
            gHasVal[g] = 1;
        }
    }
    const gIdx = new Int32Array(idx.length);
    for (let k = 0; k < idx.length; k++) {
        gIdx[k] = vToGeom[idx[k]];
    }
    const accR = new Float32Array(nGeom);
    const accG = new Float32Array(nGeom);
    const accB = new Float32Array(nGeom);
    const accC = new Uint32Array(nGeom);
    let nextDR = new Float32Array(nGeom);
    let nextDG = new Float32Array(nGeom);
    let nextDB = new Float32Array(nGeom);
    let nextHasVal = new Uint8Array(nGeom);
    for (let iter = 0; iter < 18; iter++) {
        accR.fill(0);
        accG.fill(0);
        accB.fill(0);
        accC.fill(0);
        for (let t = 0; t + 2 < gIdx.length; t += 3) {
            const a = gIdx[t];
            const b = gIdx[t + 1];
            const c = gIdx[t + 2];
            if (gHasVal[b]) {
                accR[a] += gDR[b];
                accG[a] += gDG[b];
                accB[a] += gDB[b];
                accC[a]++;
                accR[c] += gDR[b];
                accG[c] += gDG[b];
                accB[c] += gDB[b];
                accC[c]++;
            }
            if (gHasVal[c]) {
                accR[a] += gDR[c];
                accG[a] += gDG[c];
                accB[a] += gDB[c];
                accC[a]++;
                accR[b] += gDR[c];
                accG[b] += gDG[c];
                accB[b] += gDB[c];
                accC[b]++;
            }
            if (gHasVal[a]) {
                accR[b] += gDR[a];
                accG[b] += gDG[a];
                accB[b] += gDB[a];
                accC[b]++;
                accR[c] += gDR[a];
                accG[c] += gDG[a];
                accB[c] += gDB[a];
                accC[c]++;
            }
        }
        for (let g = 0; g < nGeom; g++) {
            if (gPinned[g]) {
                nextDR[g] = gDR[g];
                nextDG[g] = gDG[g];
                nextDB[g] = gDB[g];
                nextHasVal[g] = 1;
            }
            else if (accC[g] > 0) {
                const inv = 1 / accC[g];
                nextDR[g] = accR[g] * inv * 0.95;
                nextDG[g] = accG[g] * inv * 0.95;
                nextDB[g] = accB[g] * inv * 0.95;
                nextHasVal[g] = 1;
            }
            else {
                nextDR[g] = 0;
                nextDG[g] = 0;
                nextDB[g] = 0;
                nextHasVal[g] = 0;
            }
        }
        const tmpR = gDR;
        gDR = nextDR;
        nextDR = tmpR;
        const tmpG = gDG;
        gDG = nextDG;
        nextDG = tmpG;
        const tmpB = gDB;
        gDB = nextDB;
        nextDB = tmpB;
        const tmpH = gHasVal;
        gHasVal = nextHasVal;
        nextHasVal = tmpH;
    }
    const dR = new Float32Array(nVerts);
    const dG = new Float32Array(nVerts);
    const dB = new Float32Array(nVerts);
    for (let v = 0; v < nVerts; v++) {
        const g = vToGeom[v];
        dR[v] = gDR[g];
        dG[v] = gDG[g];
        dB[v] = gDB[g];
    }
    return { dR, dG, dB };
}
function dilateUvGutters(outRgba, uvMask, w, h) {
    let mask = uvMask;
    let nextMask = new Uint8Array(mask);
    for (let pass = 0; pass < 8; pass++) {
        let anyChanged = false;
        for (let y = 0; y < h; y++) {
            const row = y * w;
            for (let x = 0; x < w; x++) {
                const p = row + x;
                if (mask[p])
                    continue;
                let sr = 0, sg = 0, sb = 0, n = 0;
                if (x > 0 && mask[p - 1]) {
                    const o = (p - 1) * 4;
                    sr += outRgba[o];
                    sg += outRgba[o + 1];
                    sb += outRgba[o + 2];
                    n++;
                }
                if (x + 1 < w && mask[p + 1]) {
                    const o = (p + 1) * 4;
                    sr += outRgba[o];
                    sg += outRgba[o + 1];
                    sb += outRgba[o + 2];
                    n++;
                }
                if (y > 0 && mask[p - w]) {
                    const o = (p - w) * 4;
                    sr += outRgba[o];
                    sg += outRgba[o + 1];
                    sb += outRgba[o + 2];
                    n++;
                }
                if (y + 1 < h && mask[p + w]) {
                    const o = (p + w) * 4;
                    sr += outRgba[o];
                    sg += outRgba[o + 1];
                    sb += outRgba[o + 2];
                    n++;
                }
                if (n > 0) {
                    const o = p * 4;
                    outRgba[o] = Math.round(sr / n);
                    outRgba[o + 1] = Math.round(sg / n);
                    outRgba[o + 2] = Math.round(sb / n);
                    outRgba[o + 3] = 255;
                    nextMask[p] = 1;
                    anyChanged = true;
                }
            }
        }
        if (!anyChanged)
            break;
        mask = nextMask;
        if (pass < 7)
            nextMask = new Uint8Array(mask);
    }
}
/**
 * 3D Mesh Silhouette & GPU Base-Texture Auto-Sync Guard (fix for #234).
 *
 * The GPU worker (`handler.py`'s `_SHARED_DINO`) can swap `views[1] <-> views[3]` during 3D
 * reconstruction, which would project the 90°/270° side photos onto the wrong sides. This helper
 * rasterizes a fast 128x128 projected mesh silhouette AND a visible camera-facing RGB buffer
 * (z-buffered, colored from the GPU-baked `baseRgba` texture) for camIdx 1 and 3, then compares
 * the real side-view PNGs against the mesh As-Is vs Swapped using silhouette IoU and foreground
 * RGB L1 error. If the swapped assignment clearly matches the 3D mesh better, `view1 <-> view3`
 * are swapped so downstream projection always uses the correct sides.
 */
async function syncSideViewsTo3DMesh(viewPngBuffers, pos, idx, nrm, uv, baseRgba, texW, texH) {
    try {
        const S = 128;
        const R = CANONICAL_RADIUS;
        // 1) Rasterize the projected mesh silhouette + camera-facing RGB buffer for one camera.
        const rasterize = (camIdx) => {
            const meshMask = new Uint8Array(S * S);
            const meshRgb = new Uint8Array(S * S * 3);
            const zBuf = new Float32Array(S * S).fill(Infinity);
            for (let t = 0; t + 2 < idx.length; t += 3) {
                const i0 = idx[t], i1 = idx[t + 1], i2 = idx[t + 2];
                // Canonical transform: mx = -px, my = py, mz = -pz; project with the exact canonical math.
                const tri = [i0, i1, i2];
                const ppu = [0, 0, 0], ppv = [0, 0, 0], pDep = [0, 0, 0];
                let ok = true;
                for (let k = 0; k < 3; k++) {
                    const vi = tri[k] * 3;
                    const mx = -pos[vi], my = pos[vi + 1], mz = -pos[vi + 2];
                    const cx = mapToCamX(camIdx, mx, my, mz);
                    const cz = mapToCamZ(camIdx, mx, my, mz);
                    const depth = R - cz; // pDepth = R - cz
                    if (depth <= 0.05) {
                        ok = false;
                        break;
                    }
                    pDep[k] = depth;
                    ppu[k] = (0.5 + cx / (2 * depth * TAN_HALF)) * S;
                    ppv[k] = (0.5 - my / (2 * depth * TAN_HALF)) * S;
                }
                if (!ok)
                    continue;
                // Back-face culling via the canonical camera-space normal at the triangle centroid.
                let anx = 0, any = 0, anz = 0;
                for (let k = 0; k < 3; k++) {
                    const ni = tri[k] * 3;
                    anx += nrm[ni];
                    any += nrm[ni + 1];
                    anz += nrm[ni + 2];
                }
                const nLen = Math.hypot(anx, any, anz) || 1;
                anx /= nLen;
                any /= nLen;
                anz /= nLen;
                // Convert from original GLB space to canonical space: (mx, my, mz) = (-px, py, -pz).
                anx = -anx;
                anz = -anz;
                const cmx = -(pos[i0 * 3] + pos[i1 * 3] + pos[i2 * 3]) / 3;
                const cmy = (pos[i0 * 3 + 1] + pos[i1 * 3 + 1] + pos[i2 * 3 + 1]) / 3;
                const cmz = -(pos[i0 * 3 + 2] + pos[i1 * 3 + 2] + pos[i2 * 3 + 2]) / 3;
                const ccx = mapToCamX(camIdx, cmx, cmy, cmz);
                const ccz = mapToCamZ(camIdx, cmx, cmy, cmz);
                const cnx = mapToCamX(camIdx, anx, any, anz);
                const cnz = mapToCamZ(camIdx, anx, any, anz);
                const cDepth = R - ccz;
                if (-ccx * cnx - cmy * any + cDepth * cnz <= 0)
                    continue; // back-facing
                // Triangle bounding box on the 128x128 grid; skip triangles fully outside [0, S).
                const minX = Math.max(0, Math.floor(Math.min(ppu[0], ppu[1], ppu[2])));
                const maxX = Math.min(S - 1, Math.ceil(Math.max(ppu[0], ppu[1], ppu[2])));
                const minY = Math.max(0, Math.floor(Math.min(ppv[0], ppv[1], ppv[2])));
                const maxY = Math.min(S - 1, Math.ceil(Math.max(ppv[0], ppv[1], ppv[2])));
                if (minX > maxX || minY > maxY)
                    continue;
                // Barycentric rasterization of the bounding box.
                const x0 = ppu[0], y0 = ppv[0];
                const e1x = ppu[1] - x0, e1y = ppv[1] - y0;
                const e2x = ppu[2] - x0, e2y = ppv[2] - y0;
                const det = e1x * e2y - e2x * e1y;
                if (Math.abs(det) < 1e-9)
                    continue;
                const invDet = 1 / det;
                for (let py = minY; py <= maxY; py++) {
                    const fy = py + 0.5;
                    for (let pxx = minX; pxx <= maxX; pxx++) {
                        const fx = pxx + 0.5;
                        const dx = fx - x0, dy = fy - y0;
                        const w1 = (dx * e2y - e2x * dy) * invDet;
                        const w2 = (e1x * dy - dx * e1y) * invDet;
                        const w0 = 1 - w1 - w2;
                        if (w0 < 0 || w1 < 0 || w2 < 0)
                            continue;
                        const p = py * S + pxx;
                        meshMask[p] = 1;
                        const depth = w0 * pDep[0] + w1 * pDep[1] + w2 * pDep[2];
                        if (depth >= zBuf[p])
                            continue; // occluded by a nearer triangle
                        zBuf[p] = depth;
                        // Sample the GPU-baked base texture color via barycentric-interpolated UV.
                        let u = w0 * uv[i0 * 2] + w1 * uv[i1 * 2] + w2 * uv[i2 * 2];
                        let v = w0 * uv[i0 * 2 + 1] + w1 * uv[i1 * 2 + 1] + w2 * uv[i2 * 2 + 1];
                        u = clamp(u, 0, 1);
                        v = clamp(v, 0, 1);
                        const tx = Math.min(texW - 1, Math.floor(u * texW));
                        const ty = Math.min(texH - 1, Math.floor(v * texH));
                        const to = (ty * texW + tx) * 4;
                        const po = p * 3;
                        meshRgb[po] = baseRgba[to];
                        meshRgb[po + 1] = baseRgba[to + 1];
                        meshRgb[po + 2] = baseRgba[to + 2];
                    }
                }
            }
            return { mask: meshMask, rgb: meshRgb };
        };
        const mesh1 = rasterize(1);
        const mesh3 = rasterize(3);
        // 2) Resize side views to 128x128 raw RGBA and build binary foreground masks + RGB arrays.
        const loadSideView = async (buf) => {
            const raw = await (0, sharp_1.default)(buf)
                .resize(S, S, { fit: 'fill' })
                .ensureAlpha()
                .raw()
                .toBuffer();
            const mask = new Uint8Array(S * S);
            const rgb = new Uint8Array(S * S * 3);
            // Count transparent pixels to decide whether the alpha channel is meaningful.
            let clearCount = 0;
            for (let p = 0; p < S * S; p++) {
                if (raw[p * 4 + 3] < 128)
                    clearCount++;
            }
            const hasAlpha = clearCount > 100;
            for (let p = 0; p < S * S; p++) {
                const o = p * 4;
                const r = raw[o], g = raw[o + 1], b = raw[o + 2], a = raw[o + 3];
                const isFg = hasAlpha ? a >= 128 : Math.min(r, g, b) < 244;
                if (isFg) {
                    mask[p] = 1;
                    rgb[p * 3] = r;
                    rgb[p * 3 + 1] = g;
                    rgb[p * 3 + 2] = b;
                }
            }
            return { mask, rgb };
        };
        const img1 = await loadSideView(viewPngBuffers[1]);
        const img3 = await loadSideView(viewPngBuffers[3]);
        const iou = (a, b) => {
            let inter = 0, union = 0;
            for (let p = 0; p < a.length; p++) {
                if (a[p] || b[p])
                    union++;
                if (a[p] && b[p])
                    inter++;
            }
            return union > 0 ? inter / union : 0;
        };
        // Mean RGB L1 difference (0..255 scale) over overlapping foreground pixels.
        const rgbErr = (meshRgb, imgRgb, meshMask, imgMask) => {
            let sum = 0, count = 0;
            for (let p = 0; p < S * S; p++) {
                if (!meshMask[p] || !imgMask[p])
                    continue;
                const q = p * 3;
                sum +=
                    Math.abs(meshRgb[q] - imgRgb[q]) +
                        Math.abs(meshRgb[q + 1] - imgRgb[q + 1]) +
                        Math.abs(meshRgb[q + 2] - imgRgb[q + 2]);
                count++;
            }
            return count > 0 ? sum / (3 * count) : 0;
        };
        // 3) Compare As-Is (view1 -> cam1, view3 -> cam3) vs Swapped (view3 -> cam1, view1 -> cam3).
        const iouAsIs = 0.5 * (iou(mesh1.mask, img1.mask) + iou(mesh3.mask, img3.mask));
        const iouSwap = 0.5 * (iou(mesh1.mask, img3.mask) + iou(mesh3.mask, img1.mask));
        const rgbErrAsIs = 0.5 * (rgbErr(mesh1.rgb, img1.rgb, mesh1.mask, img1.mask) +
            rgbErr(mesh3.rgb, img3.rgb, mesh3.mask, img3.mask));
        const rgbErrSwap = 0.5 * (rgbErr(mesh1.rgb, img3.rgb, mesh1.mask, img3.mask) +
            rgbErr(mesh3.rgb, img1.rgb, mesh3.mask, img1.mask));
        const shouldSwap = iouSwap > iouAsIs + 0.045 ||
            (iouSwap >= iouAsIs - 0.015 && rgbErrAsIs > 14 && rgbErrSwap < rgbErrAsIs * 0.82);
        if (shouldSwap) {
            console.warn('[mv-tex-4k] Auto-synced swapped 90°/270° side views to 3D mesh', {
                iouAsIs, iouSwap, rgbErrAsIs, rgbErrSwap,
            });
            return [viewPngBuffers[0], viewPngBuffers[3], viewPngBuffers[2], viewPngBuffers[1]];
        }
        return viewPngBuffers;
    }
    catch (err) {
        console.warn('[mv-tex-4k] syncSideViewsTo3DMesh failed; keeping side views as-is', err);
        return viewPngBuffers;
    }
}
/**
 * Enhances a Pixal3D 4-view GLB's 4K `baseColorTexture` by projecting sharp 2048x2048 RGB details
 * from all canonical turnaround views (`0°`, `90°`, `180°`, `270°`) using two-scale Z-buffer occlusion,
 * exact canonical camera projection, and 3D Laplacian mesh-graph color harmonization.
 */
// Front->side hand-off tuning, case #279 (dark hard-edged cheek/ear stripes at the front->side seam).
// Side suppression now starts late (front cos 0.50..0.90) and the continuous view-dominance weight
// (cos_i / cos_best) does the hand-off; env overrides are for local A/B experiments only.
const TUNE_SUPP_LO = Number(process.env.MV_TEX_SUPP_LO || 0.50);
const TUNE_SUPP_HI = Number(process.env.MV_TEX_SUPP_HI || 0.90);
const TUNE_FRONT_BOOST = Number(process.env.MV_TEX_FRONT_BOOST || 2.4);
const TUNE_DOM_GEOM = Number(process.env.MV_TEX_DOM_GEOM || 0.9);
const TUNE_DOM_LO = Number(process.env.MV_TEX_DOM_LO || 0.75);
const TUNE_DOM_HI = Number(process.env.MV_TEX_DOM_HI || 0.95);
const DEBUG_COVERAGE = process.env.MV_TEX_DEBUG_COVERAGE === '1';
async function enhanceGlbWithMultiview4K(glbBuffer, viewPngBuffers) {
    if (!viewPngBuffers || viewPngBuffers.length < 2) {
        return glbBuffer;
    }
    const t0 = Date.now();
    const parsed = parseGlbV2(glbBuffer);
    if (!parsed)
        return glbBuffer;
    const { gltf, bin } = parsed;
    const prim = gltf.meshes?.[0]?.primitives?.[0];
    if (!prim || prim.attributes?.POSITION === undefined || prim.attributes?.TEXCOORD_0 === undefined) {
        return glbBuffer;
    }
    const pbr = gltf.materials?.[0]?.pbrMetallicRoughness;
    const texIdx = pbr?.baseColorTexture?.index;
    if (typeof texIdx !== 'number')
        return glbBuffer;
    const texDef = gltf.textures?.[texIdx];
    const imgIdx = typeof texDef?.extensions?.EXT_texture_webp?.source === 'number'
        ? texDef.extensions.EXT_texture_webp.source
        : texDef?.source;
    if (typeof imgIdx !== 'number')
        return glbBuffer;
    const imgDef = gltf.images?.[imgIdx];
    if (!imgDef || typeof imgDef.bufferView !== 'number')
        return glbBuffer;
    const texBv = gltf.bufferViews[imgDef.bufferView];
    if (!texBv)
        return glbBuffer;
    const rawTexBytes = bin.subarray(texBv.byteOffset || 0, (texBv.byteOffset || 0) + texBv.byteLength);
    const baseTex = await (0, sharp_1.default)(rawTexBytes, { failOn: 'none' })
        .ensureAlpha()
        .raw()
        .toBuffer({ resolveWithObject: true });
    const texW = baseTex.info.width;
    const texH = baseTex.info.height;
    const baseRgba = new Uint8Array(baseTex.data);
    const pos = decodeVecAccessor(gltf, bin, prim.attributes.POSITION, 3);
    const uv = decodeVecAccessor(gltf, bin, prim.attributes.TEXCOORD_0, 2);
    let idx;
    if (prim.indices !== undefined) {
        idx = decodeIndexAccessor(gltf, bin, prim.indices);
    }
    else {
        const vCount = pos.length / 3;
        idx = new Uint32Array(vCount);
        for (let i = 0; i < vCount; i++)
            idx[i] = i;
    }
    const nrm = prim.attributes?.NORMAL !== undefined
        ? decodeVecAccessor(gltf, bin, prim.attributes.NORMAL, 3)
        : computeCanonicalNormals(pos, idx);
    // 3D Mesh Silhouette & GPU Base-Texture Auto-Sync Guard (#234): if the GPU worker's
    // `_SHARED_DINO` swapped views[1] <-> views[3] during reconstruction, re-sync the side
    // views to the 3D mesh BEFORE any projection so they can never land on the wrong sides.
    if (viewPngBuffers.length === 4) {
        viewPngBuffers = await syncSideViewsTo3DMesh(viewPngBuffers, pos, idx, nrm, uv, baseRgba, texW, texH);
    }
    const camIndices = viewPngBuffers.length === 2
        ? [0, 2]
        : viewPngBuffers.length === 3
            ? [0, 1, 3]
            : [0, 1, 2, 3];
    const views = await Promise.all(camIndices.map((camIdx, i) => prepareViewData(viewPngBuffers[i], camIdx, pos, nrm, idx, uv, baseRgba, texW, texH)));
    // Debug-only (local diagnostics): MV_TEX_DEBUG_CAMS="0,1" keeps only these camera slots.
    const debugCams = (process.env.MV_TEX_DEBUG_CAMS || '').trim();
    if (debugCams) {
        const keep = new Set(debugCams.split(',').map((s) => Number(s.trim())));
        for (let i = views.length - 1; i >= 0; i--) {
            if (!keep.has(views[i].camIndex))
                views.splice(i, 1);
        }
    }
    const [baseGainR, baseGainG, baseGainB] = calibrateColorGains(views, pos, nrm, uv, baseRgba, texW, texH);
    const texTotal = texW * texH;
    const outRgba = new Uint8Array(texTotal * 4);
    for (let p = 0; p < texTotal; p++) {
        const o = p * 4;
        outRgba[o] = clamp(Math.round(baseRgba[o] * baseGainR), 0, 255);
        outRgba[o + 1] = clamp(Math.round(baseRgba[o + 1] * baseGainG), 0, 255);
        outRgba[o + 2] = clamp(Math.round(baseRgba[o + 2] * baseGainB), 0, 255);
        outRgba[o + 3] = 255;
    }
    const { dR, dG, dB } = computeHarmonizedVertexDeltas(views, pos, nrm, uv, idx, outRgba, texW, texH);
    const uvMask = new Uint8Array(texTotal);
    const rgbTmp = new Float64Array(3);
    const lowTmp = new Float64Array(3);
    const projOut = new Float64Array(5);
    let enhancedTexels = 0;
    for (let t = 0; t + 2 < idx.length; t += 3) {
        const i0 = idx[t];
        const i1 = idx[t + 1];
        const i2 = idx[t + 2];
        const x0 = uv[i0 * 2] * texW;
        const y0 = uv[i0 * 2 + 1] * texH;
        const x1 = uv[i1 * 2] * texW;
        const y1 = uv[i1 * 2 + 1] * texH;
        const x2 = uv[i2 * 2] * texW;
        const y2 = uv[i2 * 2 + 1] * texH;
        const area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        if (Math.abs(area) < 1e-6)
            continue;
        const invArea = 1 / area;
        const minPx = Math.max(0, Math.floor(Math.min(x0, x1, x2)));
        const maxPx = Math.min(texW - 1, Math.ceil(Math.max(x0, x1, x2)));
        const minPy = Math.max(0, Math.floor(Math.min(y0, y1, y2)));
        const maxPy = Math.min(texH - 1, Math.ceil(Math.max(y0, y1, y2)));
        const o0 = i0 * 3, o1 = i1 * 3, o2 = i2 * 3;
        const mx0 = -pos[o0], my0 = pos[o0 + 1], mz0 = -pos[o0 + 2];
        const mx1 = -pos[o1], my1 = pos[o1 + 1], mz1 = -pos[o1 + 2];
        const mx2 = -pos[o2], my2 = pos[o2 + 1], mz2 = -pos[o2 + 2];
        const nx0 = -nrm[o0], ny0 = nrm[o0 + 1], nz0 = -nrm[o0 + 2];
        const nx1 = -nrm[o1], ny1 = nrm[o1 + 1], nz1 = -nrm[o1 + 2];
        const nx2 = -nrm[o2], ny2 = nrm[o2 + 1], nz2 = -nrm[o2 + 2];
        const dr0 = dR[i0], dr1 = dR[i1], dr2 = dR[i2];
        const dg0 = dG[i0], dg1 = dG[i1], dg2 = dG[i2];
        const db0 = dB[i0], db1 = dB[i1], db2 = dB[i2];
        for (let py = minPy; py <= maxPy; py++) {
            const sy = py + 0.5;
            const row = py * texW;
            for (let px = minPx; px <= maxPx; px++) {
                const sx = px + 0.5;
                const w0 = ((x1 - sx) * (y2 - sy) - (y1 - sy) * (x2 - sx)) * invArea;
                const w1 = ((x2 - sx) * (y0 - sy) - (y2 - sy) * (x0 - sx)) * invArea;
                const w2 = 1 - w0 - w1;
                if (w0 < 0 || w1 < 0 || w2 < 0)
                    continue;
                const pIdx = row + px;
                if (uvMask[pIdx])
                    continue;
                uvMask[pIdx] = 1;
                const pmx = w0 * mx0 + w1 * mx1 + w2 * mx2;
                const pmy = w0 * my0 + w1 * my1 + w2 * my2;
                const pmz = w0 * mz0 + w1 * mz1 + w2 * mz2;
                let pnx = w0 * nx0 + w1 * nx1 + w2 * nx2;
                let pny = w0 * ny0 + w1 * ny1 + w2 * ny2;
                let pnz = w0 * nz0 + w1 * nz1 + w2 * nz2;
                const nLen = Math.hypot(pnx, pny, pnz) || 1;
                pnx /= nLen;
                pny /= nLen;
                pnz /= nLen;
                const baseOff = pIdx * 4;
                const bR = outRgba[baseOff];
                const bG = outRgba[baseOff + 1];
                const bB = outRgba[baseOff + 2];
                const hR = clamp(bR + (w0 * dr0 + w1 * dr1 + w2 * dr2), 0, 255);
                const hG = clamp(bG + (w0 * dg0 + w1 * dg1 + w2 * dg2), 0, 255);
                const hB = clamp(bB + (w0 * db0 + w1 * db1 + w2 * db2), 0, 255);
                evaluatePointProjection(views, pmx, pmy, pmz, pnx, pny, pnz, hR, hG, hB, true, rgbTmp, lowTmp, projOut);
                if (DEBUG_COVERAGE) {
                    // Local diagnostics only: R = total projection weight, G = strongest single-view weight, B = base luma.
                    outRgba[baseOff] = clamp(Math.round(projOut[0] * 120), 0, 255);
                    outRgba[baseOff + 1] = clamp(Math.round(projOut[1] * 255), 0, 255);
                    outRgba[baseOff + 2] = clamp(Math.round(0.299 * hR + 0.587 * hG + 0.114 * hB) >> 1, 0, 255);
                    continue;
                }
                if (projOut[0] > 0.01) {
                    const blend = Math.min(0.975, smoothstep(0.015, 0.40, Math.min(1, projOut[1])) * 0.975);
                    outRgba[baseOff] = clamp(Math.round(hR * (1 - blend) + projOut[2] * blend), 0, 255);
                    outRgba[baseOff + 1] = clamp(Math.round(hG * (1 - blend) + projOut[3] * blend), 0, 255);
                    outRgba[baseOff + 2] = clamp(Math.round(hB * (1 - blend) + projOut[4] * blend), 0, 255);
                    enhancedTexels++;
                }
                else {
                    outRgba[baseOff] = Math.round(hR);
                    outRgba[baseOff + 1] = Math.round(hG);
                    outRgba[baseOff + 2] = Math.round(hB);
                }
            }
        }
    }
    dilateUvGutters(outRgba, uvMask, texW, texH);
    const relief = applyHighContrast3DRelief(gltf, bin, pos, idx, nrm, uv, views);
    const srcBin = bin;
    const newWebp = await (0, sharp_1.default)(Buffer.from(outRgba.buffer, outRgba.byteOffset, outRgba.byteLength), {
        raw: { width: texW, height: texH, channels: 4 },
    })
        .webp({ quality: 91, effort: 2, smartSubsample: false })
        .toBuffer();
    imgDef.mimeType = 'image/webp';
    const targetBvIdx = imgDef.bufferView;
    const orderedBvIndices = gltf.bufferViews
        .map((bv, i) => ({ i, off: bv.byteOffset || 0 }))
        .sort((a, b) => a.off - b.off);
    const parts = [];
    let cursor = 0;
    for (const { i } of orderedBvIndices) {
        const bv = gltf.bufferViews[i];
        const pad = (4 - (cursor % 4)) % 4;
        if (pad > 0) {
            parts.push(Buffer.alloc(pad));
            cursor += pad;
        }
        const slice = i === targetBvIdx
            ? newWebp
            : srcBin.subarray(bv.byteOffset || 0, (bv.byteOffset || 0) + bv.byteLength);
        bv.byteOffset = cursor;
        bv.byteLength = slice.length;
        parts.push(slice);
        cursor += slice.length;
    }
    // Clean GLB buffer packing when vertex/index counts increase: append 4 fresh 4-byte-aligned
    // bufferViews (posBuf, nrmBuf, uvBuf, idxBuf) at the end and repoint the accessors, leaving
    // all untouched bufferViews (like newWebp or materials) intact -- zero chance of collision.
    if (relief) {
        const appendBv = (data, accIdx) => {
            const pad = (4 - (cursor % 4)) % 4;
            if (pad > 0) {
                parts.push(Buffer.alloc(pad));
                cursor += pad;
            }
            const bvIdx = gltf.bufferViews.length;
            gltf.bufferViews.push({ buffer: 0, byteOffset: cursor, byteLength: data.length });
            parts.push(data);
            cursor += data.length;
            const acc = gltf.accessors[accIdx];
            acc.bufferView = bvIdx;
            acc.byteOffset = 0;
            acc.byteStride = undefined;
        };
        let pMinX = Infinity, pMinY = Infinity, pMinZ = Infinity;
        let pMaxX = -Infinity, pMaxY = -Infinity, pMaxZ = -Infinity;
        for (let i = 0; i < relief.pos.length; i += 3) {
            if (relief.pos[i] < pMinX)
                pMinX = relief.pos[i];
            if (relief.pos[i] > pMaxX)
                pMaxX = relief.pos[i];
            if (relief.pos[i + 1] < pMinY)
                pMinY = relief.pos[i + 1];
            if (relief.pos[i + 1] > pMaxY)
                pMaxY = relief.pos[i + 1];
            if (relief.pos[i + 2] < pMinZ)
                pMinZ = relief.pos[i + 2];
            if (relief.pos[i + 2] > pMaxZ)
                pMaxZ = relief.pos[i + 2];
        }
        const posAccNew = gltf.accessors[prim0(gltf).attributes.POSITION];
        posAccNew.componentType = 5126;
        posAccNew.count = relief.pos.length / 3;
        posAccNew.min = [pMinX, pMinY, pMinZ];
        posAccNew.max = [pMaxX, pMaxY, pMaxZ];
        appendBv(Buffer.from(relief.pos.buffer, relief.pos.byteOffset, relief.pos.byteLength), prim0(gltf).attributes.POSITION);
        if (prim0(gltf).attributes.NORMAL !== undefined) {
            const nrmAccNew = gltf.accessors[prim0(gltf).attributes.NORMAL];
            nrmAccNew.componentType = 5126;
            nrmAccNew.count = relief.nrm.length / 3;
            appendBv(Buffer.from(relief.nrm.buffer, relief.nrm.byteOffset, relief.nrm.byteLength), prim0(gltf).attributes.NORMAL);
        }
        const uvAccNew = gltf.accessors[prim0(gltf).attributes.TEXCOORD_0];
        uvAccNew.componentType = 5126;
        uvAccNew.count = relief.uv.length / 2;
        appendBv(Buffer.from(relief.uv.buffer, relief.uv.byteOffset, relief.uv.byteLength), prim0(gltf).attributes.TEXCOORD_0);
        const idxAccNew = gltf.accessors[prim0(gltf).indices];
        idxAccNew.componentType = 5125;
        idxAccNew.count = relief.idx.length;
        appendBv(Buffer.from(relief.idx.buffer, relief.idx.byteOffset, relief.idx.byteLength), prim0(gltf).indices);
    }
    const newBin = Buffer.concat(parts);
    gltf.buffers = gltf.buffers || [{}];
    if (gltf.buffers[0])
        gltf.buffers[0].byteLength = newBin.length;
    const elapsedMs = Date.now() - t0;
    console.log(`[mv-tex-4k] Enhanced ${texW}x${texH} UV across ${views.length} views (${enhancedTexels} texels, ${Math.round(newWebp.length / 1024)} KB WebP) in ${elapsedMs}ms`);
    return buildGlbV2(gltf, newBin);
}


/***/ }),

/***/ 760:
/***/ ((module) => {

module.exports = require("node:path");

/***/ }),

/***/ 950:
/***/ (function(__unused_webpack_module, exports, __webpack_require__) {


var __importDefault = (this && this.__importDefault) || function (mod) {
    return (mod && mod.__esModule) ? mod : { "default": mod };
};
Object.defineProperty(exports, "__esModule", ({ value: true }));
exports.isCompressedGlb = isCompressedGlb;
exports.compressGlbBuffer = compressGlbBuffer;
exports.stripTexturesFromGlbBuffer = stripTexturesFromGlbBuffer;
exports.decodeGlbForMeshServer = decodeGlbForMeshServer;
/**
 * GLB compression / decompression layer (Meshopt + WebP + Quantization).
 *
 * - compressGlbBuffer: dedup + prune + WebP textures + quantization + meshopt
 *   compression. Fail-safe: returns the original buffer on any error or if the
 *   result is not smaller.
 * - decodeGlbForMeshServer: reverses meshopt compression + dequantization so
 *   the legacy synchronous GLB parser (plain float32 accessors) can read it.
 */
const core_1 = __webpack_require__(98);
const extensions_1 = __webpack_require__(231);
const functions_1 = __webpack_require__(714);
const meshoptimizer_1 = __webpack_require__(328);
const sharp_1 = __importDefault(__webpack_require__(288));
const GLB_MAGIC = 0x46546c67; // 'glTF'
/** Fast check: does this GLB already use meshopt compression or quantization? */
function isCompressedGlb(buf) {
    if (buf.length < 20)
        return false;
    if (buf.readUInt32LE(0) !== GLB_MAGIC)
        return false;
    const jsonLen = buf.readUInt32LE(12);
    const jsonType = buf.readUInt32LE(16);
    if (jsonType !== 0x4e4f534a || 20 + jsonLen > buf.length)
        return false;
    try {
        const json = JSON.parse(buf.subarray(20, 20 + jsonLen).toString('utf8').replace(/\0+$/, ''));
        const used = json.extensionsUsed || [];
        const required = json.extensionsRequired || [];
        return (used.includes('EXT_meshopt_compression') ||
            required.includes('EXT_meshopt_compression') ||
            used.includes('KHR_mesh_quantization') ||
            required.includes('KHR_mesh_quantization'));
    }
    catch {
        return false;
    }
}
/** Quick check: is the buffer already meshopt-compressed (skip re-compression)? */
function hasMeshoptExtension(buf) {
    if (buf.length < 20)
        return false;
    if (buf.readUInt32LE(0) !== GLB_MAGIC)
        return false;
    const jsonLen = buf.readUInt32LE(12);
    const jsonType = buf.readUInt32LE(16);
    if (jsonType !== 0x4e4f534a || 20 + jsonLen > buf.length)
        return false;
    try {
        const json = JSON.parse(buf.subarray(20, 20 + jsonLen).toString('utf8').replace(/\0+$/, ''));
        const used = json.extensionsUsed || [];
        const required = json.extensionsRequired || [];
        return (used.includes('EXT_meshopt_compression') ||
            required.includes('EXT_meshopt_compression'));
    }
    catch {
        return false;
    }
}
/**
 * Compress a GLB buffer: dedup, prune, WebP textures, quantization and
 * meshopt compression. Fail-safe — on error or if the result is not smaller,
 * the original buffer is returned.
 */
async function compressGlbBuffer(rawGlb, opts) {
    // Already meshopt-compressed — don't re-compress.
    if (hasMeshoptExtension(rawGlb))
        return rawGlb;
    try {
        await meshoptimizer_1.MeshoptEncoder.ready;
        await meshoptimizer_1.MeshoptDecoder.ready;
        const io = new core_1.NodeIO()
            .registerExtensions(extensions_1.ALL_EXTENSIONS)
            .registerDependencies({
            'meshopt.decoder': meshoptimizer_1.MeshoptDecoder,
            'meshopt.encoder': meshoptimizer_1.MeshoptEncoder,
        });
        const doc = await io.readBinary(new Uint8Array(rawGlb));
        await doc.transform((0, functions_1.dedup)(), (0, functions_1.prune)(), (0, functions_1.textureCompress)({
            encoder: sharp_1.default,
            targetFormat: 'webp',
            quality: opts?.webpQuality ?? 82,
            resize: [opts?.maxTextureSize ?? 2048, opts?.maxTextureSize ?? 2048],
        }), (0, functions_1.quantize)({
            quantizePosition: 14,
            quantizeNormal: 10,
            quantizeTexcoord: 12,
            quantizeColor: 8,
        }), (0, functions_1.meshopt)({
            encoder: meshoptimizer_1.MeshoptEncoder,
            level: 'medium',
        }));
        const out = Buffer.from(await io.writeBinary(doc));
        if (out.length >= rawGlb.length) {
            console.warn(`[glb-compress] compressed size ${out.length} >= original ${rawGlb.length}, keeping original`);
            return rawGlb;
        }
        return out;
    }
    catch (err) {
        console.warn('[glb-compress] compression failed, keeping original:', err);
        return rawGlb;
    }
}
/**
 * Strips all textures and UV maps from a GLB buffer, leaving clean matte-clay
 * geometry (used when a legacy cloud fallback worker returns a textured GLB for
 * an untextured `clay` / Без раскраски order).
 */
async function stripTexturesFromGlbBuffer(glbBuf) {
    try {
        await meshoptimizer_1.MeshoptEncoder.ready;
        await meshoptimizer_1.MeshoptDecoder.ready;
        const io = new core_1.NodeIO()
            .registerExtensions(extensions_1.ALL_EXTENSIONS)
            .registerDependencies({
            'meshopt.decoder': meshoptimizer_1.MeshoptDecoder,
            'meshopt.encoder': meshoptimizer_1.MeshoptEncoder,
        });
        const doc = await io.readBinary(new Uint8Array(glbBuf));
        if (doc.getRoot().listTextures().length === 0) {
            return glbBuf;
        }
        for (const mat of doc.getRoot().listMaterials()) {
            mat
                .setBaseColorTexture(null)
                .setMetallicRoughnessTexture(null)
                .setNormalTexture(null)
                .setOcclusionTexture(null)
                .setEmissiveTexture(null)
                .setBaseColorFactor([0.82, 0.84, 0.86, 1])
                .setMetallicFactor(0.05)
                .setRoughnessFactor(0.55);
        }
        for (const mesh of doc.getRoot().listMeshes()) {
            for (const prim of mesh.listPrimitives()) {
                for (const sem of prim.listSemantics()) {
                    if (sem.startsWith('TEXCOORD_') || sem.startsWith('COLOR_')) {
                        prim.setAttribute(sem, null);
                    }
                }
            }
        }
        await doc.transform((0, functions_1.dedup)(), (0, functions_1.prune)(), (0, functions_1.quantize)({
            quantizePosition: 14,
            quantizeNormal: 10,
        }), (0, functions_1.meshopt)({
            encoder: meshoptimizer_1.MeshoptEncoder,
            level: 'medium',
        }));
        return Buffer.from(await io.writeBinary(doc));
    }
    catch (err) {
        console.warn('[glb-compress] stripTexturesFromGlbBuffer failed, keeping original:', err);
        return glbBuf;
    }
}
/**
 * Decode a GLB for the legacy synchronous mesh parser: removes
 * EXT_meshopt_compression and dequantizes all attributes back to float32.
 * Zero overhead for non-compressed buffers.
 */
async function decodeGlbForMeshServer(glbBuf) {
    if (!isCompressedGlb(glbBuf))
        return glbBuf;
    await meshoptimizer_1.MeshoptDecoder.ready;
    await meshoptimizer_1.MeshoptEncoder.ready;
    const io = new core_1.NodeIO()
        .registerExtensions(extensions_1.ALL_EXTENSIONS)
        .registerDependencies({
        'meshopt.decoder': meshoptimizer_1.MeshoptDecoder,
        'meshopt.encoder': meshoptimizer_1.MeshoptEncoder,
    });
    const doc = await io.readBinary(new Uint8Array(glbBuf));
    // Drop meshopt extension so accessors are written as plain bufferViews.
    doc
        .getRoot()
        .listExtensionsUsed()
        .filter((e) => e.extensionName === 'EXT_meshopt_compression')
        .forEach((e) => e.dispose());
    await doc.transform((0, functions_1.dequantize)());
    return Buffer.from(await io.writeBinary(doc));
}


/***/ })

/******/ 	});
/************************************************************************/
/******/ 	// The module cache
/******/ 	var __webpack_module_cache__ = {};
/******/ 	
/******/ 	// The require function
/******/ 	function __webpack_require__(moduleId) {
/******/ 		// Check if module is in cache
/******/ 		var cachedModule = __webpack_module_cache__[moduleId];
/******/ 		if (cachedModule !== undefined) {
/******/ 			return cachedModule.exports;
/******/ 		}
/******/ 		// Create a new module (and put it into the cache)
/******/ 		var module = __webpack_module_cache__[moduleId] = {
/******/ 			// no module.id needed
/******/ 			// no module.loaded needed
/******/ 			exports: {}
/******/ 		};
/******/ 	
/******/ 		// Execute the module function
/******/ 		__webpack_modules__[moduleId].call(module.exports, module, module.exports, __webpack_require__);
/******/ 	
/******/ 		// Return the exports of the module
/******/ 		return module.exports;
/******/ 	}
/******/ 	
/************************************************************************/
/******/ 	
/******/ 	// startup
/******/ 	// Load entry module and return exports
/******/ 	// This entry module is referenced by other modules so it can't be inlined
/******/ 	var __webpack_exports__ = __webpack_require__(718);
/******/ 	module.exports = __webpack_exports__;
/******/ 	
/******/ })()
;