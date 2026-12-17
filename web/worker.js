let wasm = null;
let outPtr = 0;
let outCapBytes = 0;
let refPtr = 0;
let refCapBytes = 0;

function ensureOut(bytes) {
  if (bytes > outCapBytes) {
    if (outPtr) wasm.dealloc(outPtr, outCapBytes);
    outCapBytes = Math.max(bytes, 64 * 64 * 4);
    outPtr = wasm.alloc(outCapBytes);
  }
  return outPtr;
}

function ensureRef(bytes) {
  if (bytes > refCapBytes) {
    if (refPtr) wasm.dealloc(refPtr, refCapBytes);
    refCapBytes = bytes;
    refPtr = wasm.alloc(refCapBytes);
  }
  return refPtr;
}

function renderOneTile(job, tileX, tileY, tileW, tileH) {
  const bytes = tileW * tileH * 4;
  const ptr = ensureOut(bytes);

  if (job.kernel === 'direct') {
    wasm.render_tile_direct(
      ptr, tileX, tileY, tileW, tileH,
      job.imgW, job.imgH,
      job.centerRe, job.centerIm, job.pixelStep,
      job.maxIter
    );
  } else if (job.kernel === 'perturb_f64') {
    wasm.render_tile_perturb_f64(
      ptr, tileX, tileY, tileW, tileH,
      job.imgW, job.imgH,
      job.pixelStep, job.maxIter
    );
  } else {
    wasm.render_tile_perturb_fe(
      ptr, tileX, tileY, tileW, tileH,
      job.imgW, job.imgH,
      job.stepM, job.stepE, job.maxIter
    );
  }

  return new Float32Array(wasm.memory.buffer, ptr, tileW * tileH);
}

self.onmessage = async (e) => {
  const msg = e.data;

  if (msg.type === 'init') {
    const inst = await WebAssembly.instantiate(msg.wasmModule, {});
    wasm = inst.exports;
    self.postMessage({ type: 'ready', simd: wasm.has_simd128() === 1 });
    return;
  }

  if (msg.type === 'set_ref') {
    const { kind, buffer, lenPairs } = msg;
    const src = new Uint8Array(buffer);
    const ptr = ensureRef(src.byteLength);
    new Uint8Array(wasm.memory.buffer, ptr, src.byteLength).set(src);
    if (kind === 'f64') {
      wasm.set_ref_f64(ptr, lenPairs);
    } else {
      wasm.set_ref_fe(ptr, lenPairs);
    }
    self.postMessage({ type: 'ref_ack', jobId: msg.jobId });
    return;
  }

  if (msg.type === 'render_sab') {
    const { job, tiles, ctrlSab, outSab } = msg;
    const ctrl = new Int32Array(ctrlSab);
    const sharedOut = new Float32Array(outSab);
    const totalTiles = tiles.length / 4;

    while (true) {
      // Check cancellation
      if (Atomics.load(ctrl, 2) !== job.jobId) break;
      const idx = Atomics.add(ctrl, 0, 1);
      if (idx >= totalTiles) break;

      const base = idx * 4;
      const tx = tiles[base];
      const ty = tiles[base + 1];
      const tw = tiles[base + 2];
      const th = tiles[base + 3];

      const tileData = renderOneTile(job, tx, ty, tw, th);
      for (let row = 0; row < th; row++) {
        const dstOff = (ty + row) * job.imgW + tx;
        const srcOff = row * tw;
        sharedOut.set(tileData.subarray(srcOff, srcOff + tw), dstOff);
      }
      Atomics.add(ctrl, 1, 1);
    }
    self.postMessage({ type: 'sab_done', jobId: job.jobId });
    return;
  }

  if (msg.type === 'render_tile') {
    const { job, tx, ty, tw, th } = msg;
    const tileData = renderOneTile(job, tx, ty, tw, th);
    const copy = new Float32Array(tileData);
    self.postMessage({ type: 'tile_done', jobId: job.jobId, tx, ty, tw, th, data: copy }, [copy.buffer]);
  }
};
