let wasm = null;
// Rust owns the tile output and reference-orbit buffers. Typed-array views are
// built from wasm.memory.buffer right after the call that returns the pointer
// and are never cached: any wasm call may grow memory and detach the buffer.

function renderOneTile(job, tileX, tileY, tileW, tileH) {
  let ptr;
  if (job.kernel === 'direct') {
    ptr = wasm.render_tile_direct(
      tileX, tileY, tileW, tileH,
      job.imgW, job.imgH,
      job.centerRe, job.centerIm, job.pixelStep,
      job.maxIter
    );
  } else if (job.kernel === 'perturb_f64') {
    ptr = wasm.render_tile_perturb_f64(
      tileX, tileY, tileW, tileH,
      job.imgW, job.imgH,
      job.pixelStep, job.maxIter
    );
  } else {
    ptr = wasm.render_tile_perturb_fe(
      tileX, tileY, tileW, tileH,
      job.imgW, job.imgH,
      job.stepM, job.stepE, job.maxIter
    );
  }
  if (ptr === 0) throw new Error(`tile ${tileW}x${tileH} rejected by wasm`);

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
    const ptr = kind === 'f64' ? wasm.ref_reserve_f64(lenPairs) : wasm.ref_reserve_fe(lenPairs);
    new Uint8Array(wasm.memory.buffer, ptr, src.byteLength).set(src);
    self.postMessage({ type: 'ref_ack', jobId: msg.jobId });
    return;
  }

  if (msg.type === 'render_sab') {
    const { job, tiles, ctrlSab, outSab } = msg;
    const ctrl = new Int32Array(ctrlSab);
    const sharedOut = new Float32Array(outSab);
    const totalTiles = tiles.length / 4;

    // Always report done, even if a tile throws, so the main thread never waits forever.
    try {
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
    } finally {
      self.postMessage({ type: 'sab_done', jobId: job.jobId });
    }
    return;
  }

  if (msg.type === 'render_tile') {
    const { job, tx, ty, tw, th } = msg;
    const tileData = renderOneTile(job, tx, ty, tw, th);
    const copy = new Float32Array(tileData);
    self.postMessage({ type: 'tile_done', jobId: job.jobId, tx, ty, tw, th, data: copy }, [copy.buffer]);
  }
};
