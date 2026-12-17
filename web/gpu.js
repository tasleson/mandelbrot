import { PALETTES } from './palettes.js';

export const COLOR_MODE_LINEAR = 0;
export const COLOR_MODE_LOG = 1;
// Log mode: t = fract(log2(smooth + 1) * palScale * this + palOffset).
// With the default palScale of 0.02 this is one palette cycle per doubling.
export const LOG_SCALE_PER_PAL_SCALE = 50;
// Constant bound for the GLSL iteration loops, which exit early at u_maxIter.
// Must be at least the iteration slider's max (20000 in index.html). Keep it
// well below 65535: Mesa radeonsi (via ANGLE, Chromium on Wayland) miscompiles
// loops with bounds that large, so no pixel ever escapes and the view is black.
const GL_LOOP_BOUND = 20000;

const VERTEX_SHADER_GL = `#version 300 es
in vec2 a_pos;
void main() {
    gl_Position = vec4(a_pos, 0.0, 1.0);
}
`;

const FRAGMENT_SHADER_GL = `#version 300 es
precision highp float;

uniform vec2 u_res;
uniform vec2 u_centerHi;
uniform vec2 u_centerLo;
uniform float u_pixelStep;
uniform int u_maxIter;
uniform int u_mode; // 0 = df64 direct, 1 = f32 perturbation
uniform int u_refLen;
uniform sampler2D u_refTex;

uniform vec3 u_palA;
uniform vec3 u_palB;
uniform vec3 u_palC;
uniform vec3 u_palD;
uniform float u_palScale;
uniform float u_palOffset;
uniform int u_colorMode; // 0 = linear, 1 = log

out vec4 outColor;

// Emulated double-float (df64) arithmetic
vec2 twoSum(float a, float b) {
    float s = a + b;
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    return vec2(s, e);
}

vec2 dfAdd(vec2 a, vec2 b) {
    vec2 s = twoSum(a.x, b.x);
    vec2 t = twoSum(a.y, b.y);
    s.y += t.x;
    s = twoSum(s.x, s.y);
    s.y += t.y;
    return twoSum(s.x, s.y);
}

vec2 dfSub(vec2 a, vec2 b) {
    return dfAdd(a, vec2(-b.x, -b.y));
}

vec2 twoProd(float a, float b) {
    float p = a * b;
    float ca = 4097.0 * a;
    float aHi = ca - (ca - a);
    float aLo = a - aHi;
    float cb = 4097.0 * b;
    float bHi = cb - (cb - b);
    float bLo = b - bHi;
    float err = ((aHi * bHi - p) + aHi * bLo + aLo * bHi) + aLo * bLo;
    return vec2(p, err);
}

vec2 dfMul(vec2 a, vec2 b) {
    vec2 p = twoProd(a.x, b.x);
    p.y += a.x * b.y + a.y * b.x;
    return twoSum(p.x, p.y);
}

vec3 colorFromSmooth(float smoothIter) {
    if (smoothIter < 0.0) {
        return vec3(0.0, 0.0, 0.0);
    }
    float x = u_colorMode == ${COLOR_MODE_LOG}
        ? log2(smoothIter + 1.0) * u_palScale * ${LOG_SCALE_PER_PAL_SCALE.toFixed(1)}
        : smoothIter * u_palScale;
    float t = fract(x + u_palOffset);
    float tau = 6.28318530718;
    return clamp(u_palA + u_palB * cos(tau * (u_palC * t + u_palD)), 0.0, 1.0);
}

void main() {
    float px = gl_FragCoord.x - 0.5;
    float py = (u_res.y - gl_FragCoord.y) - 0.5;
    float dx = px - u_res.x * 0.5;
    float dy = py - u_res.y * 0.5;

    float smoothVal = -1.0;

    if (u_mode == 0) {
        vec2 cr = dfAdd(vec2(u_centerHi.x, u_centerLo.x), twoProd(dx, u_pixelStep));
        vec2 ci = dfAdd(vec2(u_centerHi.y, u_centerLo.y), twoProd(dy, u_pixelStep));

        // Cardioid / bulb check in f32
        float x = cr.x;
        float y = ci.x;
        float y2 = y * y;
        float xp1 = x + 1.0;
        float xm = x - 0.25;
        float q = xm * xm + y2;
        if (xp1 * xp1 + y2 < 0.0625 || q * (q + xm) < 0.25 * y2) {
            outColor = vec4(0.0, 0.0, 0.0, 1.0);
            return;
        }

        vec2 zr = vec2(0.0);
        vec2 zi = vec2(0.0);
        for (int i = 0; i < ${GL_LOOP_BOUND}; i++) {
            if (i >= u_maxIter) break;
            vec2 zr2 = dfMul(zr, zr);
            vec2 zi2 = dfMul(zi, zi);
            float mag2 = zr2.x + zi2.x;
            if (mag2 > 256.0) {
                float log_zn = log2(mag2) * 0.5;
                smoothVal = max(0.0, float(i) + 1.0 - log2(log_zn));
                break;
            }
            vec2 zri = dfMul(zr, zi);
            zi = dfAdd(dfMul(vec2(2.0, 0.0), zri), ci);
            zr = dfAdd(dfSub(zr2, zi2), cr);
        }
    } else {
        // Rescaled f32 Perturbation with Zhuoran Rebasing
        float s = u_pixelStep;
        float dcr = dx;
        float dci = dy;
        float dr = 0.0;
        float di = 0.0;
        int m = 0;

        for (int i = 0; i < ${GL_LOOP_BOUND}; i++) {
            if (i >= u_maxIter) break;
            vec2 Z = texelFetch(u_refTex, ivec2(m & 1023, m >> 10), 0).xy;
            float sdr = s * dr;
            float sdi = s * di;
            float fullR = Z.x + sdr;
            float fullI = Z.y + sdi;
            float z2 = fullR * fullR + fullI * fullI;
            if (z2 > 256.0) {
                float log_zn = log2(z2) * 0.5;
                smoothVal = max(0.0, float(i) + 1.0 - log2(log_zn));
                break;
            }
            float d2 = sdr * sdr + sdi * sdi;
            if ((i > 0 && z2 < d2) || (m + 1 >= u_refLen)) {
                dr = fullR / s;
                di = fullI / s;
                sdr = fullR;
                sdi = fullI;
                m = 0;
                Z = texelFetch(u_refTex, ivec2(0, 0), 0).xy;
            }
            float newDr = (2.0 * Z.x + sdr) * dr - (2.0 * Z.y + sdi) * di + dcr;
            float newDi = 2.0 * (Z.x * di + Z.y * dr + sdr * di) + dci;
            dr = newDr;
            di = newDi;
            m++;
        }
    }

    outColor = vec4(colorFromSmooth(smoothVal), 1.0);
}
`;

const WGSL_SHADER = `
struct Uniforms {
    res: vec2<f32>,
    centerHi: vec2<f32>,
    centerLo: vec2<f32>,
    pixelStep: f32,
    maxIter: u32,
    mode: u32,
    refLen: u32,
    palA: vec4<f32>,
    palB: vec4<f32>,
    palC: vec4<f32>,
    palD: vec4<f32>,
    palScale: f32,
    palOffset: f32,
    colorMode: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> refOrbit: array<vec2<f32>>;

fn twoSum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    return vec2<f32>(s, e);
}

fn dfAdd(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    var s = twoSum(a.x, b.x);
    let t = twoSum(a.y, b.y);
    s.y += t.x;
    s = twoSum(s.x, s.y);
    s.y += t.y;
    return twoSum(s.x, s.y);
}

fn dfSub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return dfAdd(a, vec2<f32>(-b.x, -b.y));
}

fn twoProd(a: f32, b: f32) -> vec2<f32> {
    let p = a * b;
    let ca = 4097.0 * a;
    let aHi = ca - (ca - a);
    let aLo = a - aHi;
    let cb = 4097.0 * b;
    let bHi = cb - (cb - b);
    let bLo = b - bHi;
    let err = ((aHi * bHi - p) + aHi * bLo + aLo * bHi) + aLo * bLo;
    return vec2<f32>(p, err);
}

fn dfMul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    var p = twoProd(a.x, b.x);
    p.y += a.x * b.y + a.y * b.x;
    return twoSum(p.x, p.y);
}

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0)
    );
    return vec4<f32>(pos[idx], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) fragCoord: vec4<f32>) -> @location(0) vec4<f32> {
    let px = fragCoord.x - 0.5;
    let py = fragCoord.y - 0.5;
    let dx = px - u.res.x * 0.5;
    let dy = py - u.res.y * 0.5;

    var smoothVal: f32 = -1.0;

    if (u.mode == 0u) {
        let cr = dfAdd(vec2<f32>(u.centerHi.x, u.centerLo.x), twoProd(dx, u.pixelStep));
        let ci = dfAdd(vec2<f32>(u.centerHi.y, u.centerLo.y), twoProd(dy, u.pixelStep));

        let x = cr.x;
        let y = ci.x;
        let y2 = y * y;
        let xp1 = x + 1.0;
        let xm = x - 0.25;
        let q = xm * xm + y2;
        if (xp1 * xp1 + y2 < 0.0625 || q * (q + xm) < 0.25 * y2) {
            return vec4<f32>(0.0, 0.0, 0.0, 1.0);
        }

        var zr = vec2<f32>(0.0);
        var zi = vec2<f32>(0.0);
        for (var i: u32 = 0u; i < u.maxIter; i++) {
            let zr2 = dfMul(zr, zr);
            let zi2 = dfMul(zi, zi);
            let mag2 = zr2.x + zi2.x;
            if (mag2 > 256.0) {
                let log_zn = log2(mag2) * 0.5;
                smoothVal = max(0.0, f32(i) + 1.0 - log2(log_zn));
                break;
            }
            let zri = dfMul(zr, zi);
            zi = dfAdd(dfMul(vec2<f32>(2.0, 0.0), zri), ci);
            zr = dfAdd(dfSub(zr2, zi2), cr);
        }
    } else {
        let s = u.pixelStep;
        let dcr = dx;
        let dci = dy;
        var dr: f32 = 0.0;
        var di: f32 = 0.0;
        var m: u32 = 0u;

        for (var i: u32 = 0u; i < u.maxIter; i++) {
            var Z = refOrbit[m];
            var sdr = s * dr;
            var sdi = s * di;
            let fullR = Z.x + sdr;
            let fullI = Z.y + sdi;
            let z2 = fullR * fullR + fullI * fullI;
            if (z2 > 256.0) {
                let log_zn = log2(z2) * 0.5;
                smoothVal = max(0.0, f32(i) + 1.0 - log2(log_zn));
                break;
            }
            let d2 = sdr * sdr + sdi * sdi;
            if ((i > 0u && z2 < d2) || (m + 1u >= u.refLen)) {
                dr = fullR / s;
                di = fullI / s;
                sdr = fullR;
                sdi = fullI;
                m = 0u;
                Z = refOrbit[0];
            }
            let newDr = (2.0 * Z.x + sdr) * dr - (2.0 * Z.y + sdi) * di + dcr;
            let newDi = 2.0 * (Z.x * di + Z.y * dr + sdr * di) + dci;
            dr = newDr;
            di = newDi;
            m++;
        }
    }

    if (smoothVal < 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    var x = smoothVal * u.palScale;
    if (u.colorMode == ${COLOR_MODE_LOG}u) {
        x = log2(smoothVal + 1.0) * u.palScale * ${LOG_SCALE_PER_PAL_SCALE.toFixed(1)};
    }
    let t = fract(x + u.palOffset);
    let tau = 6.28318530718;
    let col = clamp(u.palA.xyz + u.palB.xyz * cos(tau * (u.palC.xyz * t + u.palD.xyz)), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(col, 1.0);
}
`;

export function splitF64(val) {
  const hi = Math.fround(val);
  const lo = Math.fround(val - hi);
  return [hi, lo];
}

export class GPURenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.backend = 'none'; // 'webgpu' | 'webgl2' | 'none'
    this.gl = null;
    this.device = null;
    this.context = null;
  }

  async init() {
    // Try WebGPU first
    if (navigator.gpu) {
      try {
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        if (adapter) {
          const device = await adapter.requestDevice();
          const context = this.canvas.getContext('webgpu');
          if (context) {
            const format = navigator.gpu.getPreferredCanvasFormat();
            context.configure({ device, format, alphaMode: 'opaque' });
            const module = device.createShaderModule({ code: WGSL_SHADER });
            const pipeline = device.createRenderPipeline({
              layout: 'auto',
              vertex: { module, entryPoint: 'vs_main' },
              fragment: { module, entryPoint: 'fs_main', targets: [{ format }] },
              primitive: { topology: 'triangle-list' },
            });
            const uniformBuffer = device.createBuffer({
              size: 128,
              usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            });
            const refBuffer = device.createBuffer({
              size: 8 * 1024,
              usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            });
            this.device = device;
            this.context = context;
            this.pipeline = pipeline;
            this.uniformBuffer = uniformBuffer;
            this.refBuffer = refBuffer;
            this.refBufferCapacity = 1024;
            this.bindGroup = this._createWebGPUBindGroup();
            this.backend = 'webgpu';
            return 'webgpu';
          }
        }
      } catch (e) {
        console.warn('WebGPU init failed, falling back to WebGL2:', e);
      }
    }

    // Fallback to WebGL2
    const gl = this.canvas.getContext('webgl2', { preserveDrawingBuffer: true, antialias: false });
    if (gl) {
      this.gl = gl;
      this._initWebGL2();
      this.backend = 'webgl2';
      return 'webgl2';
    }

    return 'none';
  }

  _createWebGPUBindGroup() {
    return this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.refBuffer } },
      ],
    });
  }

  _initWebGL2() {
    const gl = this.gl;
    const vs = this._compileGL(gl.VERTEX_SHADER, VERTEX_SHADER_GL);
    const fs = this._compileGL(gl.FRAGMENT_SHADER, FRAGMENT_SHADER_GL);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error('WebGL2 link error: ' + gl.getProgramInfoLog(prog));
    }
    this.glProg = prog;

    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, 'a_pos');
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    this.glVao = vao;

    this.refTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.refTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    // 1x1 dummy
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG32F, 1, 1, 0, gl.RG, gl.FLOAT, new Float32Array([0, 0]));
  }

  _compileGL(type, src) {
    const gl = this.gl;
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      throw new Error('GL shader error: ' + gl.getShaderInfoLog(s));
    }
    return s;
  }

  render({ width, height, centerReF64, centerImF64, pixelStep, maxIter, mode, refF32, refLen, paletteId, palScale, palOffset, colorMode }) {
    const pal = PALETTES[paletteId] || PALETTES[0];
    const [reHi, reLo] = splitF64(centerReF64);
    const [imHi, imLo] = splitF64(centerImF64);

    if (this.backend === 'webgpu') {
      if (mode === 1 && refLen > 0) {
        if (refLen > this.refBufferCapacity) {
          this.refBuffer.destroy();
          this.refBufferCapacity = Math.max(refLen, this.refBufferCapacity * 2);
          this.refBuffer = this.device.createBuffer({
            size: this.refBufferCapacity * 8,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
          });
          this.bindGroup = this._createWebGPUBindGroup();
        }
        this.device.queue.writeBuffer(this.refBuffer, 0, refF32, 0, refLen * 2);
      }

      const buf = new ArrayBuffer(128);
      const f32 = new Float32Array(buf);
      const u32 = new Uint32Array(buf);
      f32[0] = width; f32[1] = height;
      f32[2] = reHi;  f32[3] = imHi;
      f32[4] = reLo;  f32[5] = imLo;
      f32[6] = pixelStep;
      u32[7] = maxIter;
      u32[8] = mode;
      u32[9] = refLen;
      // padding 10, 11 -> align vec4 at index 12 (byte 48)
      f32[12] = pal.a[0]; f32[13] = pal.a[1]; f32[14] = pal.a[2]; f32[15] = 0;
      f32[16] = pal.b[0]; f32[17] = pal.b[1]; f32[18] = pal.b[2]; f32[19] = 0;
      f32[20] = pal.c[0]; f32[21] = pal.c[1]; f32[22] = pal.c[2]; f32[23] = 0;
      f32[24] = pal.d[0]; f32[25] = pal.d[1]; f32[26] = pal.d[2]; f32[27] = 0;
      f32[28] = palScale;
      f32[29] = palOffset;
      u32[30] = colorMode;
      this.device.queue.writeBuffer(this.uniformBuffer, 0, buf);

      const encoder = this.device.createCommandEncoder();
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: this.context.getCurrentTexture().createView(),
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
      });
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, this.bindGroup);
      pass.draw(3);
      pass.end();
      this.device.queue.submit([encoder.finish()]);
      return;
    }

    if (this.backend === 'webgl2') {
      const gl = this.gl;
      gl.viewport(0, 0, width, height);
      gl.useProgram(this.glProg);
      gl.bindVertexArray(this.glVao);

      if (mode === 1 && refLen > 0) {
        const texW = 1024;
        const texH = Math.ceil(refLen / texW);
        const padded = new Float32Array(texW * texH * 2);
        padded.set(refF32.subarray(0, refLen * 2));
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.refTex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG32F, texW, texH, 0, gl.RG, gl.FLOAT, padded);
        gl.uniform1i(gl.getUniformLocation(this.glProg, 'u_refTex'), 0);
      }

      gl.uniform2f(gl.getUniformLocation(this.glProg, 'u_res'), width, height);
      gl.uniform2f(gl.getUniformLocation(this.glProg, 'u_centerHi'), reHi, imHi);
      gl.uniform2f(gl.getUniformLocation(this.glProg, 'u_centerLo'), reLo, imLo);
      gl.uniform1f(gl.getUniformLocation(this.glProg, 'u_pixelStep'), pixelStep);
      gl.uniform1i(gl.getUniformLocation(this.glProg, 'u_maxIter'), maxIter);
      gl.uniform1i(gl.getUniformLocation(this.glProg, 'u_mode'), mode);
      gl.uniform1i(gl.getUniformLocation(this.glProg, 'u_refLen'), refLen);

      gl.uniform3fv(gl.getUniformLocation(this.glProg, 'u_palA'), pal.a);
      gl.uniform3fv(gl.getUniformLocation(this.glProg, 'u_palB'), pal.b);
      gl.uniform3fv(gl.getUniformLocation(this.glProg, 'u_palC'), pal.c);
      gl.uniform3fv(gl.getUniformLocation(this.glProg, 'u_palD'), pal.d);
      gl.uniform1f(gl.getUniformLocation(this.glProg, 'u_palScale'), palScale);
      gl.uniform1f(gl.getUniformLocation(this.glProg, 'u_palOffset'), palOffset);
      gl.uniform1i(gl.getUniformLocation(this.glProg, 'u_colorMode'), colorMode);

      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }
  }
}
