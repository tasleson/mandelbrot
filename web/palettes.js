// Shared color palettes for both CPU (Canvas2D) and GPU (WebGL2/WebGPU)

export const PALETTES = [
  { id: 0, name: 'Ultra Fractal', a: [0.5, 0.5, 0.5], b: [0.5, 0.5, 0.5], c: [1.0, 1.0, 1.0], d: [0.00, 0.10, 0.20] },
  { id: 1, name: 'Electric Neon', a: [0.5, 0.5, 0.5], b: [0.5, 0.5, 0.5], c: [1.0, 1.0, 1.0], d: [0.30, 0.20, 0.20] },
  { id: 2, name: 'Inferno Fire',  a: [0.5, 0.35, 0.2], b: [0.5, 0.45, 0.3], c: [1.0, 1.0, 0.8], d: [0.00, 0.15, 0.35] },
  { id: 3, name: 'Deep Ocean',    a: [0.2, 0.45, 0.6], b: [0.3, 0.45, 0.4], c: [1.0, 1.0, 1.0], d: [0.55, 0.45, 0.35] },
  { id: 4, name: 'Psychedelic',   a: [0.5, 0.5, 0.5], b: [0.5, 0.5, 0.5], c: [2.0, 1.0, 1.0], d: [0.50, 0.20, 0.25] },
  { id: 5, name: 'Monochrome',    a: [0.5, 0.5, 0.5], b: [0.5, 0.5, 0.5], c: [1.0, 1.0, 1.0], d: [0.00, 0.00, 0.00] },
];

export function buildPaletteLUT(paletteId, size = 2048) {
  const p = PALETTES[paletteId] || PALETTES[0];
  const lut = new Uint8ClampedArray(size * 4);
  const tau = Math.PI * 2;
  for (let i = 0; i < size; i++) {
    const t = i / size;
    const r = p.a[0] + p.b[0] * Math.cos(tau * (p.c[0] * t + p.d[0]));
    const g = p.a[1] + p.b[1] * Math.cos(tau * (p.c[1] * t + p.d[1]));
    const b = p.a[2] + p.b[2] * Math.cos(tau * (p.c[2] * t + p.d[2]));
    lut[i * 4 + 0] = Math.max(0, Math.min(255, Math.round(r * 255)));
    lut[i * 4 + 1] = Math.max(0, Math.min(255, Math.round(g * 255)));
    lut[i * 4 + 2] = Math.max(0, Math.min(255, Math.round(b * 255)));
    lut[i * 4 + 3] = 255;
  }
  return lut;
}
