<img width="1612" height="873" alt="Screenshot From 2026-12-17 00-10-42" src="https://github.com/user-attachments/assets/c3e8117a-5425-46df-9a68-d66133978282" />


TL;DR see it in action [here](https://asleson.org/public/games/mandelbrot/)

A high-performance, infinite-zoom Mandelbrot set viewer powered by **Rust/WebAssembly (SIMD128)**, **multi-core Web Workers**, and **WebGPU / WebGL2**.

## Prerequisites

- [Rust](https://www.rust-lang.org/tools/install) (`cargo` and `rustup`)
- The `wasm32-unknown-unknown` target:
  ```bash
  rustup target add wasm32-unknown-unknown
  ```
- Python 3 (optional, for the local development server)

## Building

Build the optimized WebAssembly binary:

```bash
cargo build --target wasm32-unknown-unknown --release
```

This outputs the compiled module to:

```text
target/wasm32-unknown-unknown/release/mandelbrot_wasm.wasm
```

> **Note:** [`.cargo/config.toml`](.cargo/config.toml) enables `simd128` (`-C target-feature=+simd128`) for `wasm32-unknown-unknown` automatically.

## Running Locally

Start the included local server (defaults to port `8080`):

```bash
python3 serve.py
```

Or specify a custom port:

```bash
python3 serve.py 3000
```

Then open <http://127.0.0.1:8080> in your browser. `serve.py` serves static files from [`web/`](web/), maps `/mandelbrot_wasm.wasm` to the release build output, and sets `Cross-Origin-Opener-Policy` / `Cross-Origin-Embedder-Policy` headers so `SharedArrayBuffer` is enabled.

The **Share** button copies a link whose `#` fragment encodes the current view (center, zoom, iterations, palette, color density and mode), so anyone opening it sees the same thing. No server support is needed.

The HUD shows the crate version, git commit (`-dirty` if uncommitted changes) and build time in small text at the bottom; `SOURCE_DATE_EPOCH` is honored for reproducible timestamps.

## Publishing to a Website

This project is a static site (HTML, CSS, ES modules, and a `.wasm` binary) and can be hosted on any static web host.

### 1. Prepare a `dist/` directory

Because `serve.py` serves `web/` and `mandelbrot_wasm.wasm` from separate locations, copy both into a single output directory before deploying:

```bash
cargo build --target wasm32-unknown-unknown --release
mkdir -p dist
cp -r web/* dist/
cp target/wasm32-unknown-unknown/release/mandelbrot_wasm.wasm dist/
```

### 2. Subpath hosting note

[`web/app.js`](web/app.js) fetches the WebAssembly binary from `/mandelbrot_wasm.wasm` (the site root).

- If you are hosting at a domain root (e.g., `https://example.com/` or `https://<user>.github.io/`), no changes are needed.
- If you are hosting under a subpath (e.g., `https://<user>.github.io/mandelbrot/`), change `/mandelbrot_wasm.wasm` to `./mandelbrot_wasm.wasm` in `web/app.js` before copying to `dist/`.

### 3. Deploy to a host

- **Cloudflare Pages / Netlify / Vercel:**
  - **Build command:**
    ```bash
    cargo build --target wasm32-unknown-unknown --release && mkdir -p dist && cp -r web/* dist/ && cp target/wasm32-unknown-unknown/release/mandelbrot_wasm.wasm dist/
    ```
  - **Output / publish directory:** `dist`

- **GitHub Pages:**
  Push the contents of `dist/` to your `gh-pages` branch (or configure a GitHub Actions workflow to install `wasm32-unknown-unknown`, run the build commands above, and deploy `dist/` with `actions/deploy-pages`).

- **Self-hosted (Nginx / Caddy / Apache):**
  Serve `dist/` as your document root and ensure `.wasm` files are served with the `application/wasm` MIME type.

### 4. Optional: Enable `SharedArrayBuffer` (COOP/COEP)

The app works without special headers by falling back to `postMessage` between workers, but enabling `SharedArrayBuffer` reduces worker data-transfer overhead. To enable it, configure your host to send these headers on your pages:

```text
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

For example, on **Netlify** or **Cloudflare Pages**, you can add a `dist/_headers` file:

```text
/*
  Cross-Origin-Opener-Policy: same-origin
  Cross-Origin-Embedder-Policy: require-corp
```
