/**
 * In-browser AdaIN inference with ONNX Runtime Web.
 *
 * Mirrors the server pipeline in ``adain.inference``: images are downscaled so the longest
 * side is at most ``maxSide`` with both sides divisible by 8, fed to the exported model as
 * ``(1, 3, H, W)`` float32 tensors in ``[0, 1]``, and the output is clamped back to 8-bit RGB.
 * Colour preservation keeps the stylised luma and takes Cb/Cr from the content image
 * (full-range BT.601, as Pillow's ``YCbCr`` mode).
 */

export const SIZE_MULTIPLE = 8;

/** Target size for an image of ``width`` x ``height`` (same rule as ``fit_within``). */
export function fitSize(width, height, maxSide) {
  const scale = Math.min(1, maxSide / Math.max(width, height));
  const fit = (side) => Math.max(SIZE_MULTIPLE, Math.floor(Math.round(side * scale) / SIZE_MULTIPLE) * SIZE_MULTIPLE);
  return { width: fit(width), height: fit(height) };
}

/** Draw ``source`` at ``width`` x ``height`` and return its RGBA pixels. */
export function rasterize(source, width, height) {
  const canvas = new OffscreenCanvas(width, height);
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.imageSmoothingEnabled = true;
  context.imageSmoothingQuality = "high";
  context.drawImage(source, 0, 0, width, height);
  return context.getImageData(0, 0, width, height);
}

/** RGBA ``ImageData`` to a ``(1, 3, H, W)`` float32 planar array in ``[0, 1]``. */
export function toPlanar(imageData) {
  const { data, width, height } = imageData;
  const plane = width * height;
  const out = new Float32Array(3 * plane);
  for (let i = 0, p = 0; p < plane; i += 4, p += 1) {
    out[p] = data[i] / 255;
    out[plane + p] = data[i + 1] / 255;
    out[2 * plane + p] = data[i + 2] / 255;
  }
  return out;
}

/** ``(1, 3, H, W)`` float32 planar array to RGBA bytes, clamped and rounded. */
export function fromPlanar(planar, width, height) {
  const plane = width * height;
  const out = new Uint8ClampedArray(4 * plane);
  for (let i = 0, p = 0; p < plane; i += 4, p += 1) {
    out[i] = Math.round(Math.min(1, Math.max(0, planar[p])) * 255);
    out[i + 1] = Math.round(Math.min(1, Math.max(0, planar[plane + p])) * 255);
    out[i + 2] = Math.round(Math.min(1, Math.max(0, planar[2 * plane + p])) * 255);
    out[i + 3] = 255;
  }
  return out;
}

/** Replace the chroma of ``stylized`` with that of ``content`` (same size, RGBA, in place). */
export function preserveColor(stylized, content) {
  for (let i = 0; i < stylized.length; i += 4) {
    const y = 0.299 * stylized[i] + 0.587 * stylized[i + 1] + 0.114 * stylized[i + 2];
    const r = content[i], g = content[i + 1], b = content[i + 2];
    const cb = -0.168736 * r - 0.331264 * g + 0.5 * b;
    const cr = 0.5 * r - 0.418688 * g - 0.081312 * b;
    stylized[i] = y + 1.402 * cr;
    stylized[i + 1] = y - 0.344136 * cb - 0.714136 * cr;
    stylized[i + 2] = y + 1.772 * cb;
  }
  return stylized;
}

/** Fetch ``url`` as an ``ArrayBuffer``, reporting progress in ``[0, 1]`` when the size is known. */
export async function fetchWithProgress(url, onProgress) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`could not download the model (HTTP ${response.status})`);
  const total = Number(response.headers.get("Content-Length")) || 0;
  if (!response.body || !total) return response.arrayBuffer();
  const reader = response.body.getReader();
  const buffer = new Uint8Array(total);
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (received + value.length > buffer.length) return new Blob([buffer.subarray(0, received), value]).arrayBuffer();
    buffer.set(value, received);
    received += value.length;
    onProgress(received / total);
  }
  return buffer.buffer.slice(0, received);
}

/** Wraps one ONNX Runtime session; calls are serialised because a session runs one at a time. */
export class Stylizer {
  constructor(ort, session) {
    this.ort = ort;
    this.session = session;
    this.queue = Promise.resolve();
  }

  /** Download the model and create a WASM session. */
  static async load(ort, modelUrl, onProgress = () => {}) {
    const bytes = await fetchWithProgress(modelUrl, onProgress);
    const session = await ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    const inputs = session.inputNames.join(",");
    if (inputs !== "content,style,alpha" || session.outputNames.join(",") !== "stylized") {
      throw new Error(`unexpected model signature: ${inputs} -> ${session.outputNames}`);
    }
    return new Stylizer(ort, session);
  }

  /**
   * Stylise ``content`` with ``style`` (anything ``drawImage`` accepts, with ``width``/``height``).
   * Returns the RGBA ``ImageData`` and the inference time in milliseconds.
   */
  stylize(content, style, { alpha, preserveColor: keepColor, maxSide }) {
    const job = this.queue.then(() => this.#run(content, style, alpha, keepColor, maxSide));
    this.queue = job.catch(() => {});
    return job;
  }

  async #run(content, style, alpha, keepColor, maxSide) {
    const c = fitSize(content.width, content.height, maxSide);
    const s = fitSize(style.width, style.height, maxSide);
    const contentPixels = rasterize(content, c.width, c.height);
    const stylePixels = rasterize(style, s.width, s.height);
    const { Tensor } = this.ort;
    const feeds = {
      content: new Tensor("float32", toPlanar(contentPixels), [1, 3, c.height, c.width]),
      style: new Tensor("float32", toPlanar(stylePixels), [1, 3, s.height, s.width]),
      alpha: new Tensor("float32", new Float32Array([alpha]), [1]),
    };
    const started = performance.now();
    const { stylized } = await this.session.run(feeds);
    const ms = performance.now() - started;
    const [, , height, width] = stylized.dims;
    const rgba = fromPlanar(stylized.data, width, height);
    stylized.dispose?.();
    if (keepColor) preserveColor(rgba, contentPixels.data);
    return { imageData: new ImageData(rgba, width, height), ms };
  }
}
