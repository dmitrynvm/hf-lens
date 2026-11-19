/** Computed properties the stylesheet sets on SVG content, inlined so the file renders without it. */
const INHERITED = [
  'fill', 'fill-opacity', 'stroke', 'stroke-width', 'stroke-opacity', 'stroke-dasharray', 'stroke-linejoin', 'stroke-linecap',
  'font-family', 'font-size', 'font-weight', 'font-style', 'letter-spacing', 'text-transform', 'font-variant-numeric',
  'text-anchor', 'dominant-baseline', 'visibility',
] as const
/** Non-inherited properties with the computed value that means "unset". */
const OWN: Record<string, string> = { opacity: '1', filter: 'none', 'stop-color': 'rgb(0, 0, 0)', 'stop-opacity': '1', display: 'inline' }

/** Export density in px per diagram unit, the same for every network: the image grows with the network instead. */
const DENSITY = 2
/** Pixel budget of one export (~4 B/px held while encoding); Kimi-K3 (about 200,000 units long) and other long networks export at a lower density. */
const MAX_PIXELS = 64_000_000
/** One canvas tile: browsers refuse larger canvases (Safari caps the area at 4096², Chrome a side at 32767). */
const TILE_AREA = 4096 * 4096
const TILE_SIDE = 16384
/** Scanlines handed to the deflate stream per write. */
const ROWS_PER_WRITE = 64

/** A detached, styled copy of a rendered SVG and its viewBox. */
export interface SvgSnapshot { svg: SVGSVGElement; x: number; y: number; width: number; height: number }

/**
 * A standalone copy of a rendered SVG: every element carries its computed style inline (only where it differs from
 * what it inherits), on a rect filled with the page background.
 */
export function standaloneSvg(svg: SVGSVGElement): SvgSnapshot {
  const { x, y, width, height } = svg.viewBox.baseVal
  const clone = svg.cloneNode(true) as SVGSVGElement
  const sources = [svg, ...svg.querySelectorAll('*')]
  const targets = [clone, ...clone.querySelectorAll('*')]
  const computed = new Map<Element, CSSStyleDeclaration>()
  sources.forEach((src, i) => {
    const style = getComputedStyle(src)
    computed.set(src, style)
    const parent = src === svg ? undefined : computed.get(src.parentElement!)
    const decls: string[] = []
    for (const p of INHERITED) {
      const v = style.getPropertyValue(p)
      if (v !== parent?.getPropertyValue(p)) decls.push(`${p}:${v}`)
    }
    for (const [p, initial] of Object.entries(OWN)) {
      const v = style.getPropertyValue(p)
      if (v !== initial && !(p === 'display' && v !== 'none')) decls.push(`${p}:${v}`)
    }
    const target = targets[i]
    target.removeAttribute('class')
    if (decls.length) target.setAttribute('style', decls.join(';'))
    else target.removeAttribute('style')
  })
  // Spans the whole viewBox in user units, so it still covers every tile when the viewBox is cropped.
  const bg = document.createElementNS('http://www.w3.org/2000/svg', 'rect')
  bg.setAttribute('x', String(x))
  bg.setAttribute('y', String(y))
  bg.setAttribute('width', String(width))
  bg.setAttribute('height', String(height))
  bg.setAttribute('fill', getComputedStyle(document.body).backgroundColor)
  clone.prepend(bg)
  clone.setAttribute('preserveAspectRatio', 'none')
  return { svg: clone, x, y, width, height }
}

/** Pixels `[px, px + w) × [py, py + h)` of the snapshot drawn at `scale`: the viewBox is cropped to the tile, so the browser rasterizes only it, at 1:1. */
async function rasterizeTile(snap: SvgSnapshot, scale: number, px: number, py: number, w: number, h: number): Promise<ImageData> {
  snap.svg.setAttribute('viewBox', `${snap.x + px / scale} ${snap.y + py / scale} ${w / scale} ${h / scale}`)
  snap.svg.setAttribute('width', String(w))
  snap.svg.setAttribute('height', String(h))
  const url = URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(snap.svg)], { type: 'image/svg+xml' }))
  try {
    const img = new Image()
    img.src = url
    await img.decode()
    const canvas = document.createElement('canvas')
    canvas.width = w
    canvas.height = h
    const ctx = canvas.getContext('2d', { willReadFrequently: true })!
    ctx.drawImage(img, 0, 0)
    const data = ctx.getImageData(0, 0, w, h)
    canvas.width = 0 // release the backing store now, not at GC
    return data
  } finally {
    URL.revokeObjectURL(url)
  }
}

const CRC_TABLE = Uint32Array.from({ length: 256 }, (_, n) => {
  let c = n
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1
  return c >>> 0
})

/** PNG chunk: big-endian length, type, data, CRC-32 of type and data. */
function pngChunk(type: string, data: Uint8Array): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(12 + data.length)
  const view = new DataView(out.buffer)
  view.setUint32(0, data.length)
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i)
  out.set(data, 8)
  let crc = 0xffffffff
  for (let i = 4; i < 8 + data.length; i++) crc = CRC_TABLE[(crc ^ out[i]) & 0xff] ^ (crc >>> 8)
  view.setUint32(8 + data.length, (crc ^ 0xffffffff) >>> 0)
  return out
}

/**
 * Renders the snapshot at `DENSITY` px per unit and saves it as `<name>.png`; repo ids carry a slash, so the name is
 * made filename-safe. Wider than one canvas allows, so it is drawn in tiles and encoded here: 8-bit RGB (the
 * background is opaque), no scanline filter, zlib via `CompressionStream`.
 */
export async function exportPng(snap: SvgSnapshot, name: string) {
  const scale = Math.min(DENSITY, Math.sqrt(MAX_PIXELS / (snap.width * snap.height)))
  const W = Math.floor(snap.width * scale)
  const H = Math.floor(snap.height * scale)
  const bandH = Math.min(H, TILE_SIDE)
  const tileW = Math.min(W, TILE_SIDE, Math.floor(TILE_AREA / bandH))
  const stride = 1 + 3 * W
  const deflate = new CompressionStream('deflate')
  const writer = deflate.writable.getWriter()
  // Read while writing, or the stream's backpressure stalls the writes.
  const idat = new Response(deflate.readable).arrayBuffer()
  // A band of rows at a time, each band a row of tiles; only one band's pixels are held.
  for (let y0 = 0; y0 < H; y0 += bandH) {
    const h = Math.min(bandH, H - y0)
    const tiles: ImageData[] = []
    for (let x0 = 0; x0 < W; x0 += tileW) tiles.push(await rasterizeTile(snap, scale, x0, y0, Math.min(tileW, W - x0), h))
    for (let r0 = 0; r0 < h; r0 += ROWS_PER_WRITE) {
      const n = Math.min(ROWS_PER_WRITE, h - r0)
      const rows = new Uint8Array(n * stride) // each row: filter type 0, then RGB
      for (let r = 0; r < n; r++) {
        let o = r * stride + 1
        for (const t of tiles) {
          const d = t.data
          for (let i = (r0 + r) * t.width * 4, end = i + t.width * 4; i < end; i += 4) {
            rows[o++] = d[i]
            rows[o++] = d[i + 1]
            rows[o++] = d[i + 2]
          }
        }
      }
      await writer.write(rows)
    }
  }
  await writer.close()
  const ihdr = new Uint8Array(13)
  const ihdrView = new DataView(ihdr.buffer)
  ihdrView.setUint32(0, W)
  ihdrView.setUint32(4, H)
  ihdr[8] = 8 // bit depth
  ihdr[9] = 2 // colour type: RGB
  const signature = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])
  const png = new Blob(
    [signature, pngChunk('IHDR', ihdr), pngChunk('IDAT', new Uint8Array(await idat)), pngChunk('IEND', new Uint8Array())],
    { type: 'image/png' },
  )
  const pngUrl = URL.createObjectURL(png)
  const a = document.createElement('a')
  a.href = pngUrl
  a.download = `${name.replace(/[^\w.-]+/g, '-')}.png`
  a.click()
  setTimeout(() => URL.revokeObjectURL(pngUrl), 0)
}
