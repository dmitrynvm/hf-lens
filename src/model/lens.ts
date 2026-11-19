import type { MemorySegment } from './memory'

/** Lens strip width (px), its height, and the horizontal magnification around the pointer. */
export const LENS_W = 360
export const LENS_H = 28
export const LENS_ZOOM = 8

/** A drawn memory segment; [x0, x1] in screen px from its bar's left edge. */
export type LensSegment = MemorySegment & { x0: number; x1: number }
/** A segment inside the lens strip: `index` into the input segments and [x0, x1] in strip px. */
export interface LensItem { index: number; x0: number; x1: number }
/** The magnified window: its zoom, the pointer's x in strip px, the segment under the pointer, and the visible segments. */
export interface LensView { zoom: number; cursorX: number; hit: number; items: LensItem[] }

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))

/**
 * The window of a `barW`-wide bar magnified around `pointerX`. The window stays inside the bar, so the cursor
 * moves off-centre at the ends; a bar narrower than LENS_W / LENS_ZOOM is zoomed to fill the strip. `barW` > 0.
 */
export function lensView(segments: LensSegment[], barW: number, pointerX: number): LensView {
  const zoom = Math.max(LENS_ZOOM, LENS_W / barW)
  const span = LENS_W / zoom
  const px = clamp(pointerX, 0, barW)
  const start = clamp(px - span / 2, 0, barW - span)
  const items: LensItem[] = []
  let hit = 0
  let best = Infinity
  segments.forEach((s, index) => {
    const d = px < s.x0 ? s.x0 - px : px > s.x1 ? px - s.x1 : 0
    if (d < best) {
      best = d
      hit = index
    }
    if (!(s.x1 > start && s.x0 < start + span)) return
    items.push({ index, x0: Math.max(0, (s.x0 - start) * zoom), x1: Math.min(LENS_W, (s.x1 - start) * zoom) })
  })
  return { zoom, cursorX: (px - start) * zoom, hit, items }
}
