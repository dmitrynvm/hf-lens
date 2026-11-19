import { useEffect } from 'react'
import { createPortal } from 'react-dom'
import { LENS_H, LENS_W, lensView, type LensSegment } from '../model/lens'
import type { MemorySegment } from '../model/memory'
import { formatBytes as fmt, type DtypeHighlight } from '../model/params'

/** Border between drawn memory segments, px; each side of a boundary gives half. */
const SEG_GAP = 1
/** Outline width of a struck-out segment, inset so it stays inside the segment. */
const OUTLINE = 1.5

/** One memory segment on [x0, x1] × [y, y + h]: half a gap cut at each side that has a neighbour, a lighter tint when idle, an outline only when its dtype is struck out. */
export function MemoryRect({ seg, x0, x1, y, h, gapL, gapR, out }: {
  seg: MemorySegment; x0: number; x1: number; y: number; h: number; gapL: boolean; gapR: boolean; out: boolean
}) {
  const a = x0 + (gapL ? SEG_GAP / 2 : 0)
  const b = x1 - (gapR ? SEG_GAP / 2 : 0)
  const inset = out ? OUTLINE / 2 : 0
  return (
    <rect
      className={`net-mem ${seg.kind}${seg.alt ? ' alt' : ''}${seg.idle ? ' idle' : ''}${out ? ' out' : ''}`}
      x={a + inset} y={y + inset} width={Math.max(0, b - a - 2 * inset)} height={Math.max(0, h - 2 * inset)}
    />
  )
}

/** A hovered memory bar: its name, its segments in screen px from its left edge, its on-screen rect, the pointer's x in it, and the whole checkpoint's weight bytes the segment share is taken of. */
export interface LensState { label: string; segments: LensSegment[]; rect: DOMRect; pointerX: number; checkpoint: number }

/** Strip plus 8 px padding and a 1 px border each side. */
const CARD_W = LENS_W + 18

/** A magnifier over a hovered memory bar: the region around the pointer zoomed, then the segment under it. Dismissed by any scroll. */
export function MemoryLens({ state, highlight, onDismiss }: { state: LensState | null; highlight: DtypeHighlight; onDismiss: () => void }) {
  const open = state !== null
  useEffect(() => {
    if (!open) return
    // Capturing on window also sees scrolls of inner containers, e.g. the diagram's horizontal scroller.
    window.addEventListener('scroll', onDismiss, { capture: true, passive: true })
    return () => window.removeEventListener('scroll', onDismiss, { capture: true })
  }, [open, onDismiss])
  if (!state) return null
  const { label, segments, rect, pointerX, checkpoint } = state
  const view = lensView(segments, rect.width, pointerX)
  const s = segments[view.hit]
  const weights = segments.reduce((sum, x) => sum + x.bytes, 0)
  const p = (s.bytes / checkpoint) * 100
  const left = Math.min(window.innerWidth - CARD_W - 8, Math.max(8, rect.left + pointerX - CARD_W / 2))
  const above = rect.top >= 200
  const style = { left, width: CARD_W, top: above ? rect.top - 8 : rect.bottom + 8, transform: above ? 'translateY(-100%)' : undefined }
  return createPortal(
    <div className="memory-lens" style={style} aria-hidden="true">
      <div className="memory-lens-head">
        <span className={`memory-swatch ${s.kind}${s.alt ? ' alt' : ''}${s.idle ? ' idle' : ''}`} />
        {s.name} <span className="num">{fmt(s.bytes)}</span> <span className={`memory-lens-dtype ${s.dtype}`}>{s.dtype}</span>
      </div>
      <svg className="memory-lens-strip" width={LENS_W} height={LENS_H} viewBox={`0 0 ${LENS_W} ${LENS_H}`}>
        {view.items.map((it) => {
          const g = segments[it.index]
          return <MemoryRect key={it.index} seg={g} x0={it.x0} x1={it.x1} y={0} h={LENS_H} gapL={it.x0 > 0} gapR={it.x1 < LENS_W} out={!highlight.has(g.dtype)} />
        })}
        <line className="memory-lens-cursor" x1={view.cursorX} y1={0} x2={view.cursorX} y2={LENS_H} />
      </svg>
      <div className="memory-lens-detail">
        {label} <span className="num">{fmt(weights)}</span> <span className="muted memory-lens-share">{p < 1 ? '<1%' : `${Math.round(p)}%`} of checkpoint</span>
      </div>
    </div>,
    document.body,
  )
}
