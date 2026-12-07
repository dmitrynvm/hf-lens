import { useCallback, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type PointerEvent as ReactPointerEvent } from 'react'
import type { KvCache, MemorySegment } from '../model/memory'
import { textWidth } from '../model/network'
import { formatGiB, type DtypeHighlight } from '../model/params'
import { MemoryLens, type LensState } from './MemoryLens'

const KV_TEXT_PAD = 8 // room the KV caption keeps clear of its segment's ends, as TAPE_TEXT_PAD on the tape

/**
 * One memory row: its head, then `segs` by purpose in one bar (linear in bytes with a 4 px floor, a lens on hover) with
 * `kept` (the bytes in the struck-in dtypes) written on it, then `cache`, the KV cache the deployment adds: runtime state,
 * its own segment in the attention colour, never struck out. `columns` (`memoryColumns`) splits the row's width between
 * bar and KV segment; without it the row takes an ancestor's split. A row without a cache stretches its bar over the KV
 * column, so every row, like the timeline's bands, is as wide as the others. `checkpoint` is what the lens takes a
 * segment's share of.
 */
export function MemoryRow({ head, label, segs, kept, cache, checkpoint, highlight, columns }: {
  head: string
  /** The row's name in the lens and its label: Network, or the selected group's (L0, Input). */
  label: string
  segs: MemorySegment[]
  kept: number
  cache?: KvCache
  checkpoint: number
  highlight: DtypeHighlight
  /** The row's own weights / KV split, overriding the ancestor's. */
  columns?: CSSProperties
}) {
  const kvRef = useRef<HTMLSpanElement>(null)
  const [kvWidth, setKvWidth] = useState(0)
  const hasCache = cache !== undefined
  useLayoutEffect(() => {
    const el = kvRef.current
    if (!el) return
    const ro = new ResizeObserver(([e]) => setKvWidth(e.contentRect.width))
    ro.observe(el)
    return () => ro.disconnect()
  }, [hasCache])
  // The tape's rule, at the row caption's font (11 px mono): the size if it fits clear of the ends, else just "KV".
  const kvText = cache && [`KV ${formatGiB(cache.bytes)}`, 'KV'].find((t) => textWidth(t, 11, 0.6) <= kvWidth - 2 * KV_TEXT_PAD)
  const weights = segs.reduce((s, x) => s + x.bytes, 0)
  // The segment under the bar's middle, by bytes (the 4 px floors shift it negligibly), colours the figure written there.
  const under = useMemo(() => {
    let acc = 0
    for (const s of segs) if ((acc += s.bytes) >= weights / 2) return s
    return segs[segs.length - 1]
  }, [segs, weights])
  const [lens, setLens] = useState<LensState | null>(null)
  const dismiss = useCallback(() => setLens(null), [])
  /** The lens for `bar` with the pointer `pointerX` px from its left edge; null when the bar has no width or the pointer is past its end. */
  const lensOf = useCallback((bar: HTMLElement, pointerX: number): LensState | null => {
    const rect = bar.getBoundingClientRect()
    if (rect.width <= 0 || pointerX > rect.width) return null
    // The real flex extents, including the 4 px floor; each segment runs to the next one's start, so the lens zooms
    // the segments, not the 1 px borders between them, and draws its own. The size figure over them is the last child.
    const lefts = [...bar.children].slice(0, segs.length).map((el) => el.getBoundingClientRect().left - rect.left)
    const segments = segs.map((s, i) => ({ ...s, x0: lefts[i], x1: lefts[i + 1] ?? rect.width }))
    return { label, segments, rect, pointerX, checkpoint, bar }
  }, [segs, label, checkpoint])
  const move = (e: ReactPointerEvent<HTMLDivElement>) => {
    const bar = e.currentTarget
    setLens(lensOf(bar, e.clientX - bar.getBoundingClientRect().left))
  }
  // The row's content changes under a still pointer (the token moves on, so the Layer row shows the next group, its
  // columns resized): re-measure the open lens at the same pointer offset.
  useLayoutEffect(() => setLens((l) => (l ? lensOf(l.bar, l.pointerX) : l)), [lensOf])
  return (
    <div className="memory-map" role="group" aria-label={`${label} memory by purpose`} style={columns}>
      <span className="memory-map-head">{head}</span>
      <div className={`memory-bar${cache ? '' : ' wide'}`} onPointerMove={move} onPointerLeave={dismiss}>
        {segs.map((s) => (
          <span key={s.part} role="img" aria-label={s.title} className={`memory-seg ${s.kind}${s.alt ? ' alt' : ''}${s.idle ? ' idle' : ''}${highlight.has(s.dtype) ? '' : ' out'}`} style={{ flexGrow: s.bytes }} />
        ))}
        <span className={`memory-bar-size ${under.kind}${under.alt ? ' alt' : ''}${under.idle ? ' idle' : ''}${highlight.has(under.dtype) ? '' : ' out'}`}>{formatGiB(kept)}</span>
      </div>
      {cache && (
        <span ref={kvRef} role="img" aria-label={cache.title} title={cache.title} className={`memory-seg memory-kv ${cache.kind}`}>
          {kvText && <span className={`memory-bar-size ${cache.kind}`} aria-hidden="true">{kvText}</span>}
        </span>
      )}
      <MemoryLens state={lens} highlight={highlight} onDismiss={dismiss} />
    </div>
  )
}
