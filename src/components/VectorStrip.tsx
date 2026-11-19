import { useMemo, useState, type PointerEvent as ReactPointerEvent } from 'react'

/** Most bars a strip draws; a longer vector is drawn as the min…max of this many contiguous chunks. */
const BUCKETS = 230
const BAR_H = 40
const BAR_MID = 20
/** Half the strip's height a value of `maxAbs` reaches. */
const BAR_HALF = 18

/**
 * The bars as one path: per bucket (a contiguous chunk of the row), a 1.5-wide box spanning zero and the chunk's min…max
 * (a lone value is a bar from zero), at least 0.5 tall. Min and max are taken inline: hundreds of strips redraw at once.
 */
function barsPath(row: Float32Array, buckets: number, scale: number): string {
  const parts: string[] = []
  for (let i = 0; i < buckets; i++) {
    const end = Math.floor(((i + 1) * row.length) / buckets)
    let lo = 0
    let hi = 0
    for (let j = Math.floor((i * row.length) / buckets); j < end; j++) {
      const x = row[j]
      if (x < lo) lo = x
      else if (x > hi) hi = x
    }
    parts.push(`M${2 * i},${BAR_MID - hi * scale}h1.5v${Math.max(0.5, (hi - lo) * scale)}h-1.5z`)
  }
  return parts.join('')
}

/** Equal divisions drawn behind a strip's bars: thin dividers between `ticks` parts, every other one of `bands` parts shaded. */
export interface StripMarks { ticks: number; bands: number }

/**
 * One vector as bars (each the min…max of a chunk of dims) between ±rms guides; under the pointer, the dim there and its
 * value. Strips set side by side share `maxAbs`, so their bars compare. `size`, when the vector stands for a longer one
 * (a sample), maps the pointer to the full vector's index. `marks` divides the vector into equal parts behind the bars
 * (heads, groups).
 */
export function VectorStrip({ row, rms, maxAbs, label, size = row.length, marks }: {
  row: Float32Array
  rms: number
  maxAbs: number
  label: string
  size?: number
  marks?: StripMarks
}) {
  const [at, setAt] = useState<{ i: number; x: number } | null>(null)
  const buckets = Math.min(BUCKETS, row.length)
  const W = 2 * buckets
  const scale = BAR_HALF / (maxAbs || 1)
  const d = useMemo(() => barsPath(row, buckets, scale), [row, buckets, scale])
  const move = (e: ReactPointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect()
    if (r.width <= 0) return
    const x = Math.min(Math.max(e.clientX - r.left, 0), r.width)
    setAt({ i: Math.min(row.length - 1, Math.floor((x / r.width) * row.length)), x })
  }
  const cx = at && ((at.i + 0.5) * W) / row.length
  return (
    <div className="embed-strip">
      <svg
        className="embed-bars" viewBox={`0 0 ${W} ${BAR_H}`} preserveAspectRatio="none" role="img" aria-label={label}
        onPointerMove={move} onPointerLeave={() => setAt(null)}
      >
        {marks && Array.from({ length: marks.bands }, (_, b) => b % 2 === 1 && (
          <rect key={`b${b}`} className="strip-band" x={(b * W) / marks.bands} y={0} width={W / marks.bands} height={BAR_H} />
        ))}
        {marks && Array.from({ length: marks.ticks - 1 }, (_, t) => {
          const x = ((t + 1) * W) / marks.ticks
          return <line key={`t${t}`} className="strip-tick" x1={x} x2={x} y1={0} y2={BAR_H} vectorEffect="non-scaling-stroke" />
        })}
        <line className="embed-zero" x1={0} x2={W} y1={BAR_MID} y2={BAR_MID} />
        <path className="net-norm-bar" d={d} />
        <line className="net-norm-guide" x1={0} x2={W} y1={BAR_MID - rms * scale} y2={BAR_MID - rms * scale} />
        <line className="net-norm-guide" x1={0} x2={W} y1={BAR_MID + rms * scale} y2={BAR_MID + rms * scale} />
        {at && cx !== null && <line className="embed-cursor" x1={cx} x2={cx} y1={0} y2={BAR_H} vectorEffect="non-scaling-stroke" />}
      </svg>
      {at && <span className="embed-readout mono" style={{ left: at.x }}>x[{Math.floor((at.i * size) / row.length)}] = {row[at.i].toFixed(4)}</span>}
    </div>
  )
}
