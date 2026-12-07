import { useEffect, useMemo, useRef } from 'react'
import type { ModelEntry } from '../model/config'
import { formatBytes, formatCount, paramBreakdown } from '../model/params'
import { Icon } from './Icon'

/** Drawn height of the widest model's blocks in the shape strip; every other model's blocks are as tall as their width
 * allows, and every strip is as long as the deepest model's, so depth and width read on one scale. */
const SHAPE_H = 40
/** Horizontal pitch of one block in the shape strip, and its drawn width. */
const BLOCK_PITCH = 4
const BLOCK_W = 3

/**
 * Every model on one scale: parameters (total and active) as bars against the largest, and its blocks as columns as tall
 * as its width. Picking a row switches to it. A native modal dialog, mounted only while open; Esc, the × button or a
 * click on the backdrop closes it.
 */
export function CompareDialog({ models, current, onPick, onClose }: {
  models: readonly ModelEntry[]
  current: string
  onPick: (id: string) => void
  onClose: () => void
}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const d = ref.current
    if (d && !d.open) d.showModal()
  }, [])
  const rows = useMemo(() => models.map((m) => ({ m, b: paramBreakdown(m.config) })).sort((a, b) => a.b.total - b.b.total), [models])
  const maxTotal = Math.max(...rows.map((r) => r.b.total))
  const maxD = Math.max(...rows.map((r) => r.m.config.hidden_size))
  const maxL = Math.max(...rows.map((r) => r.m.config.num_hidden_layers))
  return (
    <dialog
      ref={ref}
      className="config-dialog compare-dialog"
      aria-label="Models on one scale"
      onClose={onClose}
      onClick={(e) => {
        if (e.target === e.currentTarget) e.currentTarget.close()
      }}
    >
      <button
        type="button"
        className="button-secondary button-icon-only config-dialog-close"
        aria-label="Close the comparison"
        title="Close (Esc)"
        onClick={() => ref.current?.close()}
      >
        <Icon name="close" />
      </button>
      <h2 className="section-title">Models on one scale</h2>
      <ol className="compare-list">
        {rows.map(({ m, b }) => {
          const c = m.config
          const L = c.num_hidden_layers
          const h = (c.hidden_size / maxD) * SHAPE_H
          return (
            <li key={m.id}>
              <button
                type="button"
                className="compare-row"
                aria-current={m.id === current ? 'true' : undefined}
                onClick={() => {
                  onPick(m.id)
                  ref.current?.close()
                }}
              >
                <span className="compare-name">{m.name}</span>
                <span className="compare-facts">
                  {`${formatCount(b.total)} params · ${formatCount(b.activeExclEmbed)} active · ${L} layers · d ${c.hidden_size} · ${c.num_local_experts} experts · ${formatBytes(b.bytes)}`}
                </span>
                <span className="compare-bar" aria-hidden="true">
                  <span className="compare-total" style={{ width: `${(b.total / maxTotal) * 100}%` }} />
                  <span className="compare-active" style={{ width: `${(b.activeExclEmbed / maxTotal) * 100}%` }} />
                </span>
                <svg className="compare-shape" viewBox={`0 0 ${maxL * BLOCK_PITCH} ${SHAPE_H}`} preserveAspectRatio="none" aria-hidden="true">
                  {Array.from({ length: L }, (_, i) => (
                    <rect key={i} className={c.layer_types[i] === 'full_attention' ? 'full' : 'sliding'} x={i * BLOCK_PITCH} y={SHAPE_H - h} width={BLOCK_W} height={h} />
                  ))}
                </svg>
              </button>
            </li>
          )
        })}
      </ol>
    </dialog>
  )
}
