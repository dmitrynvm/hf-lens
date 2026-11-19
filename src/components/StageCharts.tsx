import { useMemo } from 'react'
import { activationDtype, activationRow, shapeSize, withTokens, type ScopeTensors } from '../model/activations'
import { rowStats } from '../model/embedRows'
import type { KvDtype } from '../model/kvcache'
import type { PromptToken } from '../model/promptTokenizer'
import type { IoCell, WeightCell } from '../model/stages'
import { LoadStatus } from './InputIntrospection'
import { useWeightRows } from './inputHooks'
import { VectorStrip, type StripMarks } from './VectorStrip'

/** One tensor a step takes or gives, and the key its illustrative values are seeded from (shared by every step that passes it on). */
export interface IoColumn {
  cell: IoCell
  key: string
  /** Head / group divisions drawn on every strip of the column. */
  marks?: StripMarks
}

interface Strip {
  row: Float32Array
  rms: number
  size: number
}

/** Each token's strip of a tensor, and the largest |value| over them, so the column's strips share one scale. */
function columnStrips(col: IoColumn, tokens: PromptToken[], blockSums: number, sources: ScopeTensors['sources']): { strips: Strip[]; maxAbs: number } {
  let maxAbs = 0
  const strips = tokens.map((t, k) => {
    const size = shapeSize(col.cell.value, { n: k + 1, t: k + 1, m: blockSums })
    const row = activationRow(col.key, col.cell.label, k, t.id, size, sources)
    const s = rowStats(row)
    maxAbs = Math.max(maxAbs, s.maxAbs)
    return { row, rms: s.rms, size }
  })
  return { strips, maxAbs }
}

/**
 * A column's head, as the step's code names the tensor: its variable, and under it its shape over the `T` tokens drawn
 * below and its element type; the tensor's description on hover.
 */
function IoHead({ cell, T, kvDtype }: { cell: IoCell; T: number; kvDtype: KvDtype }) {
  return (
    <span className="var-label io-head" title={cell.label}>
      {cell.name}
      <span className="tensor-sig">{withTokens(cell.value, T)} {activationDtype(cell.label, kvDtype)}</span>
    </span>
  )
}

/**
 * A step's inputs → outputs, one row per token: its position, a strip per tensor it takes, an arrow, a strip per tensor
 * it gives. The values are illustrative (seeded; the app runs no layers), except that a RoPE output is its input turned
 * exactly. The heads give each tensor's shape over the T tokens drawn, so cache and score strips grow with the token's
 * position (n, t). `blockSums` is m, the AttnRes block sums so far.
 */
export function ActivationGrid({ inputs, outputs, sources, tokens, blockSums, kvDtype }: {
  inputs: IoColumn[]
  outputs: IoColumn[]
  /** The scope's RoPE outputs and what they were turned from. */
  sources: ScopeTensors['sources']
  tokens: PromptToken[]
  blockSums: number
  /** The cache tensors' element type. */
  kvDtype: KvDtype
}) {
  const ins = useMemo(() => inputs.map((c) => columnStrips(c, tokens, blockSums, sources)), [inputs, tokens, blockSums, sources])
  const outs = useMemo(() => outputs.map((c) => columnStrips(c, tokens, blockSums, sources)), [outputs, tokens, blockSums, sources])
  const fr = (n: number) => `repeat(${n}, minmax(0, 1fr))`
  const columns = `max-content ${ins.length ? `${fr(ins.length)} auto ${fr(outs.length)}` : fr(outs.length)}`
  const strip = (col: IoColumn, c: { strips: Strip[]; maxAbs: number }, k: number) => {
    const s = c.strips[k]
    return <VectorStrip key={col.key} row={s.row} rms={s.rms} maxAbs={c.maxAbs} size={s.size} marks={col.marks} label={`${col.cell.label}, token ${k} (illustrative)`} />
  }
  return (
    <ol className="stage-io" style={{ gridTemplateColumns: columns }}>
      <li className="stage-io-row stage-io-head">
        <span />
        {inputs.map((c) => <IoHead key={c.key} cell={c.cell} T={tokens.length} kvDtype={kvDtype} />)}
        {inputs.length > 0 && <span />}
        {outputs.map((c) => <IoHead key={c.key} cell={c.cell} T={tokens.length} kvDtype={kvDtype} />)}
      </li>
      {tokens.map((t, k) => (
        <li key={k} className="stage-io-row">
          <span className="io-pos mono" title={`token ${k}: ${t.piece}`}>{k}</span>
          {inputs.map((c, i) => strip(c, ins[i], k))}
          {inputs.length > 0 && <span className="io-arrow input-arrow" aria-hidden="true">→</span>}
          {outputs.map((c, i) => strip(c, outs[i], k))}
        </li>
      ))}
    </ol>
  )
}

/** One weight: a few of its rows from the checkpoint as strips on one scale, each labelled by its row (or routed expert). */
function WeightChart({ repo, w, routed }: { repo: string; w: WeightCell; routed?: readonly number[] }) {
  const { status, error, rows } = useWeightRows(repo, w.tensor.name, routed)
  const stats = useMemo(() => rows.map(({ values }) => rowStats(values)), [rows])
  const maxAbs = Math.max(0, ...stats.map((s) => s.maxAbs))
  return (
    <div className="weight-chart">
      <span className="var-label">{w.label}<span className="tensor-sig"> {w.value}</span></span>
      <LoadStatus status={status} error={error} loading="Reading rows from the checkpoint…" />
      {status === 'ready' && (
        <ol className="weight-rows">
          {rows.map(({ pick, values }, i) => (
            <li key={i}>
              <span className="weight-row-label mono">{pick.label}</span>
              <VectorStrip row={values} rms={stats[i].rms} maxAbs={maxAbs} label={`${w.label} ${pick.label}`.trim()} />
            </li>
          ))}
        </ol>
      )}
    </div>
  )
}

/** A step's weights, each as real rows read from the checkpoint: a vector whole, a matrix's rows spread evenly, routed experts' first rows. */
export function WeightCharts({ repo, weights, routed }: { repo: string; weights: WeightCell[]; routed?: readonly number[] }) {
  return (
    <div className="weight-charts">
      {weights.map((w) => <WeightChart key={w.tensor.name} repo={repo} w={w} routed={routed} />)}
    </div>
  )
}
