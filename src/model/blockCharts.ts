import type { GptOssConfig } from './config'

/** Side of the attention mask and of the expert grid's width, in chart units. */
export const CHART_SIDE = 120

/** A block's attention mask: `points` (or `path`, when set) in a CHART_SIDE square, its top-left the origin. */
export interface MaskChart {
  kind: 'sliding' | 'full' | 'linear' | 'sparse'
  points: string
  path?: string
  /** Keys one query sees, of the `shown` tokens the square stands for. */
  keys: number
  shown: number
  title: string
}

/** One square cell per expert, row-major; the frame (width × height) hugs the cells with no inner margin. `pitch` = cell + gap. Cells past `experts` fill the last row and are drawn dark. */
export interface ExpertGrid { width: number; height: number; cols: number; rows: number; pitch: number; gap: number; experts: number }

/** MSA mask drawn in 128-token blocks: rows under topk see every earlier block; later rows keep the local block (causal triangle) and topk-1 earlier blocks picked by a seeded shuffle per layer. */
export function sparseMaskPath(i: number, side: number, topk: number): string {
  const R = 2 * topk
  const cell = side / R
  let d = ''
  for (let r = 0; r < R; r++) {
    let picked = Array.from({ length: r }, (_, b) => b)
    if (r >= topk) {
      let s = (Math.imul(i + 1, 2654435761) + Math.imul(r, 40503)) >>> 0
      for (let j = 0; j <= topk - 2; j++) {
        s = (Math.imul(s, 1664525) + 1013904223) >>> 0
        const m = j + (s % (r - j))
        ;[picked[j], picked[m]] = [picked[m], picked[j]]
      }
      picked = picked.slice(0, topk - 1)
    }
    for (const b of picked) d += `M${b * cell},${r * cell}h${cell}v${cell}h${-cell}Z`
    d += `M${r * cell},${r * cell}L${(r + 1) * cell},${(r + 1) * cell}H${r * cell}Z`
  }
  return d
}

/** Layer i's attention mask: a sliding band, a causal triangle, KDA's fading triangle or MiniMax's sparse blocks. */
export function maskChart(c: GptOssConfig, i: number): MaskChart {
  const type = c.layer_types[i]
  const S = CHART_SIDE
  const w = c.sliding_window
  if (type === 'sparse_attention') {
    const Bk = c.index_block_size ?? 128
    const topk = c.index_topk_blocks ?? 1
    return {
      kind: 'sparse',
      points: '',
      path: sparseMaskPath(i, S, topk),
      keys: topk * Bk, shown: 2 * topk * Bk,
      title: `L${i} MiniMax sparse attention: each query block reads its own ${Bk}-token block plus the ${topk - 1} earlier blocks its index scores highest (${topk * Bk} of ${2 * topk * Bk} tokens shown; the selection drawn is illustrative)`,
    }
  }
  const sliding = type === 'sliding_attention'
  return {
    kind: type === 'linear_attention' ? 'linear' : sliding ? 'sliding' : 'full',
    points: sliding ? `0,0 ${S},${S} ${0.75 * S},${S} 0,${0.25 * S}` : `0,0 ${S},${S} 0,${S}`,
    keys: sliding ? w : 4 * w, shown: 4 * w,
    title: type === 'linear_attention'
      ? `L${i} Kimi Delta Attention: every earlier key feeds a ${c.head_dim}×${c.head_dim} recurrent state per head, fading by the cumulative per-channel decay ∏α; no window, no sink (${4 * w} tokens shown)`
      : sliding
        ? `L${i} sliding window: each query sees the previous ${w} tokens plus the sink (${4 * w} tokens shown)`
        : `L${i} full causal attention: each query sees every earlier token plus the sink (${4 * w} tokens shown)`,
  }
}

/** The routed experts as a near-square grid CHART_SIDE wide. */
export function expertGrid(c: GptOssConfig): ExpertGrid {
  const E = c.num_local_experts
  const cols = Math.ceil(Math.sqrt(E))
  const rows = Math.ceil(E / cols)
  const pitch = CHART_SIDE / cols
  return { width: CHART_SIDE, height: rows * pitch, cols, rows, pitch, gap: pitch * 0.2, experts: E }
}
