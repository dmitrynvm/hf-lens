import type { ReactNode } from 'react'
import type { GptOssConfig } from '../model/config'
import type { Target } from '../model/network'
import { formatBytes, formatCount, layerMemory } from '../model/params'
import { formatFlops, layerStages, sumFlops } from '../model/stages'
import type { LayerRoute } from '../model/routing'

interface DetailProps {
  config: GptOssConfig
  selected: Target
  flowStep: number | null
  routes: LayerRoute[]
}
/** Stored weight bytes of a layer or end, the same figures the detail panel shows. */
const weightsOf = (t: Target, c: GptOssConfig) =>
  t === 'embed' ? c.vocab_size * c.hidden_size * 2 : t === 'head' ? (c.vocab_size * c.hidden_size + c.hidden_size) * 2 : layerMemory(c, t).bytes

/** Label/value rows in the sidebar's two-column list. */
function Facts({ rows }: { rows: [string, ReactNode][] }) {
  return (
    <dl className="detail-facts">
      {rows.map(([dt, dd]) => (
        <div key={dt}><dt>{dt}</dt><dd>{dd}</dd></div>
      ))}
    </dl>
  )
}

/** config.json values a decoder block is sized by; KV heads only without MLA, the index and window only where a layer uses them. */
function blockDims(c: GptOssConfig): [string, ReactNode][] {
  return [
    ['Hidden size (H)', c.hidden_size],
    ['Query heads', c.num_attention_heads],
    ...(c.kv_lora_rank === undefined ? [['KV heads', c.num_key_value_heads] as [string, ReactNode]] : []),
    ['Head dim', c.head_dim],
    ...(c.layer_types.includes('sparse_attention')
      ? [
          ['Index heads', `${c.index_n_heads} × ${c.index_head_dim}`] as [string, ReactNode],
          ['Sparse blocks', `top-${c.index_topk_blocks} of ${c.index_block_size} tokens`] as [string, ReactNode],
        ]
      : []),
    ['Expert FFN size (I)', c.intermediate_size],
    ['Experts (E)', c.num_local_experts],
    ['Experts per token (k)', c.num_experts_per_tok],
    ...(c.layer_types.includes('sliding_attention') ? [['Sliding window', c.sliding_window] as [string, ReactNode]] : []),
  ]
}

/** Layer i's parameters, stored and read bytes, and FLOPs per token, summed over its steps. */
function layerCost(c: GptOssConfig, i: number): [string, ReactNode][] {
  const stages = layerStages(c, i)
  const sum = (f: (s: (typeof stages)[number]) => number) => stages.reduce((a, s) => a + f(s), 0)
  const params = sum((s) => s.totals.params)
  const active = sum((s) => s.totals.active)
  return [
    ['Parameters', active < params ? `${formatCount(params)} (${formatCount(active)} active)` : formatCount(params)],
    ['Weights on disk', formatBytes(sum((s) => s.totals.bytes))],
    ['Read per token', formatBytes(sum((s) => s.totals.activeBytes))],
    ['FLOPs / token', formatFlops(sumFlops(stages.map((s) => s.flops)))],
  ]
}

/** The selected layer or end in plain words: what it sees, which experts the token used, its bytes; for a decoder block also its sizes and cost. */
export function LayerDetail({ config, selected, flowStep, routes }: DetailProps) {
  const H = config.hidden_size
  const V = config.vocab_size
  const v = V.toLocaleString('en-US')
  let title: ReactNode
  let facts: [string, ReactNode][]
  if (selected === 'embed') {
    title = 'Token embedding'
    facts = [
      ['Table', `${v} tokens × ${H} numbers`],
      ['Weights', formatBytes(weightsOf('embed', config))],
      ['Read per token', formatBytes(H * 2)],
    ]
  } else if (selected === 'head') {
    const bytes = formatBytes(weightsOf('head', config))
    title = 'Output'
    facts = [
      ['Scores', `all ${v} tokens`],
      ['Weights', bytes],
      ['Read per token', bytes],
    ]
  } else {
    const i = selected
    const rawType = config.layer_types[i]
    const kind = rawType === 'sliding_attention' || rawType === 'linear_attention' || rawType === 'sparse_attention' ? 'sliding' : 'full'
    const attnText = rawType === 'linear_attention' ? 'linear attention' : rawType === 'sparse_attention' ? 'sparse attention' : `${kind} attention`
    const topk = config.index_topk_blocks ?? 1
    const B = config.index_block_size ?? 128
    const seesText = rawType === 'linear_attention'
      ? `recurrent state (${config.head_dim}×${config.head_dim})`
      : rawType === 'sparse_attention'
        ? `${topk} blocks of ${B} tokens (${topk * B} keys)`
        : kind === 'sliding'
          ? `the last ${config.sliding_window} tokens`
          : 'all tokens so far'
    const isDense = i < (config.first_k_dense_replace ?? 0)
    const r = routes[i]
    const shownExperts = r ? (r.experts.length > 6 ? r.experts.slice(0, 6) : r.experts) : []
    title = <>Decoder block L{i}<span className={`attn-kind ${kind}`}>{attnText}</span></>
    facts = [
      ['Sees', seesText],
      ['Experts used', isDense ? 'dense MLP (all weights active)' : flowStep === null ? 'press ▶ to send a token' : flowStep < i ? 'token not here yet' : (
        <>
          {shownExperts.map((e, j) => `${e} (${Math.round(r.weights[j] * 100)}%)`).join(' · ')}
          {r.experts.length > 6 ? ' …' : ''}
          <span className="muted"> of {config.num_local_experts}, simulated</span>
        </>
      )],
    ]
  }

  return (
    <div className="layer-detail" aria-live="polite">
      <h3 className="detail-title">{title}</h3>
      <Facts rows={facts} />
      {typeof selected === 'number' && (
        <>
          <span className="inspector-label">Block</span>
          <Facts rows={blockDims(config)} />
          <span className="inspector-label">Layer cost</span>
          <Facts rows={layerCost(config, selected)} />
        </>
      )}
    </div>
  )
}
