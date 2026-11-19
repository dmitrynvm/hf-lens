import type { GptOssConfig, LayerType } from './config'
import { BATCHED_TOKENS, KV_BLOCK_TOKENS, kvCacheBytes, layerKvCache, type KvSetup } from './kvcache'
import { DTYPES, formatBytes as fmt, layerMemory, weightBytes, type Dtype } from './params'
import { weightDtype } from './quant'

/** Picks the colour: attention by type (as its slab), other weights by storage dtype. */
export const MEMORY_KINDS = ['sliding', 'full', ...DTYPES] as const
export type MemoryKind = (typeof MEMORY_KINDS)[number]
export type MemoryPart = 'embedding' | LayerType | 'router' | 'dense_mlp' | 'experts_read' | 'experts_idle' | 'norms' | 'lm_head'

export interface MemorySegment {
  part: MemoryPart
  /** Short name for the bar label and legend. */
  name: string
  bytes: number
  kind: MemoryKind
  /** Storage dtype, for the dtype picker. */
  dtype: Dtype
  /** Expert weights the router skips for this token; drawn as a lighter tint. */
  idle: boolean
  /** Same kind and tint as its left neighbour, so drawn in the kind's alternate tone: neighbours never look alike. */
  alt: boolean
  /** Hover text. */
  title: string
}

const n = (v: number) => v.toLocaleString('en-US')
const seqsText = (s: number) => (s === 1 ? 'one sequence' : `${n(s)} sequences`)

const ATTN_NAME: Record<LayerType, string> = {
  sliding_attention: 'sliding attention',
  full_attention: 'full attention',
  linear_attention: 'linear attention',
  sparse_attention: 'sparse attention',
}

const PART_ORDER: MemoryPart[] = [
  'embedding', 'sliding_attention', 'linear_attention', 'sparse_attention', 'full_attention', 'router', 'dense_mlp',
  'experts_read', 'experts_idle', 'norms', 'lm_head',
]

function seg(part: MemoryPart, name: string, bytes: number, dtype: Dtype, title: string, idle = false): MemorySegment {
  return { part, name, bytes, kind: dtype, dtype, idle, alt: false, title }
}

/** Graph-colours one bar: a segment whose left neighbour has its kind, tint and base tone takes the alternate tone. */
function shade(segs: MemorySegment[]): MemorySegment[] {
  segs.forEach((s, j) => {
    const prev = segs[j - 1]
    s.alt = prev !== undefined && prev.kind === s.kind && prev.idle === s.idle && !prev.alt
  })
  return segs
}

/** The checkpoint weights one Network group holds: the embedding, the head, or block `target`'s weights by purpose. */
export function groupMemory(c: GptOssConfig, target: 'embed' | 'head' | number): MemorySegment[] {
  const V = c.vocab_size
  const H = c.hidden_size
  if (target === 'embed') {
    const dtype = weightDtype(c, 'embed')
    const bytes = weightBytes(dtype, V * H)
    return [seg('embedding', 'embedding', bytes, dtype,
      `Token embedding [${n(V)}, ${n(H)}]: ${fmt(bytes)} ${dtype}; a token reads one ${fmt(weightBytes(dtype, H))} row`)]
  }
  if (target === 'head') {
    const dtype = weightDtype(c, 'lm_head')
    const head = weightBytes(dtype, V * H)
    const norm = H * 2
    return shade([
      seg('norms', 'RMSNorm', norm, 'bf16', `Final RMSNorm: ${fmt(norm)} bf16`),
      seg('lm_head', 'output', head, dtype, `Output [${n(V)}, ${n(H)}]: ${fmt(head)} ${dtype}, read every token`),
    ].filter((s) => s.bytes > 0))
  }
  const i = target
  const E = c.num_local_experts
  const k = c.num_experts_per_tok
  const type = c.layer_types[i]
  const dense = i < (c.first_k_dense_replace ?? 0)
  const rows = new Map(layerMemory(c, i).rows.map((r) => [r.id, r]))
  const attn = rows.get('attention')!
  const router = rows.get('router')!
  const experts = rows.get('experts')!
  const norms = rows.get('norms')!
  const name = ATTN_NAME[type]
  const out: MemorySegment[] = [
    {
      part: type, name, bytes: attn.bytes, kind: type === 'full_attention' ? 'full' : 'sliding', dtype: attn.dtype, idle: false, alt: false,
      title: `L${i} ${name}: ${attn.label}, ${attn.note}: ${fmt(attn.bytes)} ${attn.dtype}, read every token`,
    },
    seg('router', 'router', router.bytes, router.dtype,
      `L${i} router (${router.note}): ${fmt(router.bytes)} ${router.dtype}, read every token`),
  ]
  if (dense) {
    out.push(seg('dense_mlp', 'dense MLP', experts.bytes, experts.dtype,
      `L${i} dense MLP: ${fmt(experts.bytes)} ${experts.dtype}, read every token`))
  } else {
    const idle = experts.bytes - experts.activeBytes
    out.push(
      seg('experts_read', 'experts read', experts.activeBytes, experts.dtype,
        `L${i} experts read per token (${experts.note}): ${fmt(experts.activeBytes)}`),
      seg('experts_idle', 'experts idle', idle, experts.dtype,
        `L${i} experts idle per token (${E - k} of ${E} routed experts skipped): ${fmt(idle)}`, true),
    )
  }
  out.push(seg('norms', 'RMSNorm', norms.bytes, 'bf16', `L${i} RMSNorm weights (${norms.note}): ${fmt(norms.bytes)} bf16`))
  return shade(out.filter((s) => s.bytes > 0))
}

/** Block i's KV cache (or KDA state) for `kv.seqs` sequences of `kv.ctx` tokens: runtime state, not checkpoint weights. */
export interface KvCache {
  bytes: number
  /** Colours it as its attention slab. */
  kind: 'full' | 'sliding'
  /** Hover text. */
  title: string
}

export function groupKvCache(c: GptOssConfig, i: number, kv: KvSetup): KvCache {
  const type = c.layer_types[i]
  const layer = layerKvCache(c, type, kv.ctx, { dtype: kv.dtype })
  const bytes = layer.bytes * kv.seqs
  const note =
    type === 'sliding_attention' ? `sliding: attends to the last ${n(c.sliding_window)} tokens; vLLM holds them plus one ${n(BATCHED_TOKENS)}-token batch, in ${KV_BLOCK_TOKENS}-token blocks plus one`
    : type === 'linear_attention' ? 'KDA: a fixed conv and recurrent state per head, the same at any context'
    : type === 'sparse_attention' ? 'K and V plus one index key per token'
    : c.kv_lora_rank !== undefined ? `MLA: one ${c.kv_lora_rank + (c.qk_rope_head_dim ?? 64)}-wide latent per token`
    : 'K and V for every token'
  return {
    bytes,
    kind: type === 'full_attention' ? 'full' : 'sliding',
    title: `L${i} KV cache for ${seqsText(kv.seqs)} at ${n(kv.ctx)} tokens: ${fmt(bytes)}, not in the checkpoint; ${note}. ${layer.formula}${kv.seqs > 1 ? ` × ${n(kv.seqs)} sequences` : ''} = ${fmt(bytes)}`,
  }
}

/** The whole model's KV cache for the deployment `kv`: every block's `groupKvCache` summed, coloured full when any layer is. */
export function modelKvCache(c: GptOssConfig, kv: KvSetup): KvCache {
  const opts = { dtype: kv.dtype }
  const perSeq = kvCacheBytes(c, kv.ctx, opts)
  const bytes = perSeq * kv.seqs
  const terms = [...new Set(c.layer_types)]
    .map((t) => `${c.layer_types.filter((x) => x === t).length} ${ATTN_NAME[t]} × ${fmt(layerKvCache(c, t, kv.ctx, opts).bytes)}`)
    .join(' + ')
  const max = kv.ctx === c.max_position_embeddings ? ' (max_position_embeddings)' : ''
  const many = kv.seqs > 1 ? ` per sequence; × ${n(kv.seqs)} sequences = ${fmt(bytes)}` : ''
  return {
    bytes,
    kind: c.layer_types.includes('full_attention') ? 'full' : 'sliding',
    title: `KV cache for ${seqsText(kv.seqs)} at ${n(kv.ctx)} tokens${max}, K/V in ${kv.dtype}: ${fmt(bytes)}, not in the checkpoint. ${terms} = ${fmt(perSeq)}${many}`,
  }
}

/** The whole checkpoint's weights by purpose: every group's segments summed per part. */
export function modelMemory(c: GptOssConfig): MemorySegment[] {
  const E = c.num_local_experts
  const k = c.num_experts_per_tok
  const groups = [
    groupMemory(c, 'embed'),
    ...c.layer_types.map((_, i) => groupMemory(c, i)),
    groupMemory(c, 'head'),
  ]
  const acc = new Map<MemoryPart, { first: MemorySegment; bytes: number; count: number }>()
  for (const g of groups) {
    for (const s of g) {
      const a = acc.get(s.part)
      if (a) {
        a.bytes += s.bytes
        a.count++
      } else acc.set(s.part, { first: s, bytes: s.bytes, count: 1 })
    }
  }
  const out: MemorySegment[] = []
  for (const part of PART_ORDER) {
    const a = acc.get(part)
    if (!a) continue
    const { first, bytes, count: m } = a
    const b = fmt(bytes)
    let name = first.name
    let title = first.title
    switch (part) {
      case 'sliding_attention':
      case 'linear_attention':
      case 'sparse_attention':
      case 'full_attention':
        name = `${ATTN_NAME[part]} ×${m}`
        title = `${ATTN_NAME[part]} weights in ${m} layers: ${b} ${first.dtype}, read every token`
        break
      case 'router':
        title = `Routers in ${m} MoE layers: ${b} ${first.dtype}, read every token`
        break
      case 'dense_mlp':
        title = `Dense MLP in ${m} layers: ${b} ${first.dtype}, read every token`
        break
      case 'experts_read':
        title = `Expert weights one token reads: ${k} of ${E} per MoE layer${c.num_shared_experts ? ' + shared experts' : ''}: ${b}`
        break
      case 'experts_idle':
        title = `Expert weights one token skips: ${E - k} of ${E} per MoE layer: ${b}`
        break
      case 'norms':
        title = `RMSNorm weights, 2 per layer + final: ${b} bf16`
        break
    }
    out.push({ ...first, bytes, name, title })
  }
  return shade(out)
}
