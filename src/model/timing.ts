import type { GptOssConfig } from './config'
import { KV_DTYPE_BYTES, type KvSetup } from './kvcache'
import type { Target } from './network'
import type { Flops, IoCell, LayerStage } from './stages'

/** The GPU step times assume: an H100 SXM, the H100-class card kvcache.ts's vLLM defaults are for. Dense BF16 tensor-core peak, HBM3 bandwidth. */
export const GPU = { name: 'H100 SXM', flops: 989e12, bytesPerS: 3.35e12 }

/**
 * The run-time counts a step's FLOP and cache terms grow with, in one decode step of `target` at `ctx` tokens: n keys
 * attended (a sliding layer's at most its window), t cached latents, m+1 AttnRes candidates. The ends have none.
 */
function counts(c: GptOssConfig, target: Target, ctx: number): Record<string, number> {
  if (typeof target !== 'number') return {}
  const bs = c.attn_res_block_size
  return {
    n: c.layer_types[target] === 'sliding_attention' ? Math.min(ctx, c.sliding_window) : ctx,
    t: ctx,
    '(m+1)': bs ? 1 + Math.floor(target / (bs / 2)) : 1,
  }
}

const valueOf = (f: Flops, k: Record<string, number>) => f.terms.reduce((s, [coef, sym]) => s + coef * (k[sym] ?? 0), f.fixed)

/** Bytes per activation element: bf16, as the model runs. */
const ACT_BYTES = 2
/** Cells that are the cache or recurrent state itself, whose bytes `LayerStage.cache` already counts. */
const CACHED: Record<string, true> = { kv_cache: true, V: true, C: true, S: true }

/**
 * Elements of a tensor cell, read off its shape (`[8 × 64]`, `2 × [n × 8 × 64]`, `[a], [b]`) with its counts filled in;
 * a value that is no shape (`0 … 201087`), or a shape over a count it has no value for, adds none.
 */
function elements(cell: IoCell, k: Record<string, number>): number {
  return cell.value.split(', ').reduce((sum, part) => {
    const m = /^(?:(\d+) × )?\[(.+)\]$/.exec(part)
    if (!m) return sum
    const dims = m[2].split(' × ').map((d) => (/^\d+$/.test(d) ? Number(d) : k[d]))
    return dims.some((d) => d === undefined) ? sum : sum + Number(m[1] ?? 1) * dims.reduce((a, b) => a * b, 1)
  }, 0)
}

/**
 * A step's time in ms within one decode step of `kv.seqs` sequences at `kv.ctx` tokens on `GPU`, by the roofline: the
 * longer of its FLOPs at peak and its bytes at full bandwidth. Bytes: the weights it reads, once for the whole batch
 * (each sequence's own routed experts or embedding row, up to the whole tensor), plus per sequence what its cache gives
 * the step and the activations it reads and writes, in bf16. Kernel launches and overlap between steps are left out, so
 * it is a lower bound.
 */
export function stageMs(c: GptOssConfig, target: Target, s: LayerStage, kv: KvSetup): number {
  const k = counts(c, target, kv.ctx)
  const flops = valueOf(s.flops, k) * kv.seqs
  const weights = Math.min(s.totals.bytes, s.readBytes * kv.seqs)
  const cache = valueOf(s.cache.elems, k) * KV_DTYPE_BYTES[kv.dtype] + s.cache.stateBytes
  const acts = [...s.inputs, ...s.outputs].reduce((sum, cell) => (CACHED[cell.name] ? sum : sum + elements(cell, k)), 0) * ACT_BYTES
  return Math.max(flops / GPU.flops, (weights + (cache + acts) * kv.seqs) / GPU.bytesPerS) * 1e3
}

/** A step's share of its group's time, to two significant figures (`42%`, `4.2%`, `0.042%`); `<0.01%` below that. */
export const formatShare = (part: number, whole: number) => {
  const pct = (part / whole) * 100
  return pct < 0.01 ? '<0.01%' : `${pct.toLocaleString('en-US', { maximumSignificantDigits: 2 })}%`
}
