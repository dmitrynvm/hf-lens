import type { GptOssConfig, LayerType } from './config'

const BF16_BYTES = 2
const FP32_BYTES = 4
/** Tokens per vLLM KV block (`--block-size`, 16 by default). */
export const KV_BLOCK_TOKENS = 16
/** Tokens one vLLM step schedules (`--max-num-batched-tokens`, 8,192 for `vllm serve` on an H100-class GPU); a sliding layer keeps one batch beyond its window. */
export const BATCHED_TOKENS = 8192
const n = (v: number) => v.toLocaleString('en-US')

/** KV cache element formats, as vLLM `--kv-cache-dtype` auto (bf16) or fp8. */
export const KV_DTYPES = ['bf16', 'fp8'] as const
export type KvDtype = (typeof KV_DTYPES)[number]
export const KV_DTYPE_BYTES: Record<KvDtype, number> = { bf16: 2, fp8: 1 }

/** Sequences whose KV cache is held at once, as the Controls slider steps them (vLLM `--max-num-seqs`, default 256). */
export const SEQ_STOPS: readonly number[] = [1, 2, 4, 8, 16, 32, 64, 128, 256]

/** How a deployment sizes the KV cache: tokens per sequence, element format, sequences held at once. */
export interface KvSetup { ctx: number; dtype: KvDtype; seqs: number }

/** One layer's cache for one sequence, and the multiplication its bytes come from. */
export interface LayerKv { bytes: number; formula: string }

/** fp8 when the checkpoint's `kv_cache_scheme` declares 8 bits; bf16 otherwise (no scheme, or null). */
export function defaultKvDtype(c: GptOssConfig): KvDtype {
  return c.quantization_config.kv_cache_scheme?.num_bits === 8 ? 'fp8' : 'bf16'
}

export interface KvCacheOptions {
  /** KV heads per layer; pass num_attention_heads to model plain multi-head attention. */
  kvHeads?: number
  /** When false, sliding layers cache the full context like full-attention layers. */
  useSliding?: boolean
  /** Element format of cached K, V, MLA latents and index keys; bf16 by default. The KDA state keeps its own formats: bf16 conv, fp32 recurrent. */
  dtype?: KvDtype
}

/**
 * K+V (or KDA state / MLA latent) cache of one layer for one sequence of `ctx` tokens, with the formula it comes from.
 * MiniMax sparse attention caches K/V for every token plus one index key.
 */
export function layerKvCache(c: GptOssConfig, type: LayerType, ctx: number, opts: KvCacheOptions = {}): LayerKv {
  const { kvHeads = c.num_key_value_heads, useSliding = true, dtype = 'bf16' } = opts
  const e = KV_DTYPE_BYTES[dtype]
  const elem = `${e} B ${dtype}`
  const kvDims = `2 (K, V) × ${n(kvHeads)} KV heads × ${n(c.head_dim)} dims`
  const gqa = (tokens: number): LayerKv => ({
    bytes: 2 * kvHeads * c.head_dim * e * tokens,
    formula: `${kvDims} × ${elem} × ${n(tokens)} tokens`,
  })
  if (type === 'sparse_attention') {
    const idx = c.index_head_dim ?? 0
    return { bytes: (2 * kvHeads * c.head_dim + idx) * e * ctx, formula: `(${kvDims} + ${n(idx)} index dims) × ${elem} × ${n(ctx)} tokens` }
  }
  if (type === 'linear_attention' && useSliding) {
    const slots = (c.short_conv_kernel_size ?? 4) - 1
    const h = c.num_attention_heads
    const d = c.head_dim
    return {
      bytes: 3 * h * d * slots * BF16_BYTES + h * d * d * FP32_BYTES,
      formula: `3 convs × ${n(h)} heads × ${n(d)} dims × ${slots} slots × ${BF16_BYTES} B bf16 + ${n(h)} heads × ${n(d)} × ${n(d)} dims × ${FP32_BYTES} B fp32 state`,
    }
  }
  if (type === 'full_attention' && c.kv_lora_rank !== undefined && useSliding && opts.kvHeads === undefined) {
    const rope = c.qk_rope_head_dim ?? 64
    return { bytes: (c.kv_lora_rank + rope) * e * ctx, formula: `(${n(c.kv_lora_rank)} latent + ${n(rope)} RoPE) dims × ${elem} × ${n(ctx)} tokens` }
  }
  if (useSliding && type === 'sliding_attention') {
    const held = Math.min(c.sliding_window - 1 + BATCHED_TOKENS, ctx)
    return gqa((Math.ceil(held / KV_BLOCK_TOKENS) + 1) * KV_BLOCK_TOKENS)
  }
  return gqa(ctx)
}

/** K+V cache for one sequence of `ctx` tokens across all layers, in `opts.dtype` (bf16 by default). */
export function kvCacheBytes(c: GptOssConfig, ctx: number, opts: KvCacheOptions = {}): number {
  return c.layer_types.reduce((sum, t) => sum + layerKvCache(c, t, ctx, opts).bytes, 0)
}

/** The contexts the Controls slider steps through: powers of two from 1K below `max`, then `max` (the model's longest). */
export function contextStops(max: number): number[] {
  const stops: number[] = []
  for (let t = 1024; t < max; t *= 2) stops.push(t)
  stops.push(max)
  return stops
}
