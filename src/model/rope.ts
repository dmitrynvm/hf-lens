import type { GptOssConfig } from './config'

/** RoPE on one tensor of heads: each head's first `rotated` channels turned in pairs, the rest passed through. */
export interface RopeSpec {
  headDim: number
  rotated: number
  /** One frequency per pair (rotated / 2 of them); a pair at position p turns by p · invFreq[i]. */
  invFreq: number[]
  /** Factor on the turned channels (YaRN's attention factor; 1 otherwise). */
  scale: number
  /** 'half': channel i pairs with i + rotated/2 (HF rotate_half). 'interleaved': 2i with 2i+1. */
  pairing: 'half' | 'interleaved'
}

/** The RoPE `c` applies to heads of `head.headDim` channels: plain, or YaRN as transformers' `_compute_yarn_parameters`. */
export function ropeSpec(c: GptOssConfig, head: { headDim: number; rotated: number; pairing: RopeSpec['pairing'] }): RopeSpec {
  const dim = head.rotated
  const base = c.rope_theta
  const half = dim / 2
  const extrap = Array.from({ length: half }, (_, i) => base ** (-2 * i / dim))
  const rs = c.rope_scaling
  if (rs.rope_type !== 'yarn') return { ...head, invFreq: extrap, scale: 1 }
  const { factor, original_max_position_embeddings: orig, beta_fast, beta_slow } = rs
  const corr = (n: number) => dim * Math.log(orig / (n * 2 * Math.PI)) / (2 * Math.log(base))
  let low = corr(beta_fast)
  let high = corr(beta_slow)
  if (rs.truncate ?? true) {
    low = Math.floor(low)
    high = Math.ceil(high)
  }
  low = Math.max(low, 0)
  high = Math.min(high, dim - 1)
  const span = (high === low ? high + 0.001 : high) - low
  const invFreq = extrap.map((e, i) => {
    const f = 1 - Math.min(Math.max((i - low) / span, 0), 1)
    return (e / factor) * (1 - f) + e * f
  })
  return { ...head, invFreq, scale: 0.1 * Math.log(factor) + 1 }
}

/** `x` with RoPE at position `pos`: every whole head of `spec.headDim` channels turned; any trailing partial head copied. */
export function ropeRow(x: Float32Array, pos: number, spec: RopeSpec): Float32Array {
  const { headDim, rotated, invFreq, scale, pairing } = spec
  const out = Float32Array.from(x)
  const half = rotated / 2
  const heads = Math.floor(x.length / headDim)
  for (let h = 0; h < heads; h++) {
    const o = h * headDim
    for (let i = 0; i < half; i++) {
      const th = pos * invFreq[i]
      const cos = Math.cos(th)
      const sin = Math.sin(th)
      const ia = o + (pairing === 'half' ? i : 2 * i)
      const ib = o + (pairing === 'half' ? i + half : 2 * i + 1)
      const a = x[ia]
      const b = x[ib]
      out[ia] = (a * cos - b * sin) * scale
      out[ib] = (b * cos + a * sin) * scale
    }
  }
  return out
}
