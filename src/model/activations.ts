import type { KvDtype } from './kvcache'
import { ropeRow, type RopeSpec } from './rope'
import { hashSeed, mulberry32 } from './routing'
import type { StageIO } from './stages'

/**
 * Stand-in activations for the inspector's layer cards. The app runs no layers, so every tensor a step takes or gives
 * is drawn from seeded values: Gaussian per token, with a few channels per tensor much larger than the rest (as in real
 * hidden states), so one tensor's strips look alike across tokens. A tensor keeps its values from the step that gives
 * it to every step that takes it. RoPE's outputs alone are exact: its seeded inputs turned to each token's position.
 */

/** Per-token sizes the stage shapes leave as symbols: n, t (tokens so far), m (block sums). */
export type Symbols = Record<string, number>

/** One token's shape `value` (as `stages` writes it) for all `T` tokens: T leads every bracketed tensor, `2 × [n × 64]` → `2 × [T × n × 64]`. */
export const withTokens = (value: string, T: number) => value.replaceAll('[', `[${T} × `)

/**
 * Element type of the activation `label`, as the diagram captions it: ids int64, cached K/V, latents and index keys in
 * the deployment's KV dtype, Kimi's KDA recurrent state fp32, everything else bf16.
 */
export function activationDtype(label: string, kvDtype: KvDtype): string {
  if (/ids$|^Selected blocks/.test(label)) return 'int64'
  if (/recurrent state/i.test(label)) return 'fp32'
  if (/cache/i.test(label)) return kvDtype
  return 'bf16'
}

/**
 * Number of values in one token's tensor of shape `value`, as `stages` writes it: `[a × b]`, `k × [..]`, sums of those,
 * symbols from `sym` and `n/128`-style block counts (rounded up).
 */
export function shapeSize(value: string, sym: Symbols): number {
  const tokens = value.match(/\d+|[A-Za-z]\w*|[×+/[\]]/g) ?? []
  let at = 0
  const fail = (): never => {
    throw new Error(`unreadable shape ${value}`)
  }
  const factor = (): number => {
    const tok = tokens[at++] ?? fail()
    if (tok === '[') {
      const v = expr()
      if (tokens[at++] !== ']') fail()
      return v
    }
    if (/^\d+$/.test(tok)) return Number(tok)
    return sym[tok] ?? fail()
  }
  // `n/128` is a count of blocks: it binds tighter than ×, so `4 × n/128` is 4 × ⌈n/128⌉.
  const blocks = (): number => {
    let v = factor()
    while (tokens[at] === '/') {
      at++
      v = Math.ceil(v / factor())
    }
    return v
  }
  const term = (): number => {
    let v = blocks()
    while (tokens[at] === '×') {
      at++
      v *= blocks()
    }
    return v
  }
  const expr = (): number => {
    let v = term()
    while (tokens[at] === '+') {
      at++
      v += term()
    }
    return v
  }
  const v = expr()
  if (at !== tokens.length) fail()
  return v
}

/** One step's tensors as keys. */
export interface StageKeys {
  inputs: string[]
  outputs: string[]
}

export interface ScopeTensors {
  steps: StageKeys[]
  /** RoPE outputs by key: the key they were turned from and how. */
  sources: Map<string, { from: string; rope: RopeSpec }>
}

/**
 * Each step's inputs and outputs as keys naming one tensor of `scope` (a layer, the head): an input takes the key of the
 * latest step that gave a tensor of its label (or the scope's input, before any did). A view step's outputs keep their
 * inputs' keys: a reshape, so the same values. A RoPE step's outputs get new keys, recorded as turned from their inputs.
 */
export function tensorKeys(stages: StageIO[], scope: string): ScopeTensors {
  const given = new Map<string, string>()
  const sources: ScopeTensors['sources'] = new Map()
  const steps = stages.map((s, i): StageKeys => {
    const inputs = s.inputs.map((c) => given.get(c.label) ?? `${scope}:in:${c.label}`)
    const d = s.derive
    const outputs = s.outputs.map((c, j) => (d?.kind === 'view' ? inputs[j] : `${scope}:${i}:${c.label}`))
    if (d?.kind === 'rope') outputs.forEach((o, j) => sources.set(o, { from: inputs[j], rope: d.rope }))
    s.outputs.forEach((c, j) => given.set(c.label, outputs[j]))
    return { inputs, outputs }
  })
  return { steps, sources }
}

/** Token k's values of tensor `key`: seeded, or for a RoPE output its source's values turned to position k. */
export function activationRow(key: string, label: string, k: number, tokenId: number, size: number, sources: ScopeTensors['sources']): Float32Array {
  const src = sources.get(key)
  if (src) return ropeRow(activationRow(src.from, label, k, tokenId, size, sources), k, src.rope)
  return illustrativeRow(key, label, `${k}:${tokenId}`, size)
}

/** Most values one strip draws (its 230 bars are min…max over ~4 each); a bigger tensor shows this many, standing for all of it. */
export const SAMPLE_MAX = 1024

/** Tensors that are never negative: probabilities, gates, scores after a sigmoid, ids. */
const NON_NEGATIVE = /weights|Expert scores|strength|Decay|ids|Selected/

/** Token `token`'s values of tensor `key` (label `label`, `size` values), at most `SAMPLE_MAX` of them. */
export function illustrativeRow(key: string, label: string, token: string, size: number): Float32Array {
  const n = Math.min(size, SAMPLE_MAX)
  // The tensor's own channel profile, shared by every token: about one channel in 100 runs 3× larger.
  const prof = mulberry32(hashSeed(key))
  const rng = mulberry32(hashSeed(`${key}:${token}`))
  const abs = NON_NEGATIVE.test(label)
  const out = new Float32Array(n)
  // Box–Muller: each pair of uniforms gives two Gaussians.
  for (let i = 0; i < n; i += 2) {
    const r = Math.sqrt(-2 * Math.log(1 - rng()))
    const a = 2 * Math.PI * rng()
    out[i] = r * Math.cos(a)
    if (i + 1 < n) out[i + 1] = r * Math.sin(a)
  }
  for (let i = 0; i < n; i++) {
    const v = out[i] * (prof() < 0.01 ? 3 : 1)
    out[i] = abs ? Math.abs(v) : v
  }
  return out
}
