import { cached, decodeFloats, locate, readBytes, tensorNames, type Located, type TensorNames } from './checkpoint'

/**
 * Real rows of a layer's weights for the inspector's charts: find how the checkpoint stores a tensor the app names
 * (`TensorSpec`), pick a few rows of it, and fetch and dequantize only those rows by HTTP range.
 */

/** How the checkpoint stores one of the app's tensors. */
export type WeightSource =
  /** One tensor: BF16 / F32 as is, or F8_E4M3 with an E8M0 scale per block (`scale`, MXFP8). */
  | { kind: 'tensor'; name: string; scale?: string }
  /** gpt-oss MXFP4 experts stacked in one tensor: `blocks` [E, rows, groups, 16] packed fp4 pairs, `scales` [E, rows, groups] E8M0. */
  | { kind: 'blocks'; blocks: string; scales: string }
  /** One tensor set per expert (compressed-tensors): `${head}${e}.${leaf}.weight_packed`, `.weight_scale` (+ `.weight_global_scale`). */
  | { kind: 'experts'; head: string; leaf: string }

/** Where the decoder's tensors live: at the top of plain checkpoints, or inside a multimodal model's `language_model`. */
const MODEL_PREFIXES = ['', 'language_model.']

/** The app's layer module names that a checkpoint spells differently (Kimi-K3's MoE and AttnRes). */
const ALIASES: [RegExp, string][] = [
  [/^attn_res_/, 'self_attention_res_'],
  [/^mlp\.fc_latent_down\./, 'block_sparse_moe.routed_expert_down_proj.'],
  [/^mlp\.fc_latent_up\./, 'block_sparse_moe.routed_expert_up_proj.'],
  [/^mlp\.latent_out_norm\./, 'block_sparse_moe.routed_expert_norm.'],
  [/^mlp\.(gate\.|shared_experts\.|experts\.)/, 'block_sparse_moe.$1'],
]

/** How the checkpoint stores the app's tensor `specName` (`model.layers.<i>.<module>…`, `model.norm.weight`, `lm_head.weight`), or undefined. */
export function resolveWeight(names: TensorNames, specName: string): WeightSource | undefined {
  const layer = /^(model\.layers\.\d+\.)(.+)$/.exec(specName)
  const spellings = layer
    ? [layer[2], ...ALIASES.filter(([re]) => re.test(layer[2])).map(([re, to]) => layer[2].replace(re, to))].map((s) => layer[1] + s)
    : [specName]
  for (const prefix of MODEL_PREFIXES) {
    for (const s of spellings) {
      const n = prefix + s
      if (names.has(n)) return { kind: 'tensor', name: n, ...(names.has(`${n}_scale_inv`) && { scale: `${n}_scale_inv` }) }
      if (names.has(`${n}_blocks`) && names.has(`${n}_scales`)) return { kind: 'blocks', blocks: `${n}_blocks`, scales: `${n}_scales` }
      const m = /^(.*\.experts\.)(\w+)$/.exec(n)
      if (m && names.has(`${m[1]}0.${m[2]}.weight_packed`)) return { kind: 'experts', head: m[1], leaf: m[2] }
    }
  }
  return undefined
}

/** One strip of a weight chart: a row of the tensor (of routed expert `expert`, for expert weights), labelled. */
export interface RowPick {
  label: string
  expert?: number
  row: number
}

/** Matrices show this many rows, spread evenly; expert weights, row 0 of up to this many routed experts. */
export const PICKS = 4

/**
 * The strips to draw for a tensor of `rows` rows: the whole vector when it has one row; else `PICKS` rows spread evenly.
 * Expert weights (`experts` given) show row 0 of each of the first `PICKS` routed experts.
 */
export function pickRows(rows: number, experts?: readonly number[]): RowPick[] {
  if (experts) return experts.slice(0, PICKS).map((e) => ({ label: `E${e}`, expert: e, row: 0 }))
  if (rows <= 1) return [{ label: '', row: 0 }]
  const n = Math.min(PICKS, rows)
  return Array.from({ length: n }, (_, k) => {
    const row = Math.floor((k * rows) / n)
    return { label: `[${row}]`, row }
  })
}

/** The app's stacked expert tensors (and their biases): first axis = expert. Shared experts are ordinary matrices. */
export const isExpertTensor = (specName: string) => /\.experts\./.test(specName)

/** E8M0: a bare exponent byte, 2^(b − 127). */
export const e8m0 = (b: number) => 2 ** (b - 127)

/** FP8 E4M3 (fn): sign, 4 exponent bits (bias 7), 3 mantissa bits; no infinities, S.1111.111 is NaN. */
export function e4m3(b: number): number {
  const sign = b & 0x80 ? -1 : 1
  const exp = (b >> 3) & 15
  const man = b & 7
  if (exp === 15 && man === 7) return NaN
  return exp === 0 ? sign * (man / 8) * 2 ** -6 : sign * (1 + man / 8) * 2 ** (exp - 7)
}

/** FP4 E2M1 by nibble. */
const FP4 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6]

/** Packed fp4 pairs (low nibble first) times one scale per `block` values. */
export function dequantFp4(packed: Uint8Array, scales: ArrayLike<number>, block: number): Float32Array {
  const out = new Float32Array(packed.length * 2)
  for (let i = 0; i < packed.length; i++) {
    const b = packed[i]
    const k = scales[Math.floor((2 * i) / block)]
    out[2 * i] = FP4[b & 15] * k
    out[2 * i + 1] = FP4[b >> 4] * k
  }
  return out
}

/** FP8 E4M3 bytes times one scale per `block` values. */
export function dequantFp8(data: Uint8Array, scales: ArrayLike<number>, block: number): Float32Array {
  return Float32Array.from(data, (b, i) => e4m3(b) * scales[Math.floor(i / block)])
}

const BYTES: Record<string, number> = { F32: 4, BF16: 2, F16: 2, F8_E4M3: 1 }
const product = (dims: number[]) => dims.reduce((a, b) => a * b, 1)

/** A weight laid out for row reads: per expert (when `experts`), `rows` rows of `cols` values. */
export interface WeightView {
  source: WeightSource
  experts: boolean
  rows: number
  cols: number
}

const views = new Map<string, Promise<WeightView>>()
const rowCache = new Map<string, Promise<Float32Array>>()

/** How tensor `specName` (as `TensorSpec.name`) is stored and how its rows run, from the checkpoint's index and headers. */
export function loadWeightView(repo: string, specName: string): Promise<WeightView> {
  return cached(views, `${repo}:${specName}`, async () => {
    const names = await tensorNames(repo)
    const source = resolveWeight(names, specName)
    if (!source) throw new Error(`no ${specName} in ${repo}`)
    if (source.kind === 'blocks') {
      const [, rows, groups, pair] = (await locate(repo, source.blocks)).shape
      return { source, experts: true, rows, cols: groups * pair * 2 }
    }
    if (source.kind === 'experts') {
      const [rows, half] = (await locate(repo, `${source.head}0.${source.leaf}.weight_packed`)).shape
      return { source, experts: true, rows, cols: half * 2 }
    }
    const { shape } = await locate(repo, source.name)
    const experts = isExpertTensor(specName)
    // An expert tensor's first axis is the expert; a stacked bias [E, X] is one row per expert.
    const dims = experts ? shape.slice(1) : shape
    return dims.length <= 1
      ? { source, experts, rows: 1, cols: dims[0] ?? 1 }
      : { source, experts, rows: dims[0], cols: product(dims.slice(1)) }
  })
}

/** Row `pick` of the weight, dequantized to floats; fetched once. */
export function loadWeightRow(repo: string, view: WeightView, pick: RowPick): Promise<Float32Array> {
  const { source, rows, cols } = view
  const at = (pick.expert ?? 0) * rows + pick.row
  const key = `${repo}:${JSON.stringify(source)}:${pick.expert ?? ''}:${pick.row}`
  return cached(rowCache, key, async () => {
    if (source.kind === 'blocks') {
      const [blocks, scales] = await Promise.all([locate(repo, source.blocks), locate(repo, source.scales)])
      const groups = cols / 32
      const [data, s] = await Promise.all([readBytes(blocks, at * groups * 16, groups * 16), readBytes(scales, at * groups, groups)])
      return dequantFp4(new Uint8Array(data), Array.from(new Uint8Array(s), e8m0), 32)
    }
    if (source.kind === 'experts') {
      const base = `${source.head}${pick.expert ?? 0}.${source.leaf}.`
      const [packed, scale] = await Promise.all([locate(repo, `${base}weight_packed`), locate(repo, `${base}weight_scale`)])
      const scaleCols = scale.shape[1]
      const [data, s] = await Promise.all([
        readBytes(packed, pick.row * (cols / 2), cols / 2),
        readBytes(scale, pick.row * scaleCols, scaleCols),
      ])
      const block = cols / scaleCols
      if (scale.dtype === 'U8') return dequantFp4(new Uint8Array(data), Array.from(new Uint8Array(s), e8m0), block)
      if (scale.dtype !== 'F8_E4M3') throw new Error(`${scale.name}: scale dtype ${scale.dtype} not supported`)
      // NVFP4: an fp8 scale per block, over the tensor's one global scale.
      const global = await locate(repo, `${base}weight_global_scale`)
      const g = decodeFloats(global.dtype, await readBytes(global, 0, BYTES[global.dtype]))[0]
      return dequantFp4(new Uint8Array(data), Array.from(new Uint8Array(s), (b) => e4m3(b) / g), block)
    }
    const t: Located = await locate(repo, source.name)
    const size = BYTES[t.dtype]
    if (!size) throw new Error(`${t.name}: dtype ${t.dtype} not supported`)
    const data = await readBytes(t, at * cols * size, cols * size)
    if (t.dtype !== 'F8_E4M3') return decodeFloats(t.dtype, data)
    if (!source.scale) throw new Error(`${t.name}: F8_E4M3 without a scale tensor`)
    const scale = await locate(repo, source.scale)
    const scaleCols = scale.shape[1]
    const s = await readBytes(scale, at * scaleCols, scaleCols)
    return dequantFp8(new Uint8Array(data), Array.from(new Uint8Array(s), e8m0), cols / scaleCols)
  })
}
