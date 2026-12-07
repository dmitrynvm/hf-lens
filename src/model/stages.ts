import { isMiniMax, type GptOssConfig } from './config'
import { ropeSpec, type RopeSpec } from './rope'
import { ffnModule, globalTensors, layerTensors, tensorBytes, tensorParams, type TensorSpec } from './tensors'

/**
 * The Layer Inspector's steps, one per op the diagram draws: a decoder layer in execution order, or the embedding or
 * head, each with the tensors it takes in and gives out for one token (caches and recurrent state included), what it
 * computes and the weights it reads. Each step also carries its FLOPs and weight totals for the layer's cost. FLOPs
 * count a multiply-add as 2 and include only the terms that matter: matrix products, attention over the cache, and
 * the element-wise passes of norms and adds.
 */

/** A labelled value shown as one cell: a tensor with its shape, or a number. */
export interface Cell {
  label: string
  value: string
}

/** A tensor a step takes or gives: also the variable its code reads or assigns it as (`hidden_states`, `q, k`, `kv_cache`). */
export interface IoCell extends Cell {
  name: string
}

/** FLOPs per token: a fixed part plus parts that grow with a count only known at run time (n, t, m+1). */
export interface Flops {
  fixed: number
  terms: [coef: number, symbol: string][]
}

interface WeightTotals {
  params: number
  /** Parameters one token uses: all but the routed experts it skips. */
  active: number
  bytes: number
  activeBytes: number
}

/** A weight as a cell, with the tensor it names, so the inspector can read its rows from the checkpoint. */
export interface WeightCell extends Cell {
  tensor: TensorSpec
}

/** One row of a step's symbol table: a symbol or operator of its formula, what it is, its domain, what its code calls it, and its element type. */
export interface FormulaVar {
  /** The symbol as the formula writes it, in TeX. */
  sym: string
  /** Its meaning: what the symbol is, in a few words: `hidden size`, `context extension factor`. */
  def: string
  /** Its domain in general form, in TeX: `\mathbb{R}^{d}`, `\mathbb{N}`, `(0, 1)^{k}`. */
  domain: string
  /** What the code calls it: a variable, a checkpoint tensor, a config field or an expression over config fields. */
  code: string
  /** The model's value of a scalar (a config field, a literal, a derived constant); none for a tensor. */
  value?: string
  /** Element type: an activation's or stored weight's dtype, `int`/`float` for a config value; `KV_CACHE_DTYPE` for a cached tensor; `—` for an operator. */
  dtype: string
}

/** The `dtype` of a cached tensor: the deployment's KV cache dtype, which the inspector fills in. */
export const KV_CACHE_DTYPE = 'kv-cache'

export interface StageIO {
  inputs: IoCell[]
  outputs: IoCell[]
  /** The step as a formula, in TeX for KaTeX: what it computes, shown before the code. */
  math: string
  /** Every symbol of `math` with its domain, the code's name for it and its element type, shown after the code. */
  vars: FormulaVar[]
  /** What the step computes, line by line, in terms of the checkpoint's tensors. */
  code: string[]
  /** Weight tensors the step reads, as stored in the checkpoint. */
  weights: WeightCell[]
  /** How each output j follows exactly from input j: a reshape keeps the values; RoPE turns them by position. */
  derive?: { kind: 'view' } | { kind: 'rope'; rope: RopeSpec }
}

export type StageKind = 'attnres' | 'norm' | 'attention' | 'residual' | 'ffn' | 'embed' | 'head'

/** What a step reads of one sequence's cache in a decode step: KV-cache elements (in the deployment's KV dtype), fixed or growing with the keys it scans, counted as `Flops` are; and recurrent-state bytes it reads and writes back. */
export interface CacheReads {
  elems: Flops
  stateBytes: number
}

export interface LayerStage extends StageIO {
  kind: StageKind
  title: string
  flops: Flops
  totals: WeightTotals
  /** Weight bytes one token reads: its active weights, or one row of a table it gathers from. */
  readBytes: number
  cache: CacheReads
}

const shape = (...d: (number | string)[]) => `[${d.join(' × ')}]`

const si = (n: number) => (n >= 1e9 ? `${(n / 1e9).toFixed(2)} G` : n >= 1e6 ? `${(n / 1e6).toFixed(2)} M` : n >= 1e3 ? `${(n / 1e3).toFixed(2)} K` : `${n} `)

export function formatFlops(f: Flops): string {
  const parts = [...(f.fixed > 0 || f.terms.length === 0 ? [`${si(f.fixed)}FLOP`] : []), ...f.terms.map(([coef, sym]) => `${si(coef)}FLOP × ${sym}`)]
  return `≈ ${parts.join(' + ')}`
}

export function sumFlops(fs: Flops[]): Flops {
  const terms = new Map<string, number>()
  for (const f of fs) for (const [coef, sym] of f.terms) terms.set(sym, (terms.get(sym) ?? 0) + coef)
  return { fixed: fs.reduce((a, f) => a + f.fixed, 0), terms: [...terms].map(([sym, coef]) => [coef, sym]) }
}

const flops = (fixed: number, ...terms: [number, string][]): Flops => ({ fixed, terms })

/** A tensor as a cell: its checkpoint name, stored shape and dtype. */
const weightCell = (t: TensorSpec, prefix: string): WeightCell => ({ label: t.name.slice(prefix.length), value: `${shape(...t.shape)} ${t.dtype}`, tensor: t })

/** Share of a tensor one token reads: routed experts are stacked on their first axis, k of E are used. */
const activeShare = (c: GptOssConfig, t: TensorSpec, prefix: string) =>
  /^(mlp|block_sparse_moe)\.experts\./.test(t.name.slice(prefix.length)) ? c.num_experts_per_tok / c.num_local_experts : 1

interface Weights extends WeightTotals {
  cells: WeightCell[]
}

function weights(c: GptOssConfig, tensors: TensorSpec[], prefix: string): Weights {
  let params = 0, active = 0, bytes = 0, activeBytes = 0
  for (const t of tensors) {
    const share = activeShare(c, t, prefix)
    params += tensorParams(t)
    active += tensorParams(t) * share
    bytes += tensorBytes(t)
    activeBytes += tensorBytes(t) * share
  }
  return { cells: tensors.map((t) => weightCell(t, prefix)), params, active, bytes, activeBytes }
}

const totals = ({ params, active, bytes, activeBytes }: Weights): WeightTotals => ({ params, active, bytes, activeBytes })

/** `x * rsqrt(mean(x²) + eps) * weight` on a named vector. */
const rmsLine = (c: GptOssConfig, out: string, inp: string, weight: string) =>
  `${out} = ${inp} * rsqrt(${inp}.pow(2).mean() + ${c.rms_norm_eps.toExponential()}) * ${weight}`

/** A step's formula: one line, or several left-aligned ones. */
const tex = (...rows: string[]) => (rows.length === 1 ? rows[0] : `\\begin{aligned}${rows.map((r) => `&${r}`).join(' \\\\ ')}\\end{aligned}`)

/** A code name inside a formula: upright, underscores escaped. */
const tv = (name: string) => `\\mathrm{${name.replace(/_/g, '\\_')}}`

/** A real space of the given dimensions, in TeX. */
const Rn = (...dims: string[]) => String.raw`\mathbb{R}^{${dims.join(String.raw` \times `)}}`
const NAT = String.raw`\mathbb{N}`
const POS = String.raw`\mathbb{R}_{>0}`
/** An open unit interval to a power: probabilities, gates, decays. */
const unit = (dims: string) => String.raw`(0, 1)^{${dims}}`

/** A table row; activations are bf16 unless told otherwise. */
const sv = (sym: string, def: string, domain: string, code: string, dtype = 'bf16'): FormulaVar => ({ sym, def, domain, code, dtype })

/** A scalar row: the code's expression for it and the model's value. */
const scalar = (sym: string, def: string, domain: string, code: string, value: number | string, dtype: string): FormulaVar =>
  ({ sym, def, domain, code, value: String(value), dtype })

/** A model constant the formula names by symbol: its config field and value, an int on `\mathbb{N}`, a float otherwise. */
const cv = (sym: string, def: string, field: string, value: number | string, domain = NAT): FormulaVar =>
  scalar(sym, def, domain, field, value, domain === NAT ? 'int' : 'float')

/** ε, as the RMSNorm code line writes it. */
const epsVar = (c: GptOssConfig) => cv(String.raw`\varepsilon`, 'small constant that keeps the division finite', 'rms_norm_eps', c.rms_norm_eps.toExponential(), POS)

/** RMSNorm of a d-vector `inp` into `out`, scaled coordinate by coordinate by the trained weights γ. */
const rmsTex = (out: string, inp: string) =>
  String.raw`${out} = \dfrac{${inp}}{\sqrt{\frac{1}{d} \sum_{i=1}^{d} ${inp}_i^2 + \varepsilon}} \odot \gamma`

/** The symbols of `rmsTex('x', 'h')`: `h` is the code's `inp`, γ the norm's weight tensor. */
const rmsVars = (c: GptOssConfig, inp: string, gamma: FormulaVar): FormulaVar[] =>
  [
    sv('x', 'normalised hidden state', Rn('d'), 'x'), sv('h', 'hidden state, the input', Rn('d'), inp), gamma,
    cv('d', 'hidden size, channels per token', 'hidden_size', c.hidden_size), epsVar(c),
  ]

/** What γ of `rmsTex` is, in its table. */
const gammaDef = 'trained norm weights, one per coordinate'

/** The FFN activation `h = act(g) ⊙ ψ(u)` as `actLines` defines it. */
function actTex(c: GptOssConfig, h: string, g: string, u: string): string {
  if (c.hidden_act === 'swigluoai') {
    return String.raw`${h} = \min(${g}, a)\, \sigma\big(\alpha \min(${g}, a)\big) \odot \big(\operatorname{clip}(${u}, -a, a) + 1\big)`
  }
  if (c.hidden_act === 'situ') {
    const lb = c.activation_situ_linear_beta
    const psi = lb === undefined ? u : String.raw`\beta_u \tanh(${u} / \beta_u)`
    return String.raw`${h} = \beta \tanh(${g} / \beta)\, \sigma(${g}) \odot ${psi}`
  }
  return String.raw`${h} = \operatorname{SiLU}(${g}) \odot ${u}`
}

/** The constants `actTex` names, with where the code takes them from. */
function actVars(c: GptOssConfig): FormulaVar[] {
  if (c.hidden_act === 'swigluoai') {
    return [
      cv('a', 'clamp limit of both branches', 'swiglu_limit', c.swiglu_limit, POS),
      c.swiglu_alpha === undefined
        ? scalar(String.raw`\alpha`, 'slope of the sigmoid gate', POS, '—', 1.702, 'float')
        : cv(String.raw`\alpha`, 'slope of the sigmoid gate', 'swiglu_alpha', c.swiglu_alpha, POS),
    ]
  }
  if (c.hidden_act === 'situ') {
    const lb = c.activation_situ_linear_beta
    return [
      c.activation_situ_beta === undefined
        ? scalar(String.raw`\beta`, 'soft cap of the gate', POS, '—', 1, 'float')
        : cv(String.raw`\beta`, 'soft cap of the gate', 'activation_situ_beta', c.activation_situ_beta, POS),
      ...(lb === undefined ? [] : [cv(String.raw`\beta_u`, 'soft cap of the up branch', 'activation_situ_linear_beta', lb, POS)]),
    ]
  }
  return []
}

/** RoPE as a rotation of each channel pair at position m, read off the step's spec; `names` are the tensors it turns. */
function ropeTex(c: GptOssConfig, spec: RopeSpec, names: string): string {
  const yarn = c.rope_scaling.rope_type === 'yarn'
  const trunc = c.rope_scaling.truncate ?? true
  const [a, b] = spec.pairing === 'half' ? ['i', 'i + d/2'] : ['2i', '2i+1']
  const lo = trunc ? String.raw`\lfloor i(\beta_{\mathrm{fast}}) \rfloor` : String.raw`i(\beta_{\mathrm{fast}})`
  const hi = trunc ? String.raw`\lceil i(\beta_{\mathrm{slow}}) \rceil` : String.raw`i(\beta_{\mathrm{slow}})`
  return tex(
    String.raw`\begin{pmatrix} \tilde u_{${a}} \\ \tilde u_{${b}} \end{pmatrix} = ${yarn ? '\\mu ' : ''}\begin{pmatrix} \cos m\omega_i & -\sin m\omega_i \\ \sin m\omega_i & \cos m\omega_i \end{pmatrix} \begin{pmatrix} u_{${a}} \\ u_{${b}} \end{pmatrix}, \quad u \in \{${names}\},\ i < d/2`,
    ...(yarn
      ? [
          String.raw`\omega_i = (1 - \rho_i)\, \frac{\theta^{-2i/d}}{s} + \rho_i\, \theta^{-2i/d}, \quad \mu = 0.1 \ln s + 1`,
          String.raw`\rho_i = 1 - \operatorname{clip}\Big(\frac{i - i_{\mathrm{lo}}}{i_{\mathrm{hi}} - i_{\mathrm{lo}}},\ 0,\ 1\Big), \quad i(\beta) = \frac{d \ln\big(L_0 / (2\pi\beta)\big)}{2 \ln \theta}`,
          String.raw`i_{\mathrm{lo}} = \max\big(0,\ ${lo}\big), \quad i_{\mathrm{hi}} = \min\big(d - 1,\ ${hi}\big)`,
        ]
      : [String.raw`\omega_i = \theta^{-2i/d}`]),
    ...(spec.rotated < spec.headDim ? [String.raw`\tilde u_j = u_j \quad (d \le j < d_h)`] : []),
  )
}

/**
 * The symbols of `ropeTex`: the turned tensors, the position, the frequencies (and YaRN's terms, by the names
 * transformers' `_compute_yarn_parameters` gives them), the rotated width `d` read from config field `dField`.
 */
function ropeVars(c: GptOssConfig, spec: RopeSpec, tensors: FormulaVar[], dField: string): FormulaVar[] {
  const rs = c.rope_scaling
  const trunc = rs.truncate ?? true
  const yarn = rs.rope_type === 'yarn'
    ? [
        scalar(String.raw`\mu`, 'YaRN attention factor, scales the rotated q and k', POS, 'attention_scaling', +spec.scale.toFixed(4), 'float'),
        sv(String.raw`\rho`, 'per-pair blend: 1 keeps the original frequency, 0 slows it by s', String.raw`[0, 1]^{d/2}`, 'inv_freq_extrapolation_factor', 'fp32'),
        sv(String.raw`i_{\mathrm{lo}}, i_{\mathrm{hi}}`, 'channel pairs where the blend ramps from 1 to 0', trunc ? NAT : String.raw`\mathbb{R}_{\ge 0}`, 'low, high', trunc ? 'int' : 'float'),
        cv('s', 'context extension factor', 'rope_scaling.factor', rs.factor, String.raw`\mathbb{R}_{\ge 1}`),
        cv('L_0', 'context length the model was trained at', 'rope_scaling.original_max_position_embeddings', rs.original_max_position_embeddings),
        cv(String.raw`\beta_{\mathrm{fast}}`, 'rotations per L_0 above which a pair keeps its frequency', 'rope_scaling.beta_fast', rs.beta_fast, POS),
        cv(String.raw`\beta_{\mathrm{slow}}`, 'rotations per L_0 below which a pair is fully slowed', 'rope_scaling.beta_slow', rs.beta_slow, POS),
      ]
    : []
  return [
    ...tensors,
    sv('m', 'position of the token in the sequence', NAT, 'position', 'int64'),
    sv(String.raw`\omega`, 'rotation frequency of each channel pair', Rn('d/2'), 'inv_freq', 'fp32'),
    cv('d', 'rotated channels per head', dField, spec.rotated),
    ...(spec.rotated < spec.headDim ? [cv('d_h', 'channels per head', 'head_dim', spec.headDim)] : []),
    cv(String.raw`\theta`, 'RoPE base: sets the slowest frequency', 'rope_theta', c.rope_theta, POS),
    ...yarn,
  ]
}

/** The FFN activation as named lambdas, so the expert lines can call `act` (and `psi` for Kimi's bounded or MiniMax's clamped up branch). */
function actLines(c: GptOssConfig): string[] {
  if (c.hidden_act === 'swigluoai') {
    const L = c.swiglu_limit
    const alpha = c.swiglu_alpha ?? 1.702
    return [
      `act = lambda g: g.clamp(max=${L}) * sigmoid(${alpha} * g.clamp(max=${L}))`,
      `psi = lambda u: u.clamp(-${L}, ${L}) + 1`,
    ]
  }
  if (c.hidden_act === 'situ') {
    const b = c.activation_situ_beta ?? 1
    const lb = c.activation_situ_linear_beta
    return [
      `act = lambda g: ${b} * tanh(g / ${b}) * sigmoid(g)`,
      lb === undefined ? 'psi = lambda u: u' : `psi = lambda u: ${lb} * tanh(u / ${lb})`,
    ]
  }
  return ['act, psi = silu, lambda u: u']
}

const NONE: Weights = { cells: [], params: 0, active: 0, bytes: 0, activeBytes: 0 }

/** The element-wise (Hadamard) product, explained in the table of every formula that writes it. */
const odotVar: FormulaVar = {
  sym: String.raw`\odot`,
  def: 'element-wise product',
  domain: String.raw`\mathbb{R}^{n} \times \mathbb{R}^{n} \to \mathbb{R}^{n}`,
  code: '*',
  dtype: '—',
}

const NO_CACHE: CacheReads = { elems: { fixed: 0, terms: [] }, stateBytes: 0 }

/** One formula per line: each `, \quad` that joins two formulas on a row starts a new row of the left-aligned block (`tex`'s, or one made for a single-row formula). */
const oneFormulaPerLine = (math: string) => {
  if (!/,\s*\\quad/.test(math)) return math
  const body = math.startsWith('\\begin{aligned}') && math.endsWith('\\end{aligned}') ? math.slice('\\begin{aligned}'.length, -'\\end{aligned}'.length) : `&${math}`
  return `\\begin{aligned}${body.replace(/,\s*\\quad\s*/g, ' \\\\ &')}\\end{aligned}`
}

const stage = (kind: StageKind, title: string, inputs: IoCell[], outputs: IoCell[], math: string, vars: FormulaVar[], code: string[], w: Weights, f: Flops, cache = NO_CACHE, readBytes = w.activeBytes): LayerStage =>
  ({ kind, title, inputs, outputs, math: oneFormulaPerLine(math), vars: math.includes(String.raw`\odot`) ? [...vars, odotVar] : vars, code, weights: w.cells, flops: f, totals: totals(w), readBytes, cache })

/** A layer's weights under `model.layers.i.` whose names start with any of `starts`. */
type Take = (...starts: string[]) => Weights

/** A weight row: tensor `name` of the layer, typed as stored; `code` is how the step indexes it (`mlp.experts.w1[e]`). */
const weightVarOf = (take: Take) => (sym: string, def: string, domain: string, name: string, code = name): FormulaVar => {
  const cell = take(name).cells.find((t) => t.label === name)
  if (!cell) throw new Error(`no tensor ${name}`)
  return sv(sym, def, domain, code, cell.tensor.dtype)
}

/** One sublayer op of `kind`: FLOPs 2 per weight it reads plus `extra`; `cache`, what it reads of the sequence's cache. */
const opOf = (kind: StageKind) =>
  (title: string, inputs: IoCell[], outputs: IoCell[], math: string, vars: FormulaVar[], code: string[], w: Weights = NONE, extra: Flops = flops(0), cache = NO_CACHE): LayerStage =>
    stage(kind, title, inputs, outputs, math, vars, code, w, flops(2 * w.active + extra.fixed, ...extra.terms), cache)

/** Cache reads of KV elements only: `fixed` plus `terms`. */
const kvReads = (fixed: number, ...terms: [number, string][]): CacheReads => ({ elems: flops(fixed, ...terms), stateBytes: 0 })

/** The attention ops of layer i, as the diagram draws them; `x` is the normalised hidden state they read. */
function attentionOps(c: GptOssConfig, i: number, take: Take, x: IoCell): LayerStage[] {
  const op = opOf('attention')
  const H = c.hidden_size
  const nh = c.num_attention_heads
  const dH = c.head_dim
  const nKv = c.num_key_value_heads
  const r = nh / nKv
  const type = c.layer_types[i] ?? 'full_attention'
  const kimi = c.routed_expert_hidden_size !== undefined
  const output: IoCell = { name: 'attn_out', label: 'Attention output', value: shape(H) }
  const wv = weightVarOf(take)
  const dVar = cv('d', 'hidden size, channels per token', 'hidden_size', H)
  const nhVar = cv('n_h', 'query heads', 'num_attention_heads', nh)
  const nkvVar = cv('n_{kv}', 'key/value heads', 'num_key_value_heads', nKv)
  const dhVar = cv('d_h', 'channels per head', 'head_dim', dH)
  const xVar = sv('x', 'normalised hidden state', Rn('d'), 'x')
  const outVar = sv(tv('attn_out'), 'attention output, added to the residual stream', Rn('d'), 'attn_out')
  /** r and the head map g of the GQA formulas, where query heads share K/V heads. */
  const groupVars = r > 1
    ? [
        sv('g', 'K/V head that query head h reads', String.raw`\{0, \dots, n_h - 1\} \to \{0, \dots, n_{kv} - 1\}`, 'h // r', 'int'),
        scalar('r', 'query heads per K/V head', NAT, 'num_attention_heads // num_key_value_heads', r, 'int'),
      ]
    : []
  /** The scored query as the Scoring step's code reads it: grouped by K/V head, or one head per K/V head. */
  const qScored = sv('q', r > 1 ? 'queries, grouped by the K/V head they read' : 'queries', r > 1 ? Rn('n_{kv}', 'r', 'd_h') : Rn('n_h', 'd_h'), 'q')
  const oVar = (dv: string) => sv('o', 'head outputs', Rn('n_h', dv), 'o')
  const sVar = (keys: string) => sv('s', 'attention scores, one per head and key', Rn('n_h', keys), 's')
  const pVar = (keys: string) => sv('p', 'attention weights, summing to 1 over the keys', unit(String.raw`n_h \times ${keys}`), 'p')
  const qkv = (kv: number): IoCell[] => [
    { name: 'q', label: 'Query', value: shape(nh * dH) },
    { name: 'k', label: 'Key', value: shape(kv * dH) },
    { name: 'v', label: 'Value', value: shape(kv * dH) },
  ]
  /** q, k, v split into heads as they leave the projection. */
  const qkvSplit = (kv: number): IoCell[] => [
    { name: 'q', label: 'Query', value: shape(nh, dH) },
    { name: 'k', label: 'Key', value: shape(kv, dH) },
    { name: 'v', label: 'Value', value: shape(kv, dH) },
  ]
  /** The RoPE step over (q, k) → (rq, rk), with how it turns each; `names` are q and k as the formula writes them, `tensors` their table rows, `dField` the config field of the rotated width. */
  const rope = (inputs: IoCell[], outputs: IoCell[], names: string, tensors: FormulaVar[], dField: string, code: string[], spec: RopeSpec): LayerStage =>
    ({ ...op('Positional encoding', inputs, outputs, ropeTex(c, spec, names), ropeVars(c, spec, tensors, dField), code), derive: { kind: 'rope', rope: spec } })
  /** q, k, v as projections of x, with their head shapes. */
  const projTex = (kv: string, bias = false) => {
    const bb = (n: string) => (bias ? ` + b_${n}` : '')
    return tex(
      String.raw`q = W_Q\, x${bb('Q')}, \quad k = W_K\, x${bb('K')}, \quad v = W_V\, x${bb('V')}`,
      String.raw`q \in \mathbb{R}^{n_h \times d_h}, \quad k, v \in \mathbb{R}^{${kv} \times d_h}`,
    )
  }
  /** The symbols of `projTex(kv, bias)`. */
  const projVars = (kv: 'n_h' | 'n_{kv}', bias = false): FormulaVar[] => {
    const b = (sym: string, def: string, dims: string, name: string) => (bias ? [wv(sym, def, Rn(dims), name)] : [])
    return [
      xVar,
      sv('q', 'queries: what each head looks for', Rn('n_h', 'd_h'), 'q'),
      sv('k, v', 'keys: what a token offers; values: what it passes on', Rn(kv, 'd_h'), 'k, v'),
      wv('W_Q', 'query projection', Rn('n_h d_h', 'd'), 'self_attn.q_proj.weight'),
      ...b('b_Q', 'query bias', 'n_h d_h', 'self_attn.q_proj.bias'),
      wv('W_K', 'key projection', Rn(`${kv} d_h`, 'd'), 'self_attn.k_proj.weight'),
      ...b('b_K', 'key bias', `${kv} d_h`, 'self_attn.k_proj.bias'),
      wv('W_V', 'value projection', Rn(`${kv} d_h`, 'd'), 'self_attn.v_proj.weight'),
      ...b('b_V', 'value bias', `${kv} d_h`, 'self_attn.v_proj.bias'),
      nhVar, ...(kv === 'n_h' ? [] : [nkvVar]), dhVar, dVar,
    ]
  }
  /** The symbols of O_proj: the concatenated head outputs of width `dv` mapped back to d. */
  const oProjVars = (dv: string, dvVar: FormulaVar, bias = false): FormulaVar[] => [
    oVar(dv),
    wv('W_O', 'output projection, mixes the heads back to d', Rn('d', `n_h ${dv}`), 'self_attn.o_proj.weight'),
    ...(bias ? [wv('b_O', 'output bias', Rn('d'), 'self_attn.o_proj.bias')] : []),
    outVar, nhVar, dvVar, dVar,
  ]
  /** The K/V head query head h reads. */
  const kvOf = r > 1 ? 'g(h)' : 'h'
  const kvOfDef = r > 1 ? String.raw`, \quad g(h) = \lfloor h / r \rfloor` : ''
  /** The head outputs concatenated in head order, 0-based as g(h) and the Grouping step count them. */
  const concat = String.raw`[o_0; \dots; o_{n_h - 1}]`
  const qkvW = () => take('self_attn.q_proj.', 'self_attn.k_proj.', 'self_attn.v_proj.')
  // Grouped-query attention as its own step: a view regrouping the rotated query heads by the K/V head they share,
  // so Q·Kᵀ scores each group against one K/V head. None when every query head has its own K/V head.
  const grouped: IoCell = { name: 'q', label: 'Query grouped by K/V head', value: shape(nKv, r, dH) }
  const gqa = (q: IoCell): LayerStage[] => (r > 1
    ? [{
        ...op('Grouping', [q], [grouped], tex(
          String.raw`\text{(1)}\quad Q = \begin{bmatrix} Q_0 \\ \vdots \\ Q_{n_{kv}-1} \end{bmatrix}, \quad Q_j = \begin{bmatrix} q_{rj} \\ \vdots \\ q_{rj+r-1} \end{bmatrix} \in \mathbb{R}^{r \times d_h}`,
          String.raw`\text{(2)}\quad g(h) = \lfloor h / r \rfloor, \quad h = r\,g(h) + (h \bmod r)`,
          String.raw`\text{(3)}\quad q_{j,i} = q_{rj+i}, \quad j < n_{kv},\ i < r`,
          String.raw`\text{(4)}\quad q \in \mathbb{R}^{n_h \times d_h} \;\mapsto\; q \in \mathbb{R}^{n_{kv} \times r \times d_h}`,
          String.raw`\text{(5)}\quad \mathcal{G}_j = \{\, h : \lfloor h / r \rfloor = j \,\} = \{rj, \dots, rj + r - 1\}, \quad r = n_h / n_{kv}`,
        ), [
          sv('q', 'rotated queries, one row per head', Rn('n_h', 'd_h'), 'q'),
          sv('Q', 'the same queries stacked by K/V head', Rn('n_{kv}', 'r', 'd_h'), `q.view(${nKv}, ${r}, ${dH})`),
          sv('Q_j', 'the r query heads that read K/V head j', Rn('r', 'd_h'), 'q[j]'),
          sv('q_{j,i}', 'query head i of group j', Rn('d_h'), 'q[j, i]'),
          sv(String.raw`\mathcal{G}_j`, 'indices of the query heads in group j', String.raw`\{0, \dots, n_h - 1\}^{r}`, `range(${r} * j, ${r} * j + ${r})`, 'int'),
          ...groupVars, nhVar, nkvVar, dhVar,
        ], [`q = q.view(${nKv}, ${r}, ${dH})`]),
        derive: { kind: 'view' },
      }]
    : [])
  /** The query Q·Kᵀ reads: grouped by the Grouping step, or still flat (one K/V head per query head) and viewed in place. */
  const scored = (q: IoCell) => (r > 1 ? { cell: grouped, expr: 'q' } : { cell: q, expr: `q.view(${nKv}, ${r}, ${dH})` })

  if (isMiniMax(c)) {
    const nI = c.index_n_heads ?? 0
    const dI = c.index_head_dim ?? 0
    const B = c.index_block_size ?? 128
    const topk = c.index_topk_blocks ?? 1
    const R = c.rotary_dim ?? dH
    const [q, k, v] = qkvSplit(nKv)
    const nq: IoCell = { name: 'q', label: 'Normalised query', value: shape(nh, dH) }
    const nk: IoCell = { name: 'k', label: 'Normalised key', value: shape(nKv, dH) }
    const rq: IoCell = { name: 'q', label: 'Rotated query', value: shape(nh, dH) }
    const rk: IoCell = { name: 'k', label: 'Rotated key', value: shape(nKv, dH) }
    const iq: IoCell = { name: 'iq', label: 'Index query', value: shape(nI, dI) }
    const ik: IoCell = { name: 'ik', label: 'Index key', value: shape(dI) }
    const blocks: IoCell = { name: 'blocks', label: 'Block scores', value: shape(nI, `n/${B}`) }
    const sel: IoCell = { name: 'sel', label: 'Selected blocks', value: shape(nI, topk) }
    const s: IoCell = { name: 's', label: 'Scores', value: shape(nKv, r, topk * B) }
    const gathered: IoCell = { name: 'Vs', label: 'Gathered values', value: shape(nKv, topk * B, dH) }
    const p: IoCell = { name: 'p', label: 'Attention weights', value: shape(nKv, r, topk * B) }
    const o: IoCell = { name: 'o', label: 'Head outputs', value: shape(nh * dH) }
    // The main attention reads at most topk·B keys; the index scores every key.
    const read = flops(2 * nh * dH * topk * B)
    /** The keys a query reads: the selected blocks. */
    const keptKeys = String.raw`\textstyle\bigcup_{b \in \mathrm{sel}} B_b`
    const nIVar = cv('n_I', 'index heads', 'index_n_heads', nI)
    const dIVar = cv('d_I', 'channels per index head', 'index_head_dim', dI)
    const BVar = cv('B', 'keys per block', 'index_block_size', B)
    const KVar = cv(String.raw`k_{\mathrm{sel}}`, 'blocks each index head keeps', 'index_topk_blocks', topk)
    const iqVar = sv(tv('iq'), 'index queries', Rn('n_I', 'd_I'), 'iq')
    const blocksVar = sv(tv('blocks'), 'relevance of each key block to each index head', Rn('n_I', String.raw`\lceil n/B \rceil`), 'blocks')
    const selVar = sv(tv('sel'), 'ids of the kept blocks', String.raw`\{0, \dots, \lceil n/B \rceil - 1\}^{n_I \times k_{\mathrm{sel}}}`, 'sel', 'int64')
    const nVar = sv('n', 'tokens so far, cached keys', NAT, 'K.shape[1]', 'int')
    const KVVar = sv('K, V', 'cached keys and values of every token so far', Rn('n_{kv}', 'n', 'd_h'), 'K, V', KV_CACHE_DTYPE)
    return [
      op('Projection', [x], [q, k, v], projTex('n_{kv}'), projVars('n_{kv}'), [
        `q = (x @ self_attn.q_proj.weight.T).view(${nh}, ${dH})`,
        `k = (x @ self_attn.k_proj.weight.T).view(${nKv}, ${dH})`,
        `v = (x @ self_attn.v_proj.weight.T).view(${nKv}, ${dH})`,
      ], qkvW()),
      op('QK-Norm', [q, k], [nq, nk], String.raw`q_h \leftarrow \operatorname{RMSNorm}(q_h) \odot \gamma_q, \quad k_j \leftarrow \operatorname{RMSNorm}(k_j) \odot \gamma_k`, [
        sv('q', 'queries', Rn('n_h', 'd_h'), 'q'), sv('k', 'keys', Rn('n_{kv}', 'd_h'), 'k'),
        wv(String.raw`\gamma_q`, 'trained weights, one per coordinate: after normalising, query coordinate i is multiplied by γ_q,i', Rn('d_h'), 'self_attn.q_norm.weight'),
        wv(String.raw`\gamma_k`, 'trained weights, one per coordinate: after normalising, key coordinate i is multiplied by γ_k,i', Rn('d_h'), 'self_attn.k_norm.weight'),
        nhVar, nkvVar, dhVar,
      ], [
        'q, k = rmsnorm(q, self_attn.q_norm.weight), rmsnorm(k, self_attn.k_norm.weight)',
      ], take('self_attn.q_norm.', 'self_attn.k_norm.')),
      rope([nq, nk], [rq, rk], 'q, k', [sv('q', 'queries', Rn('n_h', 'd_h'), 'q'), sv('k', 'keys', Rn('n_{kv}', 'd_h'), 'k')],
        c.rotary_dim === undefined ? 'head_dim' : 'rotary_dim', [`q, k = rope(q, position, dims=${R}), rope(k, position, dims=${R})`],
        ropeSpec(c, { headDim: dH, rotated: R, pairing: 'half' })),
      op('Index q·k', [x], [iq, ik], tex(
        String.raw`${tv('iq')}_j = \operatorname{RoPE}\big(\operatorname{RMSNorm}((W_{iq}\, x)_j)\big), \quad j < n_I`,
        String.raw`${tv('ik')} = \operatorname{RoPE}\big(\operatorname{RMSNorm}(W_{ik}\, x)\big) \in \mathbb{R}^{d_I}`,
      ), [
        xVar, iqVar, sv(tv('ik'), 'index key, shared by the index heads', Rn('d_I'), 'ik'),
        wv('W_{iq}', 'index query projection', Rn('n_I d_I', 'd'), 'self_attn.index_q_proj.weight'),
        wv('W_{ik}', 'index key projection', Rn('d_I', 'd'), 'self_attn.index_k_proj.weight'),
        nIVar, dIVar, dVar,
      ], [
        `iq = rope(rmsnorm((x @ self_attn.index_q_proj.weight.T).view(${nI}, ${dI}), self_attn.index_q_norm.weight), position, dims=${R})`,
        `ik = rope(rmsnorm(x @ self_attn.index_k_proj.weight.T, self_attn.index_k_norm.weight), position, dims=${R})`,
      ], take('self_attn.index_q_proj.', 'self_attn.index_k_proj.', 'self_attn.index_q_norm.', 'self_attn.index_k_norm.')),
      op('Block scores', [
        iq, ik, rk, v,
        { name: 'kv_cache', label: 'KV cache + index keys, n = all tokens so far', value: `2 × ${shape('n', nKv, dH)} + ${shape('n', dI)}` },
      ], [blocks, { name: 'kv_cache[-1]', label: 'Appended to KV cache and index keys', value: `2 × ${shape(nKv, dH)} + ${shape(dI)}` }],
      String.raw`${tv('blocks')}_{j,b} = \max_{t \in B_b} ${tv('iq')}_j \cdot ${tv('IK')}_t, \quad B_b = \{Bb, \dots, Bb + B - 1\}`, [
        blocksVar, iqVar, sv(tv('IK'), 'cached index keys of every token so far', Rn('n', 'd_I'), 'IK', KV_CACHE_DTYPE), BVar, nVar, nIVar, dIVar,
      ], [
        'K, V, IK = kv_cache.update(k, v, ik)',
        `blocks = (iq @ IK.T).view(${nI}, -1, ${B}).amax(-1)`,
      ], NONE, flops(0, [2 * nI * dI, 'n']), kvReads(0, [dI, 'n'])),
      op('TopK', [blocks], [sel], String.raw`${tv('sel')}_j = \operatorname{arg\,top}_{k_{\mathrm{sel}}}\ ${tv('blocks')}_{j,b}, \quad \text{the current block always kept}`,
        [selVar, blocksVar, KVar, BVar, nIVar], [`sel = keep_local(blocks).topk(${topk}).indices`]),
      ...gqa(rq),
      op('Scoring', [scored(rq).cell, sel], [s, gathered], String.raw`s_{h,t} = \frac{q_h \cdot K_{${kvOf},t}}{\sqrt{d_h}}, \quad t \in ${keptKeys}${kvOfDef}`, [
        sVar(String.raw`k_{\mathrm{sel}} B`), qScored, KVVar, selVar, nVar, KVar, BVar, ...groupVars, nhVar, nkvVar, dhVar,
      ], [
        'Ks, Vs = gather_blocks(K, sel), gather_blocks(V, sel)',
        `s = ${scored(rq).expr} @ Ks.transpose(1, 2) / sqrt(${dH})`,
      ], NONE, read, kvReads(nKv * dH * topk * B)),
      op('Softmax', [s], [p], String.raw`p_{h,t} = \frac{e^{s_{h,t}}}{\sum_{t'} e^{s_{h,t'}}}`, [pVar(String.raw`k_{\mathrm{sel}} B`), sVar(String.raw`k_{\mathrm{sel}} B`), nhVar, KVar, BVar], ['p = softmax(s, -1)']),
      op('P·V', [p, gathered], [o], String.raw`o_h = \sum_{t \in ${keptKeys}} p_{h,t}\, V_{${kvOf},t}${kvOfDef}`, [
        oVar('d_h'), pVar(String.raw`k_{\mathrm{sel}} B`), KVVar, selVar, KVar, BVar, ...groupVars, nhVar, nkvVar, dhVar,
      ], [`o = (p @ Vs).reshape(${nh * dH})`], NONE, read, kvReads(nKv * dH * topk * B)),
      op('O_proj', [o], [output], String.raw`${tv('attn_out')} = W_O\, ${concat}`, oProjVars('d_h', dhVar), ['attn_out = o @ self_attn.o_proj.weight.T'], take('self_attn.o_proj.')),
    ]
  }

  if (kimi && type === 'linear_attention') {
    const P = nh * dH
    const state = shape(nh, dH, dH)
    const [q, k, v] = qkv(nh)
    const conv: IoCell = { name: 'q, k, v', label: 'Query, key, value', value: `3 × ${shape(nh, dH)}` }
    const qkNorm: IoCell = { name: 'q, k', label: 'Normalised query and key', value: `2 × ${shape(nh, dH)}` }
    const alpha: IoCell = { name: 'alpha', label: 'Decay α', value: shape(nh, dH) }
    const beta: IoCell = { name: 'beta', label: 'Write strength β', value: shape(nh) }
    const o: IoCell = { name: 'o', label: 'Head outputs', value: shape(nh, dH) }
    const gated: IoCell = { name: 'o', label: 'Gated head outputs', value: shape(nh, dH) }
    const proj = (n: string) => `${n} = x @ self_attn.${n}_proj.weight.T`
    const convLine = (n: string) => `${n} = silu(conv1d(${n}, self_attn.${n}_conv1d.weight)).view(${nh}, ${dH})`
    const heads = (code: string, def: string) => sv(code, def, Rn('n_h', 'd_h'), code)
    const alphaVar = sv(String.raw`\alpha`, 'per-channel decay of the state', unit(String.raw`n_h \times d_h`), 'alpha')
    const betaVar = sv(String.raw`\beta`, 'per-head write strength', unit('n_h'), 'beta')
    return [
      op('Projection', [x], [q, k, v], projTex('n_h'), projVars('n_h'), [proj('q'), proj('k'), proj('v')], qkvW()),
      op('Conv·SiLU', [q, k, v], [conv],
        String.raw`u_t \leftarrow \operatorname{SiLU}\Big(\sum_{\tau=0}^{L-1} w_\tau \odot u_{t-\tau}\Big), \quad u \in \{q, k, v\}`, [
          heads('q, k, v', 'queries, keys and values, each convolved over the last L tokens'),
          wv('w', 'per-channel convolution taps', Rn('n_h d_h', 'L'), 'self_attn.q_conv1d.weight', 'self_attn.{q,k,v}_conv1d.weight'),
          cv('L', 'convolution length in tokens', 'short_conv_kernel_size', c.short_conv_kernel_size ?? 4), nhVar, dhVar,
        ],
        [convLine('q'), convLine('k'), convLine('v')],
        take('self_attn.q_conv1d.', 'self_attn.k_conv1d.', 'self_attn.v_conv1d.')),
      op('L2Norm', [conv], [qkNorm], String.raw`q_h \leftarrow \frac{q_h}{\lVert q_h \rVert_2}, \quad k_h \leftarrow \frac{k_h}{\lVert k_h \rVert_2}`,
        [heads('q, k', 'queries and keys, scaled to unit length per head'), nhVar, dhVar], ['q, k = l2norm(q, -1), l2norm(k, -1)']),
      op('Decay α', [x], [alpha], tex(
        String.raw`f = W_{fb} W_{fa}\, x`,
        String.raw`\alpha = \exp\big(-e^{A_{\log}} \odot \operatorname{softplus}(f + b_{dt})\big) \in (0, 1)^{n_h \times d_h}`,
      ), [
        xVar, sv('f', 'decay logits before the softplus', Rn('n_h d_h'), 'f'), alphaVar,
        wv('W_{fa}', 'decay projection, down to d_h', Rn('d_h', 'd'), 'self_attn.f_a_proj.weight'),
        wv('W_{fb}', 'decay projection, up to every head', Rn('n_h d_h', 'd_h'), 'self_attn.f_b_proj.weight'),
        wv(String.raw`A_{\log}`, 'log of the per-head decay rate', Rn('n_h'), 'self_attn.A_log'),
        wv('b_{dt}', 'decay bias per channel', Rn('n_h d_h'), 'self_attn.dt_bias'),
        nhVar, dhVar, dVar,
      ], [
        'f = (x @ self_attn.f_a_proj.weight.T) @ self_attn.f_b_proj.weight.T',
        `alpha = decay(f.view(${nh}, ${dH}), self_attn.A_log, self_attn.dt_bias)`,
      ], take('self_attn.f_a_proj.', 'self_attn.f_b_proj.', 'self_attn.A_log', 'self_attn.dt_bias')),
      op('Sigmoid β', [x], [beta], String.raw`\beta = \sigma(W_b\, x) \in (0, 1)^{n_h}`, [
        betaVar, xVar, wv('W_b', 'write-strength projection', Rn('n_h', 'd'), 'self_attn.b_proj.weight'), nhVar, dVar,
      ], ['beta = sigmoid(x @ self_attn.b_proj.weight.T)'], take('self_attn.b_proj.')),
      // Per head: decay the state, read it with k, rank-1 update, write k vᵀ, read out with q: about 9·dH² FLOPs.
      op('Delta rule', [qkNorm, { name: 'v', label: 'Value', value: shape(nh, dH) }, alpha, beta, { name: 'S', label: 'Recurrent state, per head', value: state }],
        [o, { name: 'S', label: 'Updated recurrent state', value: state }], tex(
          String.raw`S_h \leftarrow \operatorname{Diag}(\alpha_h)\, S_h`,
          String.raw`S_h \leftarrow S_h + \beta_h\, k_h \big(v_h - S_h^{\top} k_h\big)^{\top}`,
          String.raw`o_h = S_h^{\top} q_h`,
        ), [
          sv('S', 'recurrent state per head, a d_h × d_h key-to-value map', Rn('n_h', 'd_h', 'd_h'), 'S', 'fp32'),
          heads('q, k, v', 'queries, keys and values'), alphaVar, betaVar, heads('o', 'head outputs read from the state'), nhVar, dhVar,
        ], [
          'S = alpha[..., None] * S',
          "S = S + einsum('hk,hv->hkv', beta[:, None] * k, v - einsum('hk,hkv->hv', k, S))",
          "o = einsum('hk,hkv->hv', q, S)",
        ], NONE, flops(9 * dH * dH * nh), { elems: flops(0), stateBytes: 2 * nh * dH * dH * 4 }),
      op('Norm·Gate', [o, x], [gated], String.raw`o_h \leftarrow \operatorname{RMSNorm}(o_h) \odot \sigma(W_G\, x)_h`, [
        heads('o', 'head outputs'), xVar, wv('W_G', 'output gate projection', Rn('n_h d_h', 'd'), 'self_attn.g_proj.weight'), nhVar, dhVar, dVar,
      ], [
        `o = rmsnorm(o, self_attn.o_norm.weight) * sigmoid(x @ self_attn.g_proj.weight.T).view(${nh}, ${dH})`,
      ], take('self_attn.o_norm.', 'self_attn.g_proj.')),
      op('O_proj', [gated], [output], String.raw`${tv('attn_out')} = W_O\, ${concat}`, oProjVars('d_h', dhVar),
        [`attn_out = o.reshape(${P}) @ self_attn.o_proj.weight.T`], take('self_attn.o_proj.')),
    ]
  }

  if (kimi) {
    const kv = c.kv_lora_rank ?? 512
    const dn = c.qk_nope_head_dim ?? 128
    const dr = c.qk_rope_head_dim ?? 64
    const dv = c.v_head_dim ?? dH
    const latent = kv + dr
    const qR = c.q_lora_rank ?? 1536
    const qa: IoCell = { name: 'q_a', label: 'Query latent', value: shape(qR) }
    const qNope: IoCell = { name: 'q_nope', label: 'Query, no-RoPE part', value: shape(nh, dn) }
    const qPe: IoCell = { name: 'q_pe', label: 'Query, RoPE part', value: shape(nh, dr) }
    const ckv: IoCell = { name: 'c', label: 'KV latent', value: shape(kv) }
    const kPe: IoCell = { name: 'k_pe', label: 'Key, RoPE part', value: shape(dr) }
    const mapsShape = dn === dv ? `2 × ${shape(nh, dn, kv)}` : `${shape(nh, dn, kv)}, ${shape(nh, dv, kv)}`
    const rqPe: IoCell = { name: 'q_pe', label: 'Rotated query part', value: shape(nh, dr) }
    const rkPe: IoCell = { name: 'k_pe', label: 'Rotated key part', value: shape(dr) }
    const s: IoCell = { name: 's', label: 'Scores', value: shape(nh, 't') }
    const p: IoCell = { name: 'p', label: 'Attention weights', value: shape(nh, 't') }
    const o: IoCell = { name: 'o', label: 'Head outputs', value: shape(nh, dv) }
    const gated: IoCell = { name: 'o', label: 'Gated head outputs', value: shape(nh, dv) }
    const gate = c.mla_use_output_gate
    const dqVar = cv('d_q', 'width of the query latent', 'q_lora_rank', qR)
    const dnVar = cv('d_n', 'no-RoPE channels per query/key head', 'qk_nope_head_dim', dn)
    const drVar = cv('d_r', 'RoPE channels per query/key head', 'qk_rope_head_dim', dr)
    const dvVar = cv('d_v', 'value channels per head', c.v_head_dim === undefined ? 'head_dim' : 'v_head_dim', dv)
    const dcVar = cv('d_c', 'width of the cached KV latent', 'kv_lora_rank', kv)
    const qNopeVar = sv(String.raw`q^{\mathrm{nope}}`, 'query part matched against the latents', Rn('n_h', 'd_n'), 'q_nope')
    const qPeVar = sv(String.raw`q^{\mathrm{pe}}`, 'query part that carries position', Rn('n_h', 'd_r'), 'q_pe')
    const kvb = wv('W_{KVB}', 'latent-to-key/value map of every head', Rn('n_h (d_n + d_v)', 'd_c'), 'self_attn.kv_b_proj.weight')
    const ukVar = sv('W^{UK}', 'per-head latent-to-key map, absorbed into the query', Rn('n_h', 'd_n', 'd_c'), 'w_uk', kvb.dtype)
    const uvVar = sv('W^{UV}', 'per-head latent-to-value map, applied after mixing', Rn('n_h', 'd_v', 'd_c'), 'w_uv', kvb.dtype)
    const cacheVar = sv('c', 'cached KV latents of every token so far', Rn('t', 'd_c'), 'C', KV_CACHE_DTYPE)
    const tVar = sv('t', 'tokens so far, cached latents', NAT, 'C.shape[0]', 'int')
    const kPeVar = sv(String.raw`k^{\mathrm{pe}}`, 'key part that carries position, shared by all heads', Rn('d_r'), 'k_pe')
    return [
      op('Q_a', [x], [qa], String.raw`q_a = \operatorname{RMSNorm}(W_{QA}\, x) \in \mathbb{R}^{d_q}`, [
        sv('q_a', 'query latent', Rn('d_q'), 'q_a'), xVar, wv('W_{QA}', 'query down-projection', Rn('d_q', 'd'), 'self_attn.q_a_proj.weight'), dqVar, dVar,
      ], ['q_a = rmsnorm(x @ self_attn.q_a_proj.weight.T, self_attn.q_a_layernorm.weight)'], take('self_attn.q_a_')),
      op('Q_b', [qa], [qNope, qPe],
        String.raw`\big[q^{\mathrm{nope}}_h;\, q^{\mathrm{pe}}_h\big] = (W_{QB}\, q_a)_h, \quad q^{\mathrm{nope}}_h \in \mathbb{R}^{d_n},\ q^{\mathrm{pe}}_h \in \mathbb{R}^{d_r},\ h < n_h`, [
          qNopeVar, qPeVar, sv('q_a', 'query latent', Rn('d_q'), 'q_a'),
          wv('W_{QB}', 'query up-projection', Rn('n_h (d_n + d_r)', 'd_q'), 'self_attn.q_b_proj.weight'),
          nhVar, dnVar, drVar, dqVar,
        ], [
          'q = q_a @ self_attn.q_b_proj.weight.T',
          `q_nope, q_pe = q.view(${nh}, ${dn + dr}).split([${dn}, ${dr}], -1)`,
        ], take('self_attn.q_b_proj.')),
      op('KV_a', [x], [ckv, kPe], tex(
        String.raw`\big[c;\, k^{\mathrm{pe}}\big] = W_{KVA}\, x, \quad c \in \mathbb{R}^{d_c},\ k^{\mathrm{pe}} \in \mathbb{R}^{d_r}`,
        String.raw`c \leftarrow \operatorname{RMSNorm}(c)`,
      ), [
        sv('c', 'KV latent of this token', Rn('d_c'), 'c'), kPeVar, xVar,
        wv('W_{KVA}', 'KV down-projection', Rn('(d_c + d_r)', 'd'), 'self_attn.kv_a_proj_with_mqa.weight'), dcVar, drVar, dVar,
      ], [
        `c, k_pe = (x @ self_attn.kv_a_proj_with_mqa.weight.T).split([${kv}, ${dr}])`,
        'c = rmsnorm(c, self_attn.kv_a_layernorm.weight)',
      ], take('self_attn.kv_a_')),
      op('KV_b', [], [{ name: 'w_uk, w_uv', label: 'Absorbed key and value maps', value: mapsShape }],
        String.raw`\big[W^{UK}_h;\, W^{UV}_h\big] = (W_{KVB})_h, \quad W^{UK}_h \in \mathbb{R}^{d_n \times d_c},\ W^{UV}_h \in \mathbb{R}^{d_v \times d_c}`, [
          ukVar, uvVar, kvb, nhVar, dnVar, dvVar, dcVar,
        ], [
          `w_uk, w_uv = self_attn.kv_b_proj.weight.view(${nh}, ${dn + dv}, ${kv}).split([${dn}, ${dv}], 1)`,
        ], take('self_attn.kv_b_proj.')),
      rope([qPe, kPe], [rqPe, rkPe], String.raw`q^{\mathrm{pe}}, k^{\mathrm{pe}}`, [qPeVar, kPeVar], 'qk_rope_head_dim',
        ['q_pe, k_pe = rope(q_pe, position), rope(k_pe, position)'],
        ropeSpec(c, { headDim: dr, rotated: dr, pairing: 'interleaved' })),
      // With kv_b_proj absorbed into the query and output, each head scores and mixes the cached latents directly.
      op('Scoring', [qNope, rqPe, ckv, rkPe, { name: 'kv_cache', label: 'Latent KV cache, t = tokens so far', value: shape('t', latent) }],
        [s, { name: 'kv_cache[-1]', label: 'Appended to latent KV cache', value: shape(latent) }],
        String.raw`s_{h,t} = \frac{(q^{\mathrm{nope}}_h)^{\top} W^{UK}_h\, c_t + q^{\mathrm{pe}}_h \cdot k^{\mathrm{pe}}_t}{\sqrt{d_n + d_r}}`, [
          sVar('t'), qNopeVar, qPeVar, cacheVar,
          sv(String.raw`k^{\mathrm{pe}}`, 'cached position keys of every token so far', Rn('t', 'd_r'), 'K_pe', KV_CACHE_DTYPE),
          ukVar, tVar, nhVar, dnVar, drVar, dcVar,
        ], [
          'C, K_pe = kv_cache.update(c, k_pe)',
          `s = (einsum('hd,hdc,tc->ht', q_nope, w_uk, C) + q_pe @ K_pe.T) / sqrt(${dn + dr})`,
        ], NONE, flops(0, [2 * nh * latent, 't']), kvReads(0, [latent, 't'])),
      op('Softmax', [s], [p], String.raw`p_{h,t} = \frac{e^{s_{h,t}}}{\sum_{t'} e^{s_{h,t'}}}`, [pVar('t'), sVar('t'), tVar, nhVar], ['p = softmax(s, -1)']),
      op('P·V', [p, { name: 'C', label: 'Cached latents', value: shape('t', kv) }], [o], String.raw`o_h = W^{UV}_h \sum_{t} p_{h,t}\, c_t`, [
        oVar('d_v'), pVar('t'), cacheVar, uvVar, tVar, nhVar, dvVar, dcVar,
      ], ["o = einsum('ht,tc,hdc->hd', p, C, w_uv)"], NONE, flops(0, [2 * nh * kv, 't']), kvReads(0, [kv, 't'])),
      ...(gate
        ? [op('Gate', [o, x], [gated], String.raw`o_h \leftarrow o_h \odot \sigma(W_G\, x)_h`, [
            oVar('d_v'), xVar, wv('W_G', 'output gate projection', Rn('n_h d_v', 'd'), 'self_attn.g_proj.weight'), nhVar, dvVar, dVar,
          ], [`o = o * sigmoid(x @ self_attn.g_proj.weight.T).view(${nh}, ${dv})`], take('self_attn.g_proj.'))]
        : []),
      op('O_proj', [gate ? gated : o], [output], String.raw`${tv('attn_out')} = W_O\, ${concat}`, oProjVars('d_v', dvVar),
        [`attn_out = o.reshape(${nh * dv}) @ self_attn.o_proj.weight.T`], take('self_attn.o_proj.')),
    ]
  }

  const sliding = type === 'sliding_attention'
  const b = (name: string) => (c.attention_bias ? ` + self_attn.${name}_proj.bias` : '')
  const [q, k, v] = qkvSplit(nKv)
  const spec = ropeSpec(c, { headDim: dH, rotated: dH, pairing: 'half' })
  const rq: IoCell = { name: 'q', label: 'Rotated query', value: shape(nh, dH) }
  const rk: IoCell = { name: 'k', label: 'Rotated key', value: shape(nKv, dH) }
  const s: IoCell = { name: 's', label: 'Scores', value: shape(nKv, r, 'n') }
  const p: IoCell = { name: 'p', label: 'Attention weights', value: shape(nKv, r, 'n') }
  const o: IoCell = { name: 'o', label: 'Head outputs', value: shape(nh * dH) }
  // Scores q·k and the value mix, each 2·dH per key per query head.
  const perKey = flops(0, [2 * nh * dH, 'n'])
  const nVar = sv('n', sliding ? 'keys in the window: tokens so far, at most the sliding window' : 'tokens so far, cached keys', NAT, 'K.shape[1]', 'int')
  const KVVar = sv('K, V', 'cached keys and values', Rn('n_{kv}', 'n', 'd_h'), 'K, V', KV_CACHE_DTYPE)
  return [
    op('Projection', [x], [q, k, v], projTex('n_{kv}', c.attention_bias), projVars('n_{kv}', c.attention_bias), [
      `q = (x @ self_attn.q_proj.weight.T${b('q')}).view(${nh}, ${dH})`,
      `k = (x @ self_attn.k_proj.weight.T${b('k')}).view(${nKv}, ${dH})`,
      `v = (x @ self_attn.v_proj.weight.T${b('v')}).view(${nKv}, ${dH})`,
    ], qkvW()),
    rope([q, k], [rq, rk], 'q, k', [sv('q', 'queries', Rn('n_h', 'd_h'), 'q'), sv('k', 'keys', Rn('n_{kv}', 'd_h'), 'k')], 'head_dim',
      ['q, k = rope(q, position), rope(k, position)'], spec),
    ...gqa(rq),
    op('Scoring', [
      scored(rq).cell, rk, v,
      { name: 'kv_cache', label: sliding ? `KV cache, n = last ≤ ${c.sliding_window} tokens` : 'KV cache, n = all tokens so far', value: `2 × ${shape('n', nKv, dH)}` },
    ], [s, { name: 'kv_cache[-1]', label: 'Appended to KV cache', value: `2 × ${shape(nKv, dH)}` }],
    String.raw`s_{h,t} = \frac{q_h \cdot K_{${kvOf},t}}{\sqrt{d_h}}, \quad t \le n${kvOfDef}`, [
      sVar('n'), qScored, KVVar, nVar, ...groupVars, nhVar, nkvVar, dhVar,
    ], [
      'K, V = kv_cache.update(k, v)',
      `s = ${scored(rq).expr} @ K.transpose(1, 2) / sqrt(${dH})`,
    ], NONE, perKey, kvReads(0, [nKv * dH, 'n'])),
    op('Softmax', [s], [p], String.raw`p_{h,t} = \frac{e^{s_{h,t}}}{e^{\mathrm{sink}_h} + \sum_{t'} e^{s_{h,t'}}}`, [
      pVar('n'), sVar('n'), wv(String.raw`\mathrm{sink}`, 'learned sink logit per head: weight that goes to no value', Rn('n_h'), 'self_attn.sinks'), nVar, nhVar,
    ], [`p = softmax(cat([s, self_attn.sinks.view(${nKv}, ${r}, 1)], -1), -1)[..., :-1]`], take('self_attn.sinks')),
    op('P·V', [p, { name: 'V', label: 'Cached values', value: shape(nKv, 'n', dH) }], [o], String.raw`o_h = \sum_{t} p_{h,t}\, V_{${kvOf},t}${kvOfDef}`, [
      oVar('d_h'), pVar('n'), sv('V', 'cached values', Rn('n_{kv}', 'n', 'd_h'), 'V', KV_CACHE_DTYPE), nVar, ...groupVars, nhVar, nkvVar, dhVar,
    ], [`o = (p @ V).reshape(${nh * dH})`], NONE, perKey, kvReads(0, [nKv * dH, 'n'])),
    op('O_proj', [o], [output], String.raw`${tv('attn_out')} = W_O\, ${concat}${c.attention_bias ? ' + b_O' : ''}`, oProjVars('d_h', dhVar, c.attention_bias),
      [`attn_out = o @ self_attn.o_proj.weight.T${b('o')}`], take('self_attn.o_proj.')),
  ]
}

/** The FFN ops of layer i: gpt-oss MoE, Kimi latent MoE with shared experts, MiniMax MoE with a shared expert, or a dense GLU. */
function ffnOps(c: GptOssConfig, i: number, take: Take, x: IoCell): LayerStage[] {
  const m = ffnModule(c, i)
  const op = opOf('ffn')
  const H = c.hidden_size
  const E = c.num_local_experts
  const k = c.num_experts_per_tok
  const I = c.intermediate_size
  const act = c.hidden_act === 'situ' ? 'SiTU' : 'SwiGLU'
  const kimi = c.routed_expert_hidden_size !== undefined
  const wv = weightVarOf(take)
  const dVar = cv('d', 'hidden size, channels per token', 'hidden_size', H)
  const xVar = sv('x', 'normalised hidden state', Rn('d'), 'x')
  const kVar = cv('k', 'experts each token runs', 'num_experts_per_tok', k)
  const EVar = cv('E', 'routed experts in the layer', 'num_local_experts', E)
  const ffVar = cv(String.raw`d_{\mathrm{ff}}`, 'hidden width of an expert', 'intermediate_size', I)
  const ff = String.raw`d_{\mathrm{ff}}`
  const logitsVar = sv(String.raw`\ell`, 'router logit of every expert', Rn('E'), 'logits')
  const idsVar = sv(String.raw`\mathcal{I}`, 'ids of the k experts picked for this token', String.raw`\{0, \dots, E - 1\}^{k}`, 'idx', 'int64')
  const pVar = sv('p', 'gate weight of each picked expert', unit('k'), 'p')
  /** A per-expert family (x_e)_{e ∈ I}, stacked k deep as the code holds it. */
  const each = (sym: string, def: string, dims: string, code: string) => sv(String.raw`(${sym})_{e \in \mathcal{I}}`, def, Rn('k', dims), code)
  const outVar = sv(tv('mlp_out'), 'FFN output, added to the residual stream', Rn('d'), 'mlp_out')

  if (i < (c.first_k_dense_replace ?? 0)) {
    const D = c.dense_intermediate_size ?? I
    const gu: IoCell = { name: 'g, u', label: 'Gate and up', value: `2 × ${shape(D)}` }
    const h: IoCell = { name: 'h', label: 'Activations', value: shape(D) }
    const denseVar = cv(ff, 'hidden width of the dense FFN', c.dense_intermediate_size === undefined ? 'intermediate_size' : 'dense_intermediate_size', D)
    const guVar = sv('g, u', 'gate and up branches', Rn(ff), 'g, u')
    const hVar = sv('h', 'activations: gated product of the branches', Rn(ff), 'h')
    return [
      op('Gate_up', [x], [gu], String.raw`g = W_g\, x, \quad u = W_u\, x, \quad g, u \in \mathbb{R}^{d_{\mathrm{ff}}}`, [
        guVar, xVar, wv('W_g', 'gate projection', Rn(ff, 'd'), 'mlp.gate_proj.weight'), wv('W_u', 'up projection', Rn(ff, 'd'), 'mlp.up_proj.weight'), denseVar, dVar,
      ], ['g, u = x @ mlp.gate_proj.weight.T, x @ mlp.up_proj.weight.T'], take('mlp.gate_proj.', 'mlp.up_proj.')),
      op(act, [gu], [h], actTex(c, 'h', 'g', 'u'), [hVar, guVar, ...actVars(c), denseVar], [...actLines(c), 'h = act(g) * psi(u)']),
      op('Down', [h], [{ name: 'mlp_out', label: 'FFN output', value: shape(H) }], String.raw`${tv('mlp_out')} = W_d\, h`, [
        outVar, hVar, wv('W_d', 'down projection', Rn('d', ff), 'mlp.down_proj.weight'), denseVar, dVar,
      ], ['mlp_out = h @ mlp.down_proj.weight.T'], take('mlp.down_proj.')),
    ]
  }

  const logits: IoCell = { name: 'logits', label: 'Router logits', value: shape(E) }
  const ids: IoCell = { name: 'idx', label: 'Expert ids', value: shape(k) }
  const p: IoCell = { name: 'p', label: 'Expert weights', value: shape(k) }
  const h: IoCell = { name: 'h', label: 'Expert activations', value: shape(k, I) }
  const out: IoCell = { name: 'mlp_out', label: 'MoE output', value: shape(H) }

  if (isMiniMax(c) || kimi) {
    // Sigmoid scores; the correction bias only picks the top k; the picked scores are renormalised into the gate weights.
    const R = c.routed_expert_hidden_size ?? H
    const S = kimi ? (c.num_shared_experts ?? 1) * I : (c.shared_intermediate_size ?? I)
    const bias = kimi ? 'mlp.gate.e_score_correction_bias' : `${m}.e_score_correction_bias`
    const scores: IoCell = { name: 'scores', label: 'Expert scores', value: shape(E) }
    const z: IoCell = { name: 'z', label: 'Latent input', value: shape(R) }
    const gu: IoCell = { name: 'g, u', label: 'Gate and up', value: `2 × ${shape(k, I)}` }
    const y: IoCell = { name: 'y', label: 'Expert outputs', value: shape(k, R) }
    const routed: IoCell = { name: 'routed', label: 'Routed output', value: shape(H) }
    const routedLatent: IoCell = { name: 'routed', label: 'Routed latent output', value: shape(R) }
    const sgu: IoCell = { name: 'sg, su', label: 'Shared gate and up', value: `2 × ${shape(S)}` }
    const hsh: IoCell = { name: 'h_sh', label: 'Shared activations', value: shape(S) }
    const shared: IoCell = { name: 'shared', label: 'Shared output', value: shape(H) }
    const inp = kimi ? 'z' : 'x'
    const din = kimi ? 'd_z' : 'd'
    const zVar = sv('z', 'hidden state projected into the experts’ latent width', Rn('d_z'), 'z')
    const dzVar = cv('d_z', 'latent width the routed experts work in', 'routed_expert_hidden_size', R)
    const dinVar = kimi ? dzVar : dVar
    const sh = String.raw`d_{\mathrm{sh}}`
    const shDef = 'hidden width of the shared expert'
    const shVar = kimi
      ? scalar(sh, shDef, NAT, 'num_shared_experts * intermediate_size', S, 'int')
      : cv(sh, shDef, c.shared_intermediate_size === undefined ? 'intermediate_size' : 'shared_intermediate_size', S)
    const scoresVar = sv('s', 'sigmoid score of every expert', unit('E'), 'scores')
    const guVar = each('g_e, u_e', 'gate and up branches of each picked expert', ff, 'g, u')
    const hVar = each('h_e', 'activations of each picked expert', ff, 'h')
    const yVar = each('y_e', 'output of each picked expert', din, 'y')
    const routedVar = (dim: string) => sv(tv('routed'), 'weighted sum of the picked experts’ outputs', Rn(dim), 'routed')
    const sguVar = sv(String.raw`g^{\mathrm{sh}}, u^{\mathrm{sh}}`, 'gate and up branches of the shared expert', Rn(sh), 'sg, su')
    const hshVar = sv(String.raw`h^{\mathrm{sh}}`, 'activations of the shared expert', Rn(sh), 'h_sh')
    const sharedVar = sv(tv('shared'), 'output of the shared expert', Rn('d'), 'shared')
    return [
      op('Router', [x], [logits], String.raw`\ell = W_r\, x \in \mathbb{R}^{E}`, [
        logitsVar, xVar, wv('W_r', 'router weights, one row per expert', Rn('E', 'd'), `${m}.gate.weight`), EVar, dVar,
      ], [`logits = x @ ${m}.gate.weight.T`], kimi ? take('mlp.gate.weight') : take('block_sparse_moe.gate.')),
      op('Sigmoid', [logits], [scores], String.raw`s = \sigma(\ell)`, [scoresVar, logitsVar, EVar], ['scores = sigmoid(logits)']),
      op('TopK', [scores], [ids], String.raw`\mathcal{I} = \operatorname{arg\,top}_{k}\, (s + b), \quad \text{$b$ only picks the experts}`, [
        idsVar, scoresVar, wv('b', 'load-balancing bias, used only to pick', Rn('E'), bias), kVar, EVar,
      ], [`idx = (scores + ${bias}).topk(${k}).indices`], take(bias)),
      op('Normalize', [scores, ids], [p],
        String.raw`p_e = ${kimi ? '' : '\\lambda '}\frac{s_e}{\sum_{e' \in \mathcal{I}} s_{e'}}, \quad e \in \mathcal{I}`, [
          pVar, scoresVar, idsVar,
          ...(kimi ? [] : [cv(String.raw`\lambda`, 'routed scaling factor', 'routed_scaling_factor', c.routed_scaling_factor ?? 1, POS)]), kVar,
        ],
        [`p = ${kimi ? '' : `${c.routed_scaling_factor ?? 1} * `}scores[idx] / scores[idx].sum()`]),
      ...(kimi ? [op('Latent_down', [x], [z], String.raw`z = W_{\downarrow}\, x \in \mathbb{R}^{d_z}`, [
        zVar, xVar, wv(String.raw`W_{\downarrow}`, 'latent down-projection', Rn('d_z', 'd'), 'mlp.fc_latent_down.weight'), dzVar, dVar,
      ], ['z = x @ mlp.fc_latent_down.weight.T'], take('mlp.fc_latent_down.'))] : []),
      op('Gate_up', [kimi ? z : x, ids], [gu], String.raw`g_e = W_{1,e}\, ${inp}, \quad u_e = W_{3,e}\, ${inp}, \quad e \in \mathcal{I}`, [
        guVar, kimi ? zVar : xVar, idsVar,
        wv('W_{1,e}', 'gate projection of expert e', Rn(ff, din), `${m}.experts.w1`, `${m}.experts.w1[e]`),
        wv('W_{3,e}', 'up projection of expert e', Rn(ff, din), `${m}.experts.w3`, `${m}.experts.w3[e]`),
        kVar, EVar, ffVar, dinVar,
      ], [
        `g, u = einsum('r,kir->ki', ${inp}, ${m}.experts.w1[idx]), einsum('r,kir->ki', ${inp}, ${m}.experts.w3[idx])`,
      ], take(`${m}.experts.w1`, `${m}.experts.w3`)),
      op(act, [gu], [h], actTex(c, 'h_e', 'g_e', 'u_e'), [hVar, guVar, ...actVars(c), kVar, ffVar], [...actLines(c), 'h = act(g) * psi(u)']),
      op('Down', [h, ids], [y], String.raw`y_e = W_{2,e}\, h_e \in \mathbb{R}^{${din}}`, [
        yVar, hVar, idsVar, wv('W_{2,e}', 'down projection of expert e', Rn(din, ff), `${m}.experts.w2`, `${m}.experts.w2[e]`), kVar, ffVar, dinVar,
      ], [`y = einsum('ki,kri->kr', h, ${m}.experts.w2[idx])`], take(`${m}.experts.w2`)),
      op('Weighted sum', [y, p], [kimi ? routedLatent : routed], String.raw`${tv('routed')} = \sum_{e \in \mathcal{I}} p_e\, y_e`, [
        routedVar(din), yVar, pVar, idsVar, kVar, dinVar,
      ], ['routed = p @ y']),
      ...(kimi
        ? [op('Latent_up', [routedLatent], [routed],
            String.raw`${tv('routed')} \leftarrow W_{\uparrow}\, ${c.latent_moe_use_norm ? String.raw`\operatorname{RMSNorm}(${tv('routed')})` : tv('routed')} \in \mathbb{R}^{d}`, [
              sv(tv('routed'), 'routed output, lifted from the latent width to d', String.raw`\mathbb{R}^{d_z} \to \mathbb{R}^{d}`, 'routed'),
              wv(String.raw`W_{\uparrow}`, 'latent up-projection', Rn('d', 'd_z'), 'mlp.fc_latent_up.weight'), dzVar, dVar,
            ], [
              `routed = ${c.latent_moe_use_norm ? 'rmsnorm(routed, mlp.latent_out_norm.weight)' : 'routed'} @ mlp.fc_latent_up.weight.T`,
            ], take('mlp.fc_latent_up.', 'mlp.latent_out_norm.'))]
        : []),
      op('Shared gate_up', [x], [sgu], String.raw`g^{\mathrm{sh}} = W^{\mathrm{sh}}_g\, x, \quad u^{\mathrm{sh}} = W^{\mathrm{sh}}_u\, x \in \mathbb{R}^{d_{\mathrm{sh}}}`, [
        sguVar, xVar,
        wv(String.raw`W^{\mathrm{sh}}_g`, 'shared expert gate projection', Rn(sh, 'd'), `${m}.shared_experts.gate_proj.weight`),
        wv(String.raw`W^{\mathrm{sh}}_u`, 'shared expert up projection', Rn(sh, 'd'), `${m}.shared_experts.up_proj.weight`),
        shVar, dVar,
      ], [
        `sg, su = x @ ${m}.shared_experts.gate_proj.weight.T, x @ ${m}.shared_experts.up_proj.weight.T`,
      ], take(`${m}.shared_experts.gate_proj.`, `${m}.shared_experts.up_proj.`)),
      op(act, [sgu], [hsh], actTex(c, String.raw`h^{\mathrm{sh}}`, String.raw`g^{\mathrm{sh}}`, String.raw`u^{\mathrm{sh}}`), [hshVar, sguVar, ...actVars(c), shVar],
        ['h_sh = act(sg) * psi(su)']),
      op('Shared down', [hsh], [shared], String.raw`${tv('shared')} = W^{\mathrm{sh}}_d\, h^{\mathrm{sh}}`, [
        sharedVar, hshVar, wv(String.raw`W^{\mathrm{sh}}_d`, 'shared expert down projection', Rn('d', sh), `${m}.shared_experts.down_proj.weight`), shVar, dVar,
      ], [`shared = h_sh @ ${m}.shared_experts.down_proj.weight.T`], take(`${m}.shared_experts.down_proj.`)),
      op('Add', [routed, shared], [out], String.raw`${tv('mlp_out')} = ${tv('routed')} + ${tv('shared')}`, [outVar, routedVar('d'), sharedVar, dVar],
        ['mlp_out = routed + shared']),
    ]
  }

  const a = c.swiglu_limit
  const top: IoCell = { name: 'top', label: 'Top-k logits', value: shape(k) }
  const gu: IoCell = { name: 'gate_up', label: 'Gate and up', value: shape(k, 2 * I) }
  const y: IoCell = { name: 'y', label: 'Expert outputs', value: shape(k, H) }
  const topVar = sv(String.raw`${tv('top')} = \ell_{\mathcal{I}}`, 'router logits of the picked experts', Rn('k'), 'top')
  const guVar = each(`${tv('gate_up')}_e`, 'interleaved gate and up branches of each picked expert', `2 ${ff}`, 'gate_up')
  const hVar = each('h_e', 'activations of each picked expert', ff, 'h')
  const yVar = each('y_e', 'output of each picked expert', 'd', 'y')
  return [
    op('Router', [x], [logits], String.raw`\ell = W_r\, x + b_r \in \mathbb{R}^{E}`, [
      logitsVar, xVar, wv('W_r', 'router weights, one row per expert', Rn('E', 'd'), 'mlp.router.weight'),
      wv('b_r', 'router bias', Rn('E'), 'mlp.router.bias'), EVar, dVar,
    ], ['logits = x @ mlp.router.weight.T + mlp.router.bias'], take('mlp.router.')),
    op('TopK', [logits], [top, ids], String.raw`\mathcal{I} = \operatorname{arg\,top}_{k}\, \ell, \quad ${tv('top')} = \ell_{\mathcal{I}}`, [
      idsVar, topVar, logitsVar, kVar, EVar,
    ], [`top, idx = logits.topk(${k})`]),
    op('Softmax', [top], [p], String.raw`p_e = \frac{e^{\ell_e}}{\sum_{e' \in \mathcal{I}} e^{\ell_{e'}}}, \quad e \in \mathcal{I}`, [pVar, topVar, idsVar, kVar], ['p = softmax(top, -1)']),
    op('Gate_up', [x, ids], [gu], String.raw`${tv('gate_up')}_e = W^{gu}_e\, x + b^{gu}_e \in \mathbb{R}^{2 d_{\mathrm{ff}}}, \quad e \in \mathcal{I}`, [
      guVar, xVar, idsVar,
      wv('W^{gu}_e', 'gate-and-up projection of expert e', Rn(`2 ${ff}`, 'd'), 'mlp.experts.gate_up_proj', 'mlp.experts.gate_up_proj[e]'),
      wv('b^{gu}_e', 'gate-and-up bias of expert e', Rn(`2 ${ff}`), 'mlp.experts.gate_up_proj_bias', 'mlp.experts.gate_up_proj_bias[e]'),
      kVar, EVar, ffVar, dVar,
    ], [
      "gate_up = einsum('h,khf->kf', x, mlp.experts.gate_up_proj[idx]) + mlp.experts.gate_up_proj_bias[idx]",
    ], take('mlp.experts.gate_up_proj')),
    op(act, [gu], [h], tex(
      String.raw`g = \min\big(${tv('gate_up')}_{2j},\ a\big), \quad u = \operatorname{clip}\big(${tv('gate_up')}_{2j+1},\ -a,\ a\big)`,
      String.raw`h = (u + 1) \odot g\, \sigma(\alpha\, g)`,
    ), [
      sv('g, u', 'gate (even channels) and up (odd channels) branches', Rn('k', ff), 'gate, up'),
      sv('h', 'activations of each picked expert', Rn('k', ff), 'h'),
      sv(tv('gate_up'), 'interleaved gate and up branches', Rn('k', `2 ${ff}`), 'gate_up'),
      cv('a', 'clamp limit of both branches', 'swiglu_limit', a, POS), scalar(String.raw`\alpha`, 'slope of the sigmoid gate', POS, '—', 1.702, 'float'), kVar, ffVar,
    ], [
      `gate, up = gate_up[:, 0::2].clamp(max=${a}), gate_up[:, 1::2].clamp(-${a}, ${a})`,
      'h = (up + 1) * gate * sigmoid(1.702 * gate)',
    ]),
    op('Down', [h, ids], [y], String.raw`y_e = W^{d}_e\, h_e + b^{d}_e \in \mathbb{R}^{d}`, [
      yVar, hVar, idsVar,
      wv('W^{d}_e', 'down projection of expert e', Rn('d', ff), 'mlp.experts.down_proj', 'mlp.experts.down_proj[e]'),
      wv('b^{d}_e', 'down bias of expert e', Rn('d'), 'mlp.experts.down_proj_bias', 'mlp.experts.down_proj_bias[e]'),
      kVar, ffVar, dVar,
    ], [
      "y = einsum('ki,kih->kh', h, mlp.experts.down_proj[idx]) + mlp.experts.down_proj_bias[idx]",
    ], take('mlp.experts.down_proj')),
    op('Weighted sum', [y, p], [out], String.raw`${tv('mlp_out')} = \sum_{e \in \mathcal{I}} p_e\, y_e`, [outVar, yVar, pVar, idsVar, kVar, dVar], ['mlp_out = p @ y']),
  ]
}

/**
 * The decoder layer as the token flows through it, one step per op: pre-norm, the attention ops, residual add,
 * pre-norm, the FFN/MoE ops, residual add. Kimi's Block AttnRes (`attn_res_block_size`, arXiv:2603.15031) replaces
 * each residual stream read with softmax attention over depth: the closed block sums and the running sum of the
 * current block.
 */
export function layerStages(c: GptOssConfig, i: number): LayerStage[] {
  const H = c.hidden_size
  const h = shape(H)
  const prefix = `model.layers.${i}.`
  const tensors = layerTensors(c, i)
  const take: Take = (...starts) => weights(c, tensors.filter((t) => starts.some((s) => t.name.startsWith(prefix + s))), prefix)

  const normalised: IoCell = { name: 'x', label: 'Normalised hidden state', value: h }
  const next = i + 1 < c.num_hidden_layers ? `to L${i + 1}` : 'to the final norm'
  const attn = attentionOps(c, i, take, normalised)
  const ffn = ffnOps(c, i, take, normalised)
  const attnOut = attn[attn.length - 1].outputs[0]
  const ffnOut = ffn[ffn.length - 1].outputs[0]
  const wv = weightVarOf(take)
  const dVar = cv('d', 'hidden size, channels per token', 'hidden_size', H)
  const vec = (sym: string, def: string, code: string) => sv(sym, def, Rn('d'), code)

  // Square, sum, scale and multiply by the weight: about 4 FLOPs per channel.
  const norm = (module: string, input: IoCell) =>
    stage('norm', 'Normalization', [input], [normalised], rmsTex('x', 'h'),
      rmsVars(c, input.name, wv(String.raw`\gamma`, gammaDef, Rn('d'), `${module}.weight`)),
      [rmsLine(c, 'x', input.name, `${module}.weight`)], take(`${module}.`), flops(4 * H))
  /** `out ← out + inp` on the residual stream, `vars` naming both. */
  const add = (title: string, inputs: IoCell[], output: IoCell, math: string, vars: FormulaVar[], line: string) =>
    stage('residual', title, inputs, [output], math, [...vars, dVar], [line], NONE, flops(H))

  const bs = c.attn_res_block_size
  if (!bs) {
    const layerIn: IoCell = { name: 'hidden_states', label: 'Hidden state (layer input)', value: h }
    const afterAttn: IoCell = { name: 'hidden_states', label: 'Hidden state after attention', value: h }
    return [
      norm('input_layernorm', layerIn),
      ...attn,
      add('Residual add', [layerIn, attnOut], afterAttn, String.raw`h \leftarrow h + ${tv('attn_out')}`,
        [vec('h', 'residual stream: the token’s hidden state', 'hidden_states'), vec(tv('attn_out'), 'attention output', 'attn_out')],
        'hidden_states = hidden_states + attn_out'),
      norm('post_attention_layernorm', afterAttn),
      ...ffn,
      add(`Residual add, ${next}`, [afterAttn, ffnOut], { name: 'hidden_states', label: `Layer output, ${next}`, value: h },
        String.raw`h \leftarrow h + ${tv('mlp_out')}`, [vec('h', 'residual stream: the token’s hidden state', 'hidden_states'), vec(tv('mlp_out'), 'FFN output', 'mlp_out')],
        'hidden_states = hidden_states + mlp_out'),
    ]
  }

  const blockSum: IoCell = { name: 'partial', label: 'Current block sum', value: h }
  const mixed: IoCell = { name: 'h', label: 'Mixed hidden state', value: h }
  // Normalise each of the m+1 candidates, score it against the pseudo-query, mix: about 8·H FLOPs per candidate.
  const attnRes = (site: 'attn' | 'mlp') => stage(
    'attnres', 'AttnRes',
    [{ name: 'blocks', label: `Closed block sums, m = embedding + 1 per ${bs / 2} layers`, value: shape('m', H) }, blockSum], [mixed],
    tex(
      String.raw`V = \big[b_1; \dots; b_m;\, ${tv('partial')}\big]`,
      String.raw`\alpha = \operatorname{softmax}_j\big(\operatorname{RMSNorm}(V_j) \cdot w\big), \quad h = \sum_{j=1}^{m+1} \alpha_j V_j`,
    ),
    [
      sv('V', 'candidates: the closed block sums and the running one', Rn('(m+1)', 'd'), 'V'),
      sv(String.raw`b_1, \dots, b_m`, 'closed block sums: the embedding, then one per block', Rn('m', 'd'), 'blocks'),
      vec(tv('partial'), 'running sum of the current block', 'partial'),
      sv(String.raw`\alpha`, 'attention weight of each candidate, summing to 1', unit('m+1'), 'alpha'),
      wv('w', 'learned pseudo-query that scores the candidates', Rn('d'), `${site}_res_proj.weight`),
      vec('h', 'mixed hidden state, the sublayer’s input', 'h'),
      sv('m', 'closed block sums so far', NAT, 'len(blocks)', 'int'), dVar,
    ],
    [
      'V = stack(blocks + [partial])',
      `alpha = softmax(rmsnorm(V, ${site}_res_norm.weight) @ ${site}_res_proj.weight, 0)`,
      'h = alpha @ V',
    ],
    take(`${site}_res_`), flops(0, [8 * H, '(m+1)']),
  )
  return [
    attnRes('attn'),
    norm('input_layernorm', mixed),
    ...attn,
    add('Block sum add', [blockSum, attnOut], blockSum, String.raw`${tv('partial')} \leftarrow ${tv('partial')} + ${tv('attn_out')}`,
      [vec(tv('partial'), 'running sum of the current block', 'partial'), vec(tv('attn_out'), 'attention output', 'attn_out')], 'partial = partial + attn_out'),
    attnRes('mlp'),
    norm('post_attention_layernorm', mixed),
    ...ffn,
    add(`Block sum add, ${next}`, [blockSum, ffnOut], { name: 'partial', label: `Current block sum, ${next}`, value: h },
      String.raw`${tv('partial')} \leftarrow ${tv('partial')} + ${tv('mlp_out')}`,
      [vec(tv('partial'), 'running sum of the current block', 'partial'), vec(tv('mlp_out'), 'FFN output', 'mlp_out')], 'partial = partial + mlp_out'),
  ]
}

/** Head counts of layer i's Q/K/V projections: query heads, K/V heads (Kimi's KDA projects all three to nh), head dim. */
export function qkvHeads(c: GptOssConfig, i: number): { nh: number; nKv: number; dH: number } {
  const nh = c.num_attention_heads
  return { nh, nKv: c.layer_types[i] === 'linear_attention' ? nh : c.num_key_value_heads, dH: c.head_dim }
}

const global = (c: GptOssConfig, ...names: string[]) => weights(c, globalTensors(c).filter((t) => names.includes(t.name)), '')

/** The Input or Output group's steps, one per op the diagram draws. */
export function endStages(c: GptOssConfig, end: 'embed' | 'head'): LayerStage[] {
  const H = c.hidden_size
  const V = c.vocab_size
  /** A global weight row, typed as stored. */
  const gv = (sym: string, def: string, domain: string, name: string) => sv(sym, def, domain, name, globalTensors(c).find((t) => t.name === name)!.dtype)
  const dVar = cv('d', 'hidden size, channels per token', 'hidden_size', H)
  const vVar = cv('V', 'vocabulary size', 'vocab_size', V)
  const logitsVar = sv(String.raw`\ell`, 'logit of every vocabulary entry', Rn('V'), 'logits')
  if (end === 'embed') {
    const ids: IoCell = { name: 'input_ids', label: 'Token ids', value: `0 … ${V - 1}` }
    const idsVar = sv(tv('input_ids'), 'token ids of the prompt', String.raw`\{0, \dots, V - 1\}^{T}`, 'input_ids', 'int64')
    const tVar = sv('T', 'tokens in the prompt', NAT, 'len(input_ids)', 'int')
    const table = global(c, 'model.embed_tokens.weight')
    return [
      stage('embed', 'Tokenize', [], [ids], String.raw`${tv('input_ids')} = \operatorname{tokenize}(\text{prompt}) \in \{0, \dots, V - 1\}^{T}`,
        [idsVar, sv(String.raw`\text{prompt}`, 'input text', String.raw`\Sigma^{*}`, 'prompt', 'str'), vVar, tVar],
        ['input_ids = tokenizer.encode(prompt)'], NONE, flops(0)),
      stage('embed', 'Embed', [ids], [{ name: 'hidden_states', label: 'Hidden state, to L0', value: shape(H) }],
        String.raw`h_t = W_E\big[${tv('input_ids')}_t\big], \quad W_E \in \mathbb{R}^{V \times d}`,
        [
          sv('h', 'embedding of each token, the start of its residual stream', Rn('T', 'd'), 'hidden_states'), idsVar,
          gv('W_E', 'embedding matrix, one row per vocabulary entry', Rn('V', 'd'), 'model.embed_tokens.weight'), vVar, dVar, tVar,
        ],
        ['hidden_states = model.embed_tokens.weight[input_ids]'], table, flops(0), NO_CACHE, table.bytes / V),
    ]
  }
  const x: IoCell = { name: 'x', label: 'Normalised hidden state', value: shape(H) }
  const logits: IoCell = { name: 'logits', label: 'Logits', value: shape(V) }
  const head = global(c, 'lm_head.weight')
  return [
    stage('norm', 'Normalization', [{ name: 'hidden_states', label: `Output of L${c.num_hidden_layers - 1}`, value: shape(H) }], [x],
      rmsTex('x', 'h'), rmsVars(c, 'hidden_states', gv(String.raw`\gamma`, gammaDef, Rn('d'), 'model.norm.weight')),
      [rmsLine(c, 'x', 'hidden_states', 'model.norm.weight')], global(c, 'model.norm.weight'), flops(4 * H)),
    stage('head', 'Output', [x], [logits], String.raw`\ell = W_U\, x \in \mathbb{R}^{V}`,
      [logitsVar, sv('x', 'final normalised hidden state', Rn('d'), 'x'), gv('W_U', 'unembedding matrix, one row per vocabulary entry', Rn('V', 'd'), 'lm_head.weight'), vVar, dVar],
      ['logits = x @ lm_head.weight.T'], head, flops(2 * head.active)),
    stage('head', 'Prediction', [logits], [{ name: 'p', label: 'Next-token probabilities', value: shape(V) }],
      String.raw`p_i = \frac{e^{\ell_i}}{\sum_{j=0}^{V-1} e^{\ell_j}}`, [sv('p', 'probability of each vocabulary entry being next', unit('V'), 'p'), logitsVar, vVar],
      ['p = softmax(logits, -1)'], NONE, flops(0)),
  ]
}
