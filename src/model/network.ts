import { isMiniMax, type GptOssConfig } from './config'
import type { KvSetup } from './kvcache'
import { groupKvCache, groupMemory, type KvCache, type MemorySegment } from './memory'
import { DTYPES, weightBytes, type Dtype } from './params'
import { weightDtype, type WeightRole } from './quant'
import { layerTensors, tensorBytes } from './tensors'

/**
 * Whole-network diagram geometry. Visual grammar:
 * - The residual stream is a thick horizontal line; every sublayer is a branch that leaves it, runs above it and
 *   rejoins at ⊕. That is the transformer's signature and matches the Block tab's vertical residual.
 * - Every activation is drawn by its shape [T, …], every axis on one log scale (`axisLength`), so equal sizes draw
 *   equal lengths: front width = T, height = the last axis, and for a [T, n, m] tensor (heads × head_dim, experts ×
 *   width) n flat [T, m] slices receding one behind another (`Deck`). The token ids [T] are T unit cells.
 *   Colour = the storage dtype of the op's weights. Parts with several tensors (q/k/v) place them side by side under one
 *   op label. Every operation of every block is drawn, in the order the token meets it: norms, projections, RoPE,
 *   scores, softmax, routers, top-k and gate weights, experts, shared experts, sums. Operations are labels above the
 *   gaps; the full activation shape, then the storage dtype of the op's weights, are captions below.
 * Pure data so it can be tested without a DOM; `NetworkView` only draws it.
 */

export interface Slab {
  x: number
  /** Front width: the token axis T (for the token ids, their run of cells). */
  w: number
  /** Centre of the front face. */
  y: number
  /** Height: the last axis (1 for the token ids). */
  h: number
  /** How far the slab recedes, d/2 right and d/2 up: the whole deck for a [T, n, m] tensor; 0 for a flat one. */
  d: number
  /** [T, n, m] activations only: their n slices drawn one behind another. */
  deck?: Deck
  /** Token ids only: how many separate cells to draw across the front, `ID_CELLS` unit squares whatever T, so the ids read as a sequence. */
  tokens?: number
  /** Parts holding several tensors (q, k, v): this one's name, drawn above it. */
  name?: string
}

/**
 * A [T, n, m] activation as its n flat [T, m] slices, front first. At most `DECK_MAX` are drawn: past that, the first
 * `DECK_MAX - 1`, a gap, and the last; the caption carries the exact n.
 */
export interface Deck {
  /** Depth offset of each drawn slice's front face from the front one. */
  at: number[]
  /** The drawn index the gap precedes, when slices are elided. */
  gap?: number
}

export const DECK_MAX = 4
const DECK_PITCH = 8 // depth between two drawn slices, so each stands clear of the one before
const DECK_GAP = 8 // extra depth where the elided slices would be: room for three dots

function deck(n: number): Deck {
  const elided = n > DECK_MAX
  const at = Array.from({ length: Math.min(n, DECK_MAX) }, (_, i) => i * DECK_PITCH + (elided && i === DECK_MAX - 1 ? DECK_GAP : 0))
  return { at, ...(elided && { gap: DECK_MAX - 1 }) }
}

type PartWeights = Record<Dtype, number>

export interface Part {
  /** Left to right. */
  slabs: Slab[]
  x0: number
  /** Right edge of the last slab's front face, where the arrow to the next part starts. */
  frontX1: number
  /** Right edge including the last deck's receding slices. */
  x1: number
  op: string
  opX: number
  opY: number
  /**
   * Lines under the slab: the activation's shape with the symbolic token axis (`T×2880`; the view states T once), then
   * for ops with weights their storage dtype. Dtype names are whole space-separated words, so the view can colour them.
   */
  captions: string[]
  /** Storage dtype of the op's weights; the activation dtype for weightless ops. */
  dtype: Dtype | 'int64'
  captionY: number
  /** Expert slabs: the view appends the routed expert ids under the captions once the token has passed. */
  experts?: boolean
  /** Weight bytes per storage dtype, for the dtype highlight. */
  weights?: PartWeights
  /** Reserved label widths (px) used for spacing: op label above the slab and captions below. */
  opW: number
  capW: number
  /** Baseline of the tensor names over a part's named slabs: just above the highest one's back edge. */
  nameY?: number
  /** The Layer Inspector step (1-based) this op is, within its group. */
  stage: number
}
/** A branch's main run (attention or FFN ops, after [AttnRes] and RMSNorm): x0..x1 spans its slabs and op labels. `title` is empty when it does not fit. */
export interface BranchSection { title: string; x0: number; x1: number }
export interface Branch {
  tapX: number
  joinX: number
  parts: Part[]
  section: BranchSection
  /** The step number of the residual / block-sum add at this branch's ⊕. */
  joinStage: number
}

type GroupKind = 'embed' | 'block' | 'head'

export interface Group {
  id: string
  kind: GroupKind
  label: string
  sublabel?: string
  /** Attention type of a drawn block; null for other groups. */
  attention: 'sliding' | 'full' | null
  layers: number[]
  x0: number
  x1: number
  /** Parts sitting on the stream itself (embedding, head). */
  parts: Part[]
  branches: Branch[]
}

export interface NetworkLayout {
  groups: Group[]
  /** The residual stream's x extent. */
  stream: [number, number]
  width: number
  height: number
}

/**
 * One group's memory bar: its weights by purpose on [x0, x1], then for a block its KV cache on `kv`, `KV_GAP` further
 * right, on the same byte scale. Bars (with their KV) meet halfway between groups, a `TAPE_SEAM` apart, so a bar may
 * stop up to half a seam short of its group's edge where groups sit closer than a seam.
 */
export interface MemoryBar {
  groupId: string
  label: string
  x0: number
  x1: number
  segments: (MemorySegment & { x0: number; x1: number })[]
  kv?: KvCache & { x0: number; x1: number }
}
export interface MemoryTape { barY0: number; barY1: number; bars: MemoryBar[] }

const AXIS_1 = 9 // length of a size-1 axis: T = 1 still draws a visible edge
const AXIS_PX = 3 // what each doubling of an axis adds
/** Gap between token-id cells: wide enough to read as separate ids, not one block. */
export const TOKEN_GAP = 2
/** Token-id cells drawn: a short run of unit squares (a size-1 axis each way) that reads as a sequence of ids. */
const ID_CELLS = 4
const ID_W = ID_CELLS * AXIS_1 + (ID_CELLS - 1) * TOKEN_GAP
const SLAB_MAX = axisLength(2 ** 18) // tallest slab the layout reserves room for: a 256K vocabulary (63)
const DEPTH_MAX = (DECK_MAX - 1) * DECK_PITCH + DECK_GAP // deepest slab the layout reserves room for: a full deck with its gap (32)
/** Half the tallest slab plus the deepest deck's rise, plus 17 clear units to the op label above. */
const REACH_UP = SLAB_MAX / 2 + DEPTH_MAX / 2 + 17
/** Half the tallest slab plus 17 clear units to the first caption below. */
const REACH_DOWN = SLAB_MAX / 2 + 17

export const LABEL_Y = 17 // group label (18px), top of the diagram
export const SUBLABEL_Y = 30 // block attention kind under the group label
export const BAND_Y = 34 // top of a group's attention band, under its sublabel and over its section titles
export const BAND_H = 8
const OP_Y_BRANCH = 74
export const SECTION_TITLE_Y = 54 // baseline of a section title, under the attention band
export const SECTION_RULE_Y = 59 // hairline under a section, over its op badges (top 74 - 10.5)
/** Side of the square step badge in diagram units: 2 px corners, circles stay the ⊕ junctions'. */
export const STEP_BADGE = 13
/** Width of step badge n: square for one digit, wider past that so the 10 px mono digits fit. */
export const stepBadgeW = (n: number) => Math.max(STEP_BADGE, String(n).length * 6 + 5)
/** Space between an op's step badge and its label. */
export const OP_BADGE_GAP = 4
export const BY = OP_Y_BRANCH + REACH_UP // branch centre line
export const CAP_PITCH = 16 // caption line spacing; branch parts caption at most two lines
const CAP_Y_BRANCH = BY + REACH_DOWN // first caption line under branch slabs
export const CY = CAP_Y_BRANCH + CAP_PITCH + 12 // residual stream, just under the branch captions' second line
const OP_Y_STREAM = CY - REACH_UP
const CAP_Y_STREAM = CY + REACH_DOWN
/** Selection background bottom: under the stream parts' two caption lines. */
export const GROUP_BG_BOTTOM = CAP_Y_STREAM + CAP_PITCH + 8
const BAR_H = 18
export const TAPE_TOP = GROUP_BG_BOTTOM + 6
const TAPE_H = BAR_H + 8 // bar plus a bottom margin
const HEIGHT = TAPE_TOP + TAPE_H
const MIN_SEG = 4 // narrowest memory segment, so tiny parts stay hoverable
/** Between two groups' bars: wider than a KV gap, so a block's KV segment reads as its own, not the next group's. */
export const TAPE_SEAM = 18
/** Between a block's weights bar and its KV segment: clear spacing, so the KV cache reads as a tape of its own. */
export const KV_GAP = 12
export const JUNCTION_R = 9
const GAP = 12 // space before each part: a 7-unit arrowhead plus a visible shaft
const GROUP_GAP = 8
const TAP = 4
const PAD = 8
const OP_FONT = [11, 0.62] as const // .net-op: IBM Plex Sans 600 11px
export const CAP_FONT = [10.5, 0.6] as const // .net-cap: IBM Plex Mono 10.5px (0.6 em advance)
const LABEL_FONT = [18, 0.6] as const // .net-label: IBM Plex Sans 600 18px
const LABEL_GAP = 6 // min clear space between two labels, or a label and a wire
/** Rough advance width of a label; the diagram reserves this much so text never overlaps. */
export function textWidth(text: string, px: number, em: number): number {
  return text.length * px * em
}

/** Drawn length of a tensor axis of size n, the same for B, T, heads, experts and features: `AXIS_1` at 1 plus `AXIS_PX` per doubling (64 → 27, 2880 → 43.5, 128K → 60). */
export function axisLength(n: number): number {
  return AXIS_1 + AXIS_PX * Math.log2(n)
}

/** One activation: its last axis `dim` and, for a [T, n, m] tensor, its leading per-token axis `outer` (heads or routed experts), drawn as a `Deck`. Token ids are [T]: `dim` is 1. `name` tells apart the tensors of a part that holds several. */
interface SlabSpec { dim: number; outer?: number; name?: string }
const NAME_GAP = 4 // tensor name baseline over its slab's back edge
type WeightSpec = Partial<Record<Dtype, number>>
/** `shape` is the caption's text after `T×`: the activation's shape for one token (`2880`, `4×5760` for the top-4 experts, empty for the scalar token id); captions prefix the symbolic token axis `T`. `dtype` the weights' storage dtype, or the activation's for weightless ops. */
interface PartSpec { op: string; slabs: SlabSpec[]; shape: string; dtype: Dtype | 'int64'; experts?: boolean; weights?: WeightSpec }
/** Tokens in the drawn forward pass: the token axis T, fixed. */
export const TOKENS = 2
/** Diagram for a forward pass over T tokens (the app draws `TOKENS`): every activation carries the leading token axis. */
export function networkLayout(c: GptOssConfig, T: number): NetworkLayout {
  const L = c.num_hidden_layers
  const H = c.hidden_size
  const I = c.intermediate_size
  const V = c.vocab_size
  const nh = c.num_attention_heads
  const nKv = c.num_key_value_heads
  const dH = c.head_dim
  const E = c.num_local_experts
  const k = c.num_experts_per_tok
  const lineOf = (s: PartSpec) => (s.shape ? `T×${s.shape}` : 'T')

  const groups: Group[] = []
  let x = PAD
  // Right edge of the last op slot / caption drawn per level (0 = branch line, 1 = stream).
  const opLane = [-Infinity, -Infinity]
  const capLane = [-Infinity, -Infinity]
  /** Caption lines: activation shape over the token axis, then the dtype: of the op's weights, or of its activation (token ids int64, the rest bf16) for weightless ops. */
  const captionLines = (s: PartSpec): string[] => [lineOf(s), s.dtype]

  /**
   * Lay parts out left to right from `from`, each preceded by a gap that carries its op label and weight column. A part
   * moves right when its op slot or captions would run into the previous one on the same level, or left of `capBound` (a wire).
   * Parts 1..`breaks` each start a new run (AttnRes → RMSNorm → main ops), so their slabs and labels clear the previous part's.
   * Part n is the group's inspector step `first + n`; its op label reserves room for that step's badge.
   */
  const placeParts = (specs: PartSpec[], y: number, from: number, firstGap: number, capBound: number, breaks: number, first: number): Part[] => {
    const level = y === CY ? 1 : 0
    opLane[level] = Math.max(opLane[level], capBound)
    capLane[level] = Math.max(capLane[level], capBound)
    x = from
    let hull = -Infinity // right edge of the previous part's slabs and op label
    return specs.map((s, n) => {
      x += n === 0 ? firstGap : GAP
      let x0 = x
      const weights: PartWeights | undefined = s.weights && (Object.fromEntries(DTYPES.map((d) => [d, s.weights![d] ?? 0])) as PartWeights)
      const w = axisLength(T)
      const slabs = s.slabs.map((sl) => {
        const ids = s.dtype === 'int64'
        const dk = sl.outer ? deck(sl.outer) : undefined
        const d = dk ? dk.at[dk.at.length - 1] : 0
        const slab: Slab = { x, w: ids ? ID_W : w, y, h: axisLength(sl.dim), d, ...(dk && { deck: dk }), ...(ids && { tokens: ID_CELLS }), ...(sl.name && { name: sl.name }) }
        x += slab.w + slab.d / 2 + 4
        return slab
      })
      const last = slabs[slabs.length - 1]
      let frontX1 = last.x + last.w
      let x1 = last.x + last.w + last.d / 2
      const opW = s.op ? textWidth(s.op, ...OP_FONT) + OP_BADGE_GAP + stepBadgeW(first + n) : 0
      const captions = captionLines(s)
      const capW = Math.max(...captions.map((l) => textWidth(l, ...CAP_FONT)))
      const dOp = opW ? opLane[level] + LABEL_GAP + opW / 2 - (x0 + x1) / 2 : 0
      const dCap = capW ? capLane[level] + LABEL_GAP + capW / 2 - (x0 + x1) / 2 : 0
      const dSec = n > 0 && n <= breaks ? hull + LABEL_GAP - Math.min(x0, (x0 + x1) / 2 - opW / 2) : 0
      const d = Math.max(0, dOp, dCap, dSec)
      for (const slab of slabs) slab.x += d
      x0 += d
      frontX1 += d
      x1 += d
      x = x1
      const midX = (x0 + x1) / 2
      if (opW) opLane[level] = midX + opW / 2
      if (capW) capLane[level] = midX + capW / 2
      hull = Math.max(hull, x1, midX + opW / 2)
      const named = slabs.some((sl) => sl.name)
      return {
        slabs, x0, frontX1, x1,
        op: s.op, opX: midX, opY: level ? OP_Y_STREAM : OP_Y_BRANCH,
        captions, dtype: s.dtype, captionY: level ? CAP_Y_STREAM : CAP_Y_BRANCH, experts: s.experts, weights, opW, capW,
        ...(named && { nameY: Math.min(...slabs.map((sl) => sl.y - sl.h / 2 - sl.d / 2)) - NAME_GAP }),
        stage: first + n,
      }
    })
  }

  /** Parts before a branch's main ops: Kimi's AttnRes, then the pre-norm. */
  const lead = c.attn_res_block_size ? 2 : 1

  /** A sublayer: tap the stream, run the parts along the branch line, rejoin at ⊕ clear of the captions and op labels. Its parts are steps `first`…. */
  const branch = (specs: PartSpec[], from: number, first: number): Omit<Branch, 'section' | 'joinStage'> => {
    const tapX = from + TAP
    const parts = placeParts(specs, BY, tapX, GAP, tapX, lead, first)
    const joinX = Math.max(x + 3 + JUNCTION_R, capLane[0] + LABEL_GAP + JUNCTION_R, opLane[0] + LABEL_GAP)
    x = joinX + JUNCTION_R
    return { tapX, joinX, parts }
  }

  /** A branch's main-run section, titled where the title fits, and its ⊕: the step after its last part. */
  const steps = (b: Omit<Branch, 'section' | 'joinStage'>, first: number, title: string): Branch => {
    const main = b.parts.slice(lead)
    const x0 = Math.min(...main.map((p) => Math.min(p.x0, p.opX - p.opW / 2)))
    const x1 = Math.max(...main.map((p) => Math.max(p.x1, p.opX + p.opW / 2)))
    return { ...b, section: { title: textWidth(title, ...OP_FONT) <= x1 - x0 ? title : '', x0, x1 }, joinStage: first + b.parts.length }
  }

  type Header = { id: string; kind: GroupKind; label: string; sublabel?: string; layers: number[]; attention: 'sliding' | 'full' | null }
  const header = (id: string, kind: GroupKind, label: string, layers: number[], attention: 'sliding' | 'full' | null, sublabel?: string): Header =>
    ({ id, kind, label, sublabel, layers, attention })

  /** Widen [x0, x1] so the group's label and sublabel fit; grow left into free space first, then right. */
  const fit = (x0: number, x1: number, g: Header): [number, number] => {
    const leftLimit = groups.length ? groups[groups.length - 1].x1 + 8 : 6
    const subW = g.sublabel ? textWidth(g.sublabel, ...OP_FONT) : 0
    const need = Math.max(textWidth(g.label, ...LABEL_FONT), subW) + LABEL_GAP
    const extra = need - (x1 - x0)
    if (extra <= 0) return [x0, x1]
    const left = Math.max(0, Math.min(extra / 2, x0 - leftLimit))
    return [x0 - left, x1 + extra - left]
  }

  const streamGroup = (g: Header, specs: PartSpec[]) => {
    const parts = placeParts(specs, CY, x, groups.length ? GROUP_GAP : 0, x, 0, 1)
    // Captions and weight columns may overhang the slabs; the group spans them too.
    const left = Math.min(parts[0].x0, ...parts.flatMap((p) => [p.opX - p.opW / 2, (p.x0 + p.x1) / 2 - p.capW / 2]))
    const right = Math.max(x, ...parts.flatMap((p) => [p.opX + p.opW / 2, (p.x0 + p.x1) / 2 + p.capW / 2]))
    const [x0, x1] = fit(left, right, g)
    x = x1
    groups.push({ ...g, x0, x1, parts, branches: [] })
  }

  const xn: SlabSpec = { dim: H }
  // Storage dtypes come from quantization_config (see quant.ts): captions and dtype bytes follow them.
  const dt = (role: WeightRole) => weightDtype(c, role)
  /** Bytes per storage dtype for `params` weights of one role. */
  const wt = (role: WeightRole, params: number): WeightSpec => {
    const d = dt(role)
    return { [d]: weightBytes(d, params) }
  }
  streamGroup(header('embed', 'embed', 'Input', [], null), [
    { op: 'Tokenize', slabs: [{ dim: 1 }], shape: '', dtype: 'int64' },
    {
      op: 'Embed',
      slabs: [{ dim: H }],
      shape: `${H}`, dtype: dt('embed'),
      weights: wt('embed', V * H),
    },
  ])
  const stream0 = groups[0].parts[1].frontX1

  const act = c.hidden_act === 'situ' ? 'SiTU' : 'SwiGLU'
  const vec = (dim: number, name?: string): SlabSpec => ({ dim, ...(name && { name }) })
  const heads = (outer: number, dim: number, name?: string): SlabSpec => ({ dim, outer, ...(name && { name }) })

  const block = (i: number) => {
    const type = c.layer_types[i]
    const sparse = type === 'sparse_attention'
    const linear = type === 'linear_attention'
    const sliding = type === 'sliding_attention' || linear || sparse
    const isDense = i < (c.first_k_dense_replace ?? 0)
    const prefix = `model.layers.${i}.`
    const tensors = layerTensors(c, i)
    /**
     * One op of this block. Its weights are the block's tensors whose name after `model.layers.i.` matches `re`, and its
     * caption dtype is the one holding most of their bytes; without `re` the op is weightless (a bf16 activation).
     */
    const part = (op: string, slabs: SlabSpec[], shape: string, re?: RegExp, experts?: boolean): PartSpec => {
      if (!re) return { op, slabs, shape, dtype: 'bf16' }
      const weights: WeightSpec = {}
      for (const t of tensors) if (re.test(t.name.slice(prefix.length))) weights[t.dtype] = (weights[t.dtype] ?? 0) + tensorBytes(t)
      const dtype = DTYPES.reduce<Dtype>((a, d) => ((weights[d] ?? 0) > (weights[a] ?? 0) ? d : a), 'bf16')
      return { op, slabs, shape, dtype, weights, ...(experts && { experts }) }
    }
    // Keys each query scores in this forward pass over T tokens: all of them, at most the window, or the sparse blocks read.
    const Bk = c.index_block_size ?? 128
    const topk = c.index_topk_blocks ?? 1
    const keys = type === 'sliding_attention' ? Math.min(T, c.sliding_window) : sparse ? Math.min(T, topk * Bk) : T
    const scores = (re?: RegExp) => [
      part('Q·Kᵀ', [heads(nh, keys)], `${nh}×T`),
      part('Softmax', [heads(nh, keys)], `${nh}×T`, re),
    ]
    const oProj = part('O_proj', [vec(H)], `${H}`, /^self_attn\.o_proj\./)
    // Grouped-query attention: the query heads regrouped as nKv groups of nh/nKv, one per K/V head (none when every
    // query head has its own K/V head). A view, weightless: query heads r·j … r·j+r−1 then score against K/V head j.
    const gqa = nKv < nh ? [part('GQA', [heads(nKv, (nh / nKv) * dH)], `${nKv}×${nh / nKv}×${dH}`)] : []
    // Kimi's Attention Residuals: a learned mix of earlier block outputs read before each sublayer's norm.
    const attnRes = (re: RegExp) => (c.attn_res_block_size ? [part('AttnRes', [vec(H)], `${H}`, re)] : [])

    const kimi = c.routed_expert_hidden_size !== undefined
    let attention: PartSpec[]
    if (isMiniMax(c)) {
      const nI = c.index_n_heads ?? 0
      const dI = c.index_head_dim ?? 0
      attention = [
        part('Q_proj, K_proj, V_proj', [heads(nh, dH, 'Q'), heads(nKv, dH, 'K'), heads(nKv, dH, 'V')], `(${nh}+${nKv}+${nKv})×${dH}`, /^self_attn\.[qkv]_proj\./),
        part('QK-Norm', [heads(nh, dH, 'Q'), heads(nKv, dH, 'K')], `(${nh}+${nKv})×${dH}`, /^self_attn\.[qk]_norm\./),
        part('RoPE', [heads(nh, dH, 'Q'), heads(nKv, dH, 'K')], `(${nh}+${nKv})×${dH}`),
        part('Index q·k', [heads(nI, dI, 'Q'), vec(dI, 'K')], `(${nI}+1)×${dI}`, /^self_attn\.index_[qk]_/),
        part('Block scores', [heads(nI, Math.ceil(T / Bk))], `${nI}×⌈T/${Bk}⌉`),
        part('TopK', [heads(nI, topk)], `${nI}×${topk}`),
        ...gqa,
        ...scores(),
        part('P·V', [heads(nh, dH)], `${nh}×${dH}`),
        oProj,
      ]
    } else if (kimi && linear) {
      const qkv = [heads(nh, dH, 'Q'), heads(nh, dH, 'K'), heads(nh, dH, 'V')]
      attention = [
        part('Q_proj, K_proj, V_proj', qkv, `(${nh}+${nh}+${nh})×${dH}`, /^self_attn\.[qkv]_proj\./),
        part('Conv·SiLU', qkv, `(${nh}+${nh}+${nh})×${dH}`, /^self_attn\.[qkv]_conv1d\./),
        part('L2Norm', [heads(nh, dH, 'Q'), heads(nh, dH, 'K')], `(${nh}+${nh})×${dH}`),
        part('Decay α', [heads(nh, dH)], `${nh}×${dH}`, /^self_attn\.(f_a_proj|f_b_proj|A_log|dt_bias)(\.|$)/),
        part('Sigmoid β', [vec(nh)], `${nh}`, /^self_attn\.b_proj\./),
        part('Delta rule', [heads(nh, dH)], `${nh}×${dH}`),
        part('Norm·Gate', [heads(nh, dH)], `${nh}×${dH}`, /^self_attn\.(o_norm|g_proj)\./),
        oProj,
      ]
    } else if (kimi) {
      const dn = c.qk_nope_head_dim ?? 128
      const dr = c.qk_rope_head_dim ?? 64
      const dv = c.v_head_dim ?? dH
      const qR = c.q_lora_rank ?? 1536
      const kvR = c.kv_lora_rank ?? 512
      attention = [
        part('Q_a', [vec(qR)], `${qR}`, /^self_attn\.q_a_/),
        part('Q_b', [heads(nh, dn + dr)], `${nh}×${dn + dr}`, /^self_attn\.q_b_proj\./),
        part('KV_a', [vec(kvR + dr)], `${kvR + dr}`, /^self_attn\.kv_a_/),
        part('KV_b', [heads(nh, dn, 'K'), heads(nh, dv, 'V')], `${nh}×(${dn}+${dv})`, /^self_attn\.kv_b_proj\./),
        part('RoPE', [heads(nh, dr, 'Q'), vec(dr, 'K')], `(${nh}+1)×${dr}`),
        ...scores(),
        part('P·V', [heads(nh, dv)], `${nh}×${dv}`),
        ...(c.mla_use_output_gate ? [part('Gate', [heads(nh, dv)], `${nh}×${dv}`, /^self_attn\.g_proj\./)] : []),
        oProj,
      ]
    } else {
      attention = [
        part('Q_proj, K_proj, V_proj', [heads(nh, dH, 'Q'), heads(nKv, dH, 'K'), heads(nKv, dH, 'V')], `(${nh}+${nKv}+${nKv})×${dH}`, /^self_attn\.[qkv]_proj\./),
        part('RoPE', [heads(nh, dH, 'Q'), heads(nKv, dH, 'K')], `(${nh}+${nKv})×${dH}`),
        ...gqa,
        ...scores(/^self_attn\.sinks$/),
        part('P·V', [heads(nh, dH)], `${nh}×${dH}`),
        oProj,
      ]
    }
    const attnSpecs: PartSpec[] = [
      ...attnRes(/^attn_res_/),
      part('RMSNorm', [vec(H)], `${H}`, /^input_layernorm\./),
      ...attention,
    ]

    const mod = isMiniMax(c) && !isDense ? 'block_sparse_moe' : 'mlp'
    /** Shared experts: one dense GLU of width S beside the routed ones. */
    const shared = (S: number) => [
      part('Shared gate_up', [vec(2 * S)], `${2 * S}`, new RegExp(`^${mod}\\.shared_experts\\.(gate|up)_proj\\.`)),
      part(act, [vec(S)], `${S}`),
      part('Shared down', [vec(H)], `${H}`, new RegExp(`^${mod}\\.shared_experts\\.down_proj\\.`)),
    ]
    let ffn: PartSpec[]
    if (isDense) {
      const D = c.dense_intermediate_size ?? I
      ffn = [
        part('Gate_up', [vec(2 * D)], `${2 * D}`, /^mlp\.(gate|up)_proj\./),
        part(act, [vec(D)], `${D}`),
        part('Down', [vec(H)], `${H}`, /^mlp\.down_proj\./),
      ]
    } else if (isMiniMax(c) || kimi) {
      // Sigmoid scores; the correction bias only picks the top k; the picked scores are renormalised into the gate weights.
      const R = c.routed_expert_hidden_size ?? H
      /** The experts' working width: Kimi's latent d_z, else the hidden size. */
      const z = kimi ? R : H
      const router = isMiniMax(c) ? /^block_sparse_moe\.gate\./ : /^mlp\.gate\.weight$/
      const bias = isMiniMax(c) ? /^block_sparse_moe\.e_score_correction_bias$/ : /^mlp\.gate\.e_score_correction_bias$/
      ffn = [
        part('Router', [vec(E)], `${E}`, router),
        part('Sigmoid', [vec(E)], `${E}`),
        part('TopK', [vec(k)], `${k}`, bias),
        part('Normalize', [vec(k)], `${k}`),
        ...(kimi ? [part('Latent_down', [vec(R)], `${z}`, /^mlp\.fc_latent_down\./)] : []),
        part('Gate_up', [heads(k, 2 * I)], `${k}×${2 * I}`, new RegExp(`^${mod}\\.experts\\.w[13]$`), true),
        part(act, [heads(k, I)], `${k}×${I}`),
        part('Down', [heads(k, R)], `${k}×${z}`, new RegExp(`^${mod}\\.experts\\.w2$`)),
        part('Weighted sum', [vec(R)], `${z}`),
        ...(kimi ? [part('Latent_up', [vec(H)], `${H}`, /^mlp\.(latent_out_norm|fc_latent_up)\./)] : []),
        ...shared(isMiniMax(c) ? (c.shared_intermediate_size ?? I) : (c.num_shared_experts ?? 1) * I),
        part('Add', [vec(H)], `${H}`),
      ]
    } else {
      ffn = [
        part('Router', [vec(E)], `${E}`, /^mlp\.router\./),
        part('TopK', [vec(k)], `${k}`),
        part('Softmax', [vec(k)], `${k}`),
        part('Gate_up', [heads(k, 2 * I)], `${k}×${2 * I}`, /^mlp\.experts\.gate_up_proj/, true),
        part(act, [heads(k, I)], `${k}×${I}`),
        part('Down', [heads(k, H)], `${k}×${H}`, /^mlp\.experts\.down_proj/),
        part('Weighted sum', [vec(H)], `${H}`),
      ]
    }
    const moeSpecs: PartSpec[] = [
      ...attnRes(/^mlp_res_/),
      part('RMSNorm', [vec(H)], `${H}`, /^post_attention_layernorm\./),
      ...ffn,
    ]
    x += GROUP_GAP
    const start = x
    const attnTitle = `Attention · ${sparse ? 'sparse (MSA)' : linear ? 'linear (KDA)' : type === 'sliding_attention' ? `sliding window ${c.sliding_window}` : 'full causal'}`
    const ffnTitle = isDense ? 'Feed-forward · dense' : `MoE · top-${k} of ${E} experts`
    const a = steps(branch(attnSpecs, x, 1), 1, attnTitle)
    const m = steps(branch(moeSpecs, x + 4, a.joinStage + 1), a.joinStage + 1, ffnTitle)
    const sublabel = sparse ? 'Sparse Attention' : type === 'linear_attention' ? 'Linear Attention' : sliding ? 'Sliding Attention' : 'Full Attention'
    const g = header(`L${i}`, 'block', `L${i}`, [i], sliding ? 'sliding' : 'full', sublabel)
    const [x0, x1] = fit(start, x, g)
    x = x1
    groups.push({ ...g, x0, x1, parts: [], branches: [a, m] })
  }

  for (let i = 0; i < L; i++) block(i)

  streamGroup(header('head', 'head', 'Output', [], null), [
    {
      op: 'RMSNorm', slabs: [xn], shape: `${H}`, dtype: 'bf16',
      weights: { bf16: H * 2 },
    },
    {
      op: 'Output', slabs: [{ dim: V }], shape: `${V}`, dtype: dt('lm_head'),
      weights: wt('lm_head', V * H),
    },
    { op: 'Softmax', slabs: [{ dim: V }], shape: `${V}`, dtype: 'bf16' },
  ])
  const head = groups[groups.length - 1]

  return {
    groups,
    stream: [stream0, head.parts[0].x0 - 2],
    width: x + PAD,
    height: HEIGHT,
  }
}

/**
 * Memory tape under the diagram `groups` came from: one bar per group, segments ∝ bytes with a 4 px floor; each block
 * adds its KV cache for `kv.seqs` sequences of `kv.ctx` tokens. Separate from `networkLayout` so a new KV setup redraws only the tape.
 */
export function memoryTape(c: GptOssConfig, groups: Group[], kv: KvSetup): MemoryTape {
  return {
    barY0: TAPE_TOP,
    barY1: TAPE_TOP + BAR_H,
    bars: groups.map((g, gi) => {
      // One continuous tape: each bar reaches halfway to its neighbours instead of stopping at the group's own extent.
      const bx0 = gi === 0 ? g.x0 : (groups[gi - 1].x1 + g.x0 + TAPE_SEAM) / 2
      const bx1 = gi === groups.length - 1 ? g.x1 : (g.x1 + groups[gi + 1].x0 - TAPE_SEAM) / 2
      const segs = groupMemory(c, g.kind === 'block' ? g.layers[0] : g.kind)
      const cache = g.kind === 'block' ? groupKvCache(c, g.layers[0], kv) : undefined
      const bytes = segs.map((s) => s.bytes)
      const widths = cache
        ? segmentWidths([...bytes, cache.bytes], bx1 - bx0 - KV_GAP, MIN_SEG)
        : segmentWidths(bytes, bx1 - bx0, MIN_SEG)
      let sx = bx0
      const segments = segs.map((s, i) => {
        const x0 = sx
        sx += widths[i]
        return { ...s, x0, x1: sx }
      })
      const bar: MemoryBar = { groupId: g.id, label: g.label, x0: bx0, x1: cache ? sx : bx1, segments }
      if (cache) bar.kv = { ...cache, x0: sx + KV_GAP, x1: bx1 }
      return bar
    }),
  }
}

/**
 * Widths summing to `width`, linear in `bytes` except that none falls below `min`: segments under the floor are pinned
 * to `min` and the rest share what is left, repeated until none is under. Equal widths when the floors alone fill `width`.
 */
export function segmentWidths(bytes: number[], width: number, min: number): number[] {
  if (bytes.length * min >= width) return bytes.map(() => width / bytes.length)
  const floored = new Set<number>()
  for (;;) {
    const free = width - floored.size * min
    const rest = bytes.reduce((s, b, i) => (floored.has(i) ? s : s + b), 0)
    const widths = bytes.map((b, i) => (floored.has(i) ? min : (free * b) / rest))
    const under = widths.flatMap((w, i) => (!floored.has(i) && w < min ? [i] : []))
    if (!under.length) return widths
    for (const i of under) floored.add(i)
  }
}

/** Group drawn for a layer index, or the embedding (-1) / head (≥ L) flow steps. */
export function groupForStep(groups: Group[], step: number, L: number): Group | undefined {
  if (step < 0) return groups.find((g) => g.kind === 'embed')
  if (step >= L) return groups.find((g) => g.kind === 'head')
  return groups.find((g) => g.layers.includes(step))
}

/** One wire of a group, in diagram units: a residual stretch, a tap dot, an arrow (polyline with arrowhead) or a ⊕. */
export type Wire =
  | { kind: 'stream'; x1: number; x2: number }
  | { kind: 'tap'; x: number }
  | { kind: 'arrow'; points: [number, number][] }
  | { kind: 'junction'; x: number; stage: number }

/** One beat of the token's path through a group: a part it reaches, or the wires that carry it on (lit together). */
export type FlowItem = { kind: 'part'; part: Part } | { kind: 'wires'; wires: Wire[] }

/**
 * A group's parts and wires in the order the token reaches them, one beat each: a part, the arrow out of it, the next
 * part, and so on. On the stream the first part comes first. In a block each branch starts with its tap and the arrow
 * into its first part, and ends with the arrow out, the residual stretch into its ⊕, then the ⊕.
 */
export function flowSequence(g: Group): FlowItem[] {
  const arrow = (points: [number, number][]): FlowItem => ({ kind: 'wires', wires: [{ kind: 'arrow', points }] })
  /** Each part, after the arrow from the one before it (the first part stands alone). */
  const chain = (parts: Part[], y: number) => parts.flatMap((p, k): FlowItem[] => [
    ...(k > 0 ? [arrow([[parts[k - 1].frontX1, y], [p.x0 - 1, y]])] : []),
    { kind: 'part', part: p },
  ])
  if (g.branches.length === 0) return chain(g.parts, CY)
  return g.branches.flatMap((b, i): FlowItem[] => {
    const first = b.parts[0]
    const last = b.parts[b.parts.length - 1]
    return [
      { kind: 'wires', wires: [{ kind: 'tap', x: b.tapX }, { kind: 'arrow', points: [[b.tapX, CY], [b.tapX, BY], [first.x0 - 1, BY]] }] },
      ...chain(b.parts, BY),
      arrow([[last.frontX1, BY], [b.joinX, BY], [b.joinX, CY - JUNCTION_R - 1]]),
      // From the previous ⊕'s rim, so no stretch crosses an earlier junction.
      { kind: 'wires', wires: [{ kind: 'stream', x1: i === 0 ? b.tapX : g.branches[i - 1].joinX + JUNCTION_R, x2: b.joinX }] },
      { kind: 'wires', wires: [{ kind: 'junction', x: b.joinX, stage: b.joinStage }] },
    ]
  })
}

/** The token's front after beat `it`, in diagram x: a part's right face, or the furthest its wires reach. */
export function headX(it: FlowItem): number {
  if (it.kind === 'part') return it.part.x1
  return Math.max(...it.wires.map((w) => (w.kind === 'stream' ? w.x2 : w.kind === 'arrow' ? w.points[w.points.length - 1][0] : w.kind === 'junction' ? w.x + JUNCTION_R : w.x)))
}

/** Beats lit up to and including inspector step `stage`: its part, or its branch's ⊕; the first beat if no beat has it. */
export function beatOfStage(g: Group, items: FlowItem[], stage: number): number {
  const i = items.findIndex((it) => it.kind === 'part'
    ? it.part.stage === stage
    : it.wires.some((w) => w.kind === 'junction' && g.branches.some((b) => b.joinX === w.x && b.joinStage === stage)))
  return Math.max(1, i + 1)
}

/** Beats lit when the token's front is at diagram x: every beat whose front `headX` is at or before x, at least 1, at most all. */
export function beatAtX(items: FlowItem[], x: number): number {
  const n = items.filter((it) => headX(it) <= x).length
  return Math.min(items.length, Math.max(1, n))
}

/** An inspector step on a group's path: a part with an op label, or a branch's ⊕. */
export type StepMark = { kind: 'part'; part: Part } | { kind: 'join'; branch: Branch }

/** The inspector step a beat completes: a part with an op label, or a branch's ⊕; undefined for arrows, taps, stretches and unlabelled parts. */
export function stepMarkOf(g: Group, it: FlowItem): StepMark | undefined {
  if (it.kind === 'part') return it.part.op ? { kind: 'part', part: it.part } : undefined
  const j = it.wires.find((w) => w.kind === 'junction')
  const b = j && g.branches.find((x) => x.joinX === j.x)
  return b ? { kind: 'join', branch: b } : undefined
}

/** The step of the latest lit beat that has one: a part with an op label, or a ⊕. Arrows and taps keep the one before. */
export function lastStep(g: Group, lit: FlowItem[]): StepMark | undefined {
  for (let i = lit.length - 1; i >= 0; i--) {
    const s = stepMarkOf(g, lit[i])
    if (s) return s
  }
  return undefined
}

/** A group's path cut at its inspector steps: each step's number and the beats up to and including it. Beats before a step belong to it, so a step's span ends on the beat that lights it; beats after the last step join the last span. */
export interface StageSpan { stage: number; end: number }
export function stageSpans(g: Group, items: FlowItem[]): StageSpan[] {
  const spans: StageSpan[] = []
  items.forEach((it, i) => {
    const s = stepMarkOf(g, it)
    if (s) spans.push({ stage: s.kind === 'part' ? s.part.stage : s.branch.joinStage, end: i + 1 })
  })
  if (spans.length) spans[spans.length - 1].end = items.length
  return spans
}

/** The two groups outside the decoder stack. */
export type End = 'embed' | 'head'
/** What the diagram and sidebar can select: a decoder layer, or one of the ends. */
export type Target = number | End
/** The timeline cell / selection target a group stands for: a block's first layer, or the end itself. */
export const targetOf = (g: Group): Target => (g.kind === 'block' ? g.layers[0] : g.kind)

export const isEnd = (s: string | null): s is End => s === 'embed' || s === 'head'
