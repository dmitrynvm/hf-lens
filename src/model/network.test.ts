import { describe, expect, it } from 'vitest'
import { GPT_OSS_120B, GPT_OSS_20B, KIMI_K3, MINIMAX_M3_1_FLASH, type GptOssConfig } from './config'
import { axisLength, beatAtX, beatOfStage, CAP_PITCH, CY, flowSequence, GROUP_BG_BOTTOM, groupForStep, headX, JUNCTION_R, KV_GAP, lastStep, memoryTape, networkLayout, segmentWidths, stageSpans, TAPE_SEAM, TAPE_TOP, textWidth, TOKENS, type FlowItem, type Part, type Slab } from './network'
import type { KvSetup } from './kvcache'
import { modelKvCache } from './memory'
import { DTYPES, layerMemory } from './params'
import { endStages, layerStages } from './stages'

describe('networkLayout', () => {
  it('draws every block between the embedding and the head, each in its own group', () => {
    for (const c of [GPT_OSS_120B, GPT_OSS_20B]) {
      const L = c.num_hidden_layers
      const { groups } = networkLayout(c, 1)
      expect(groups.map((g) => g.label)).toEqual(['Input', ...Array.from({ length: L }, (_, i) => `L${i}`), 'Output'])
      expect(groups.flatMap((g) => g.layers)).toEqual(Array.from({ length: L }, (_, i) => i))
    }
  })

  it('gives every block two branches, each rejoining the stream at a junction past its slabs', () => {
    for (const g of networkLayout(GPT_OSS_120B, 1).groups.filter((g) => g.kind === 'block')) {
      expect(g.branches).toHaveLength(2)
      for (const b of g.branches) {
        expect(b.tapX).toBeLessThan(b.parts[0].x0)
        expect(b.joinX).toBeGreaterThan(b.parts[b.parts.length - 1].x1)
      }
    }
  })

  it('numbers every op and ⊕ by its Layer Inspector step, so a click lands on the right card', () => {
    for (const c of [GPT_OSS_120B, GPT_OSS_20B, KIMI_K3, MINIMAX_M3_1_FLASH]) {
      const lead = c.attn_res_block_size ? 2 : 1
      for (const g of networkLayout(c, 2).groups) {
        const steps = g.kind === 'block' ? layerStages(c, g.layers[0]) : endStages(c, g.kind)
        const order = g.kind === 'block' ? g.branches.flatMap((b) => [...b.parts.map((p) => p.stage), b.joinStage]) : g.parts.map((p) => p.stage)
        expect(order, g.label).toEqual(steps.map((_, i) => i + 1))
        // A card titled by its role (Normalization, Projection, Positional encoding, Grouping, Scoring, Prediction) keeps the diagram op's name as its tag.
        const named = (s: (typeof steps)[number]) => ({ Normalization: 'RMSNorm', Projection: 'Q_proj, K_proj, V_proj', 'Positional encoding': 'RoPE', Grouping: 'GQA', Scoring: 'Q·Kᵀ', Prediction: 'Softmax' } as Record<string, string>)[s.title] ?? s.title
        for (const p of [...g.parts, ...g.branches.flatMap((b) => b.parts)]) expect(named(steps[p.stage - 1]), `${g.label} step ${p.stage}`).toBe(p.op)
        for (const b of g.branches) {
          expect(steps[b.joinStage - 1].kind).toBe('residual')
          for (const p of b.parts.slice(lead)) {
            expect(p.x0).toBeGreaterThanOrEqual(b.section.x0)
            expect(p.x1).toBeLessThanOrEqual(b.section.x1)
          }
        }
      }
    }
  })

  it('names each tensor of a multi-tensor part over its own slab, under the op label', () => {
    for (const c of [GPT_OSS_120B, KIMI_K3, MINIMAX_M3_1_FLASH]) {
      for (const g of networkLayout(c, 2).groups) {
        for (const p of [...g.parts, ...g.branches.flatMap((b) => b.parts)]) {
          if (p.slabs.length < 2) {
            expect(p.nameY).toBeUndefined()
            continue
          }
          const names = p.slabs.map((s) => s.name)
          expect(new Set(names).size, `${g.id} ${p.op}`).toBe(names.length)
          // 10px caps over the slabs' back edges, clear of the 11px op label's descenders.
          expect(p.nameY! - 10, `${g.id} ${p.op}`).toBeGreaterThanOrEqual(p.opY)
          for (const s of p.slabs) expect(p.nameY!).toBeLessThan(s.y - s.h / 2 - s.d / 2)
        }
      }
    }
  })

  it('draws [T, d] activations flat and [T, n, m] ones as decks of n flat slices, side by side along x', () => {
    const { groups } = networkLayout(GPT_OSS_120B, 1)
    const [attn, moe] = groups.find((g) => g.id === 'L0')!.branches
    const qkv = attn.parts[1]
    // 64 query heads and 8 KV heads: 3 slices, a gap, the last.
    expect(qkv.slabs.map((s) => [s.deck!.at.length, s.deck!.gap])).toEqual([[4, 3], [4, 3], [4, 3]])
    for (const s of qkv.slabs) expect(s.d).toBe(s.deck!.at[s.deck!.at.length - 1])
    for (const s of qkv.slabs) expect(s.y).toBe(qkv.slabs[0].y)
    // Each starts past the previous deck's last slice.
    qkv.slabs.slice(1).forEach((s, i) => expect(s.x).toBeGreaterThan(qkv.slabs[i].x + qkv.slabs[i].w + qkv.slabs[i].d / 2))
    const embed = groups[0].parts[1]
    expect(embed.slabs[0].d).toBe(0)
    expect(embed.x1).toBe(embed.frontX1)
    const experts = moe.parts.filter((p) => p.experts)
    expect(experts.map((p) => p.op)).toEqual(['Gate_up'])
    expect(experts[0].slabs[0].deck!.at).toHaveLength(4)
    expect(experts[0].slabs[0].deck!.gap).toBeUndefined()
    attn.parts.slice(1).forEach((p, i) => expect(p.x0).toBeGreaterThan(attn.parts[i].x1))
  })

  it('draws equal axes at equal lengths: a q slice for 64 tokens is square, gate_up one doubling taller than SwiGLU', () => {
    const { groups } = networkLayout(GPT_OSS_120B, 64)
    const [attn, moe] = groups.find((g) => g.id === 'L0')!.branches
    const [q, k, v] = attn.parts[1].slabs
    // [64 tokens, 64 heads, 64 head_dim]: each slice's front is T × head_dim.
    expect(q.h).toBe(q.w)
    expect([k.h, v.h]).toEqual([q.h, q.h])
    expect(k.d).toBe(v.d)
    expect(q.d).toBe(k.d) // both elided to the same deck
    // [T, 4, 5760] vs [T, 4, 2880]
    expect(moe.parts[4].slabs[0].h - moe.parts[5].slabs[0].h).toBeCloseTo(3, 9)
    expect(moe.parts[4].slabs[0].d).toBe(moe.parts[5].slabs[0].d)
  })

  it('draws the token axis T as every slab\'s front width, leaving heights and depths alone', () => {
    const one = networkLayout(GPT_OSS_120B, 1).groups.find((g) => g.id === 'L0')!.branches[0].parts[1]
    const many = networkLayout(GPT_OSS_120B, 128).groups.find((g) => g.id === 'L0')!.branches[0].parts[1]
    expect(one.slabs.map((s) => s.w)).toEqual([9, 9, 9])
    expect(many.slabs.map((s) => s.w)).toEqual([30, 30, 30])
    expect(many.slabs.map((s) => [s.h, s.d])).toEqual(one.slabs.map((s) => [s.h, s.d]))
    // q, k and v still sit side by side: each starts past the previous box's side face.
    many.slabs.slice(1).forEach((s, i) => expect(s.x).toBeGreaterThan(many.slabs[i].x + many.slabs[i].w + many.slabs[i].d / 2))
  })

  it('lays groups out left to right without overlap, for one token and the full context', () => {
    for (const T of [1, GPT_OSS_120B.max_position_embeddings]) {
      const { groups, width } = networkLayout(GPT_OSS_120B, T)
      groups.slice(1).forEach((g, i) => expect(g.x0).toBeGreaterThan(groups[i].x1))
      for (const b of groups.flatMap((g) => g.branches)) b.parts.slice(1).forEach((p, i) => expect(p.x0).toBeGreaterThan(b.parts[i].x1))
      expect(width).toBeGreaterThan(groups[groups.length - 1].x1)
    }
  })

  it('keeps op labels and captions apart on each level', () => {
    for (const c of [GPT_OSS_120B, GPT_OSS_20B]) {
      for (const T of [1, c.max_position_embeddings]) {
        const parts = networkLayout(c, T).groups.flatMap((g) => [...g.parts, ...g.branches.flatMap((b) => b.parts)])
        for (const level of [true, false]) {
          const onLevel = parts.filter((p) => (p.slabs[0].y === CY) === level)
          const apart = (spans: [number, number][]) => {
            const sorted = spans.filter((s) => s[1] > s[0]).sort((a, b) => a[0] - b[0])
            sorted.slice(1).forEach((s, i) => expect(s[0]).toBeGreaterThanOrEqual(sorted[i][1]))
          }
          apart(onLevel.map((p: Part) => [p.opX - p.opW / 2, p.opX + p.opW / 2]))
          apart(onLevel.map((p: Part) => [(p.x0 + p.x1) / 2 - p.capW / 2, (p.x0 + p.x1) / 2 + p.capW / 2]))
        }
      }
    }
  })

  it('keeps branch captions clear of the tap and join wires', () => {
    for (const c of [GPT_OSS_120B, GPT_OSS_20B]) {
      for (const T of [1, c.max_position_embeddings]) {
        for (const b of networkLayout(c, T).groups.flatMap((g) => g.branches)) {
          for (const p of b.parts.filter((p) => p.capW > 0)) {
            const capX = (p.x0 + p.x1) / 2
            expect(capX - p.capW / 2).toBeGreaterThan(b.tapX)
            expect(capX + p.capW / 2).toBeLessThan(b.joinX - JUNCTION_R)
          }
          for (const p of b.parts.filter((p) => p.opW > 0)) {
            expect(p.opX - p.opW / 2).toBeGreaterThan(b.tapX)
            expect(p.opX + p.opW / 2).toBeLessThan(b.joinX)
          }
        }
      }
    }
  })

  it('keeps every slab vertically clear of its op label above and caption below', () => {
    for (const c of [GPT_OSS_120B, GPT_OSS_20B, KIMI_K3, MINIMAX_M3_1_FLASH]) {
      const parts = networkLayout(c, 1).groups.flatMap((g) => [...g.parts, ...g.branches.flatMap((b) => b.parts)])
      for (const p of parts) {
        const topY = Math.min(...p.slabs.map((s) => s.y - s.h / 2 - s.d / 2))
        const botY = Math.max(...p.slabs.map((s) => s.y + s.h / 2))
        if (p.op) expect(topY).toBeGreaterThanOrEqual(p.opY + 6)
        if (p.captions.length) expect(botY).toBeLessThanOrEqual(p.captionY - 7)
      }
    }
  })

  it("fits each group's label inside its bracket", () => {
    for (const c of [GPT_OSS_120B, GPT_OSS_20B]) {
      for (const g of networkLayout(c, 1).groups) expect(g.x1 - g.x0).toBeGreaterThanOrEqual(textWidth(g.label, 18, 0.6))
    }
  })

  it('maps flow steps to the embedding, each block or the head', () => {
    const { groups } = networkLayout(GPT_OSS_120B, 1)
    expect(groupForStep(groups, -1, 36)?.kind).toBe('embed')
    expect(groupForStep(groups, 7, 36)?.label).toBe('L7')
    expect(groupForStep(groups, 36, 36)?.kind).toBe('head')
  })

  /** A sequence as `part`, or its wire kinds joined by `+`. */
  const beats = (items: FlowItem[]) => items.map((it) => (it.kind === 'part' ? 'part' : it.wires.map((w) => w.kind).join('+')))
  /** n parts with an arrow between each pair. */
  const chain = (n: number) => ['part', ...Array.from({ length: n - 1 }, () => ['arrow', 'part']).flat()]

  it("lights a block one beat at a time in token order: tap and arrow in, part, arrow, part…, arrow out, the residual, its ⊕", () => {
    const l0 = networkLayout(GPT_OSS_120B, 2).groups.find((g) => g.id === 'L0')!
    const branch = (n: number) => ['tap+arrow', ...chain(n), 'arrow', 'stream', 'junction']
    const [attn, moe] = l0.branches
    expect(beats(flowSequence(l0))).toEqual([...branch(attn.parts.length), ...branch(moe.parts.length)])
    const second = flowSequence(l0)[branch(attn.parts.length).length + chain(moe.parts.length).length + 2]
    expect(second).toEqual({ kind: 'wires', wires: [{ kind: 'stream', x1: attn.joinX + JUNCTION_R, x2: moe.joinX }] })
  })

  it('lights the embedding and head from their first part, then each arrow before the part it reaches', () => {
    const { groups } = networkLayout(GPT_OSS_120B, 2)
    for (const g of [groups[0], groups.at(-1)!]) expect(beats(flowSequence(g)), g.label).toEqual(chain(g.parts.length))
  })

  it('reaches each part by the arrow just before it, every arrow with room for its head', () => {
    for (const c of [GPT_OSS_120B, GPT_OSS_20B, KIMI_K3, MINIMAX_M3_1_FLASH]) {
      for (const g of networkLayout(c, 2).groups) {
        const items = flowSequence(g)
        items.forEach((it, i) => {
          if (it.kind === 'part') {
            if (i === 0) return // the stream's first part has no arrow in
            const before = items[i - 1]
            const ends = before.kind === 'wires' ? before.wires.map((w) => w.kind === 'arrow' && w.points[w.points.length - 1][0]) : []
            expect(ends, `${g.label} ${it.part.op}`).toContain(it.part.x0 - 1)
          } else {
            for (const w of it.wires) if (w.kind === 'arrow' && w.points.length === 2) expect(w.points[1][0] - w.points[0][0]).toBeGreaterThanOrEqual(10)
          }
        })
      }
    }
  })

  it("scrubbing to a stage's front lands on the beat that stage lights up to", () => {
    const l0 = networkLayout(GPT_OSS_120B, TOKENS).groups.find((g) => g.id === 'L0')!
    const items = flowSequence(l0)
    const stages = [...l0.parts, ...l0.branches.flatMap((b) => b.parts)].map((p) => p.stage).concat(l0.branches.map((b) => b.joinStage))
    expect(stages.length).toBeGreaterThan(0)
    for (const s of stages) {
      const b = beatOfStage(l0, items, s)
      expect(beatAtX(items, headX(items[b - 1])), `stage ${s}`).toBe(b)
    }
  })

  it('cuts each path into spans that end on the beat lighting their step, as lastStep reads it', () => {
    for (const g of networkLayout(GPT_OSS_120B, 2).groups) {
      const items = flowSequence(g)
      const spans = stageSpans(g, items)
      expect(spans.length, g.label).toBeGreaterThan(0)
      spans.slice(1).forEach((s, i) => expect(s.end, g.label).toBeGreaterThan(spans[i].end))
      expect(spans.at(-1)!.end, g.label).toBe(items.length)
      if (g.id === 'L0') expect(spans.map((s) => s.stage)).toEqual(Array.from({ length: 18 }, (_, i) => i + 1))
      for (let b = 1; b <= items.length; b++) {
        const m = lastStep(g, items.slice(0, b))
        const want = m && (m.kind === 'part' ? m.part.stage : m.branch.joinStage)
        expect(spans.findLast((s) => s.end <= b)?.stage, `${g.label} beat ${b}`).toBe(want)
      }
    }
  })

  it('draws every op of every block, the router and its gating included', () => {
    for (const c of [GPT_OSS_120B, GPT_OSS_20B]) {
      const { groups } = networkLayout(c, 1)
      for (const g of groups.filter((g) => g.kind === 'block')) {
        expect(g.branches[0].parts.map((p) => p.op)).toEqual(['RMSNorm', 'Q_proj, K_proj, V_proj', 'RoPE', 'GQA', 'Q·Kᵀ', 'Softmax', 'P·V', 'O_proj'])
        expect(g.branches[1].parts.map((p) => p.op)).toEqual(['RMSNorm', 'Router', 'TopK', 'Softmax', 'Gate_up', 'SwiGLU', 'Down', 'Weighted sum'])
      }
      expect(groups[0].parts.map((p) => p.op)).toEqual(['Tokenize', 'Embed'])
      expect(groups.at(-1)!.parts.map((p) => p.op)).toEqual(['RMSNorm', 'Output', 'Softmax'])
    }
  })

  it("draws every weight of a block in its ops: their bytes add up to the layer's", () => {
    for (const c of [GPT_OSS_120B, GPT_OSS_20B, KIMI_K3, MINIMAX_M3_1_FLASH]) {
      for (const g of networkLayout(c, 1).groups.filter((g) => g.kind === 'block')) {
        const parts = g.branches.flatMap((b) => b.parts).filter((p) => p.weights)
        const sum = parts.reduce((acc, p) => acc + DTYPES.reduce((s, d) => s + p.weights![d], 0), 0)
        expect(sum).toBe(layerMemory(c, g.layers[0]).bytes)
      }
    }
  })

  it('captions every activation with its shape over the symbolic token axis, then its dtype: the weights\', or the activation\'s for weightless ops', () => {
    const { groups } = networkLayout(GPT_OSS_120B, 128)
    const [attn, moe] = groups.find((g) => g.id === 'L0')!.branches
    expect(groups[0].parts[0].captions).toEqual(['T', 'int64'])
    expect(groups[0].parts[1].captions).toEqual(['T×2880', 'bf16'])
    // q, k and v together; RoPE turns q and k, with no weights: its line is the activation's bf16.
    expect(attn.parts[1].captions).toEqual(['T×(64+8+8)×64', 'bf16'])
    expect(attn.parts[2].captions).toEqual(['T×(64+8)×64', 'bf16'])
    // The router's 128 logits, the top 4 and their gate weights, then each token's top-4 experts stored as MXFP4.
    expect(moe.parts.slice(1, 4).map((p) => p.captions)).toEqual([['T×128', 'bf16'], ['T×4', 'bf16'], ['T×4', 'bf16']])
    expect(moe.parts[4].captions).toEqual(['T×4×5760', 'mxfp4'])
    expect(moe.parts[5].captions).toEqual(['T×4×2880', 'bf16'])
    expect(groups.at(-1)!.parts[2].captions).toEqual(['T×201088', 'bf16'])
    for (const c of [GPT_OSS_120B, KIMI_K3, MINIMAX_M3_1_FLASH])
      for (const g of networkLayout(c, 2).groups) for (const p of [...g.parts, ...g.branches.flatMap((b) => b.parts)]) expect(p.captions).toHaveLength(2)
  })

  it('draws every axis of an activation as an edge: T across, the last axis up, the one before it as a deck', () => {
    const { groups } = networkLayout(GPT_OSS_120B, 128)
    const [attn, moe] = groups.find((g) => g.id === 'L0')!.branches
    const axes = (s: Slab) => [s.w, s.h, s.deck?.at.length ?? 1]
    // [T] token ids: a run of unit squares, the same at any T, so they read as a sequence.
    expect(axes(groups[0].parts[0].slabs[0])).toEqual([4 * axisLength(1) + 3 * 2, axisLength(1), 1])
    // [T, 2880]: a flat tile 2880 tall.
    expect(axes(groups[0].parts[1].slabs[0])).toEqual([axisLength(128), axisLength(2880), 1])
    // [T, 64, 64] queries and [T, 4, 5760] experts: decks, 4 of the 64 heads drawn.
    expect(axes(attn.parts[1].slabs[0])).toEqual([axisLength(128), axisLength(64), 4])
    expect(axes(moe.parts[4].slabs[0])).toEqual([axisLength(128), axisLength(5760), 4])
    // Sliding scores see at most the 128-token window.
    expect(groups.find((g) => g.id === 'L0')!.attention).toBe('sliding')
    expect(attn.parts.find((p) => p.op === 'Q·Kᵀ')!.slabs[0].h).toBe(axisLength(128))
  })

  it('keeps branch captions between the tallest slab and the residual stream', () => {
    for (const c of [GPT_OSS_120B, GPT_OSS_20B, KIMI_K3, MINIMAX_M3_1_FLASH]) {
      for (const p of networkLayout(c, 1).groups.flatMap((g) => g.branches.flatMap((b) => b.parts))) {
        const slabBottom = Math.max(...p.slabs.map((s) => s.y + s.h / 2))
        expect(p.captionY - 9).toBeGreaterThan(slabBottom) // ~9 units of glyph above the baseline
        expect(p.captionY + (p.captions.length - 1) * CAP_PITCH).toBeLessThan(CY - 9)
      }
    }
  })

  it('lays out Kimi-K3: AttnRes before each norm, KDA and MLA attention, dense L0, latent MoE with shared experts', () => {
    const { groups } = networkLayout(KIMI_K3, 1)
    expect(groups).toHaveLength(95)
    const ops = (id: string) => groups.find((g) => g.id === id)!.branches.map((b) => b.parts.map((p) => p.op))
    const kda = ['AttnRes', 'RMSNorm', 'Q_proj, K_proj, V_proj', 'Conv·SiLU', 'L2Norm', 'Decay α', 'Sigmoid β', 'Delta rule', 'Norm·Gate', 'O_proj']
    const latentMoe = [
      'AttnRes', 'RMSNorm', 'Router', 'Sigmoid', 'TopK', 'Normalize', 'Latent_down', 'Gate_up', 'SiTU', 'Down', 'Weighted sum',
      'Latent_up', 'Shared gate_up', 'SiTU', 'Shared down', 'Add',
    ]
    expect(ops('L0')).toEqual([kda, ['AttnRes', 'RMSNorm', 'Gate_up', 'SiTU', 'Down']])
    expect(ops('L1')).toEqual([kda, latentMoe])
    expect(ops('L3')).toEqual([['AttnRes', 'RMSNorm', 'Q_a', 'Q_b', 'KV_a', 'KV_b', 'RoPE', 'Q·Kᵀ', 'Softmax', 'P·V', 'Gate', 'O_proj'], latentMoe])
  })

  it('lays out MiniMax: the sparse index and its block top-k, dense L0–L2, sigmoid routing and a shared expert', () => {
    const { groups } = networkLayout(MINIMAX_M3_1_FLASH, 1)
    expect(groups).toHaveLength(62)
    const ops = (id: string) => groups.find((g) => g.id === id)!.branches.map((b) => b.parts.map((p) => p.op))
    const msa = ['RMSNorm', 'Q_proj, K_proj, V_proj', 'QK-Norm', 'RoPE', 'Index q·k', 'Block scores', 'TopK', 'GQA', 'Q·Kᵀ', 'Softmax', 'P·V', 'O_proj']
    expect(ops('L0')).toEqual([msa, ['RMSNorm', 'Gate_up', 'SwiGLU', 'Down']])
    expect(ops('L3')).toEqual([msa, [
      'RMSNorm', 'Router', 'Sigmoid', 'TopK', 'Normalize', 'Gate_up', 'SwiGLU', 'Down', 'Weighted sum', 'Shared gate_up', 'SwiGLU', 'Shared down', 'Add',
    ]])
  })
})

describe('axisLength', () => {
  it('adds 3 units per doubling from 9 at size 1, so the largest vocab still fits uncut', () => {
    expect(axisLength(1)).toBe(9)
    expect(axisLength(64)).toBe(27)
    expect(axisLength(5760) - axisLength(2880)).toBeCloseTo(3, 9)
    expect(axisLength(201088)).toBeLessThan(axisLength(2 ** 18))
  })
})

describe('memory tape', () => {
  const configs = [GPT_OSS_120B, GPT_OSS_20B, KIMI_K3, MINIMAX_M3_1_FLASH]
  const setupOf = (c: GptOssConfig, kv: Partial<KvSetup> = {}): KvSetup => ({ ctx: c.max_position_embeddings, dtype: 'bf16', seqs: 1, ...kv })
  const tapeOf = (c: GptOssConfig, kv: Partial<KvSetup> = {}) => {
    const { groups } = networkLayout(c, 1)
    return { groups, memory: memoryTape(c, groups, setupOf(c, kv)) }
  }

  it('draws one bar per group, reaching within half a seam of its edges with its KV segment and meeting its neighbours a seam apart, segments tiling it with a 4 px floor', () => {
    for (const c of configs) {
      const { groups, memory } = tapeOf(c)
      expect(memory.bars).toHaveLength(groups.length)
      expect(memory.bars[0].x0).toBe(groups[0].x0)
      expect(memory.bars.at(-1)!.x1).toBe(groups.at(-1)!.x1)
      memory.bars.forEach((bar, gi) => {
        expect(bar.x0).toBeLessThanOrEqual(groups[gi].x0 + TAPE_SEAM / 2)
        expect(bar.kv?.x1 ?? bar.x1).toBeGreaterThanOrEqual(groups[gi].x1 - TAPE_SEAM / 2)
        if (gi > 0) expect(bar.x0 - (memory.bars[gi - 1].kv?.x1 ?? memory.bars[gi - 1].x1)).toBeCloseTo(TAPE_SEAM, 9)
        const segs = bar.segments
        expect(segs[0].x0).toBe(bar.x0)
        expect(segs.at(-1)!.x1).toBeCloseTo(bar.x1, 9)
        segs.forEach((s, i) => {
          if (i > 0) expect(s.x0).toBeCloseTo(segs[i - 1].x1, 9)
          expect(s.x1 - s.x0).toBeGreaterThanOrEqual(4 - 1e-9)
        })
      })
    }
  })

  it("sets each block's KV cache apart after its weights, on the same byte scale", () => {
    for (const c of configs) {
      const { groups, memory } = tapeOf(c)
      memory.bars.forEach((bar, gi) => {
        if (groups[gi].kind !== 'block') {
          expect(bar.kv).toBeUndefined()
          return
        }
        const kv = bar.kv!
        expect(kv.x0 - bar.x1).toBeCloseTo(KV_GAP, 9)
        expect(kv.x1 - kv.x0).toBeGreaterThanOrEqual(4 - 1e-9)
      })
    }
    // L1 is full attention: a 256 MiB cache at 131,072 tokens, wide enough that neither it nor the idle experts is floored.
    const l1 = tapeOf(GPT_OSS_120B).memory.bars.find((b) => b.label === 'L1')!
    const kv = l1.kv!
    const idle = l1.segments.find((s) => s.part === 'experts_idle')!
    expect(kv.bytes).toBe(256 * 2 ** 20)
    expect((kv.x1 - kv.x0) / kv.bytes).toBeCloseTo((idle.x1 - idle.x0) / idle.bytes, 9)
  })

  it('sizes the KV cache for the given context: a shorter one narrows the KV segment and hands the room to the weights', () => {
    const full = tapeOf(GPT_OSS_120B).memory.bars.find((b) => b.label === 'L1')!
    const short = tapeOf(GPT_OSS_120B, { ctx: 32768 }).memory.bars.find((b) => b.label === 'L1')!
    const kv = short.kv!
    const idle = short.segments.find((s) => s.part === 'experts_idle')!
    expect(kv.bytes).toBe(64 * 2 ** 20)
    expect(kv.title).toContain('at 32,768 tokens: 64.00 MiB')
    expect(kv.x1).toBe(full.kv!.x1)
    expect(short.x1).toBeGreaterThan(full.x1)
    expect((kv.x1 - kv.x0) / kv.bytes).toBeCloseTo((idle.x1 - idle.x0) / idle.bytes, 9)
  })

  it("sums the blocks' KV segments to the Network map's KV cache, for any context, dtype and sequences", () => {
    for (const c of configs) {
      for (const kv of [{}, { ctx: 32768 }, { dtype: 'fp8', seqs: 4 }] satisfies Partial<KvSetup>[]) {
        const sum = tapeOf(c, kv).memory.bars.reduce((s, b) => s + (b.kv?.bytes ?? 0), 0)
        expect(sum).toBe(modelKvCache(c, setupOf(c, kv)).bytes)
      }
    }
  })

  it('multiplies each block\'s KV by the sequences held', () => {
    const l1 = tapeOf(GPT_OSS_120B, { dtype: 'fp8', seqs: 4 }).memory.bars.find((b) => b.label === 'L1')!
    expect(l1.kv!.bytes).toBe(512 * 2 ** 20)
  })

  it('splits each block into its tensor weight sizes summing to the block memory', () => {
    for (const c of [GPT_OSS_120B, GPT_OSS_20B]) {
      const { groups } = networkLayout(c, 1)
      const mem = layerMemory(c)
      for (const g of groups.filter((g) => g.kind === 'block')) {
        const parts = g.branches.flatMap((b) => b.parts).filter((p) => p.weights)
        const sum = parts.reduce((acc, p) => acc + DTYPES.reduce((s, d) => s + p.weights![d], 0), 0)
        expect(sum).toBe(mem.bytes)
      }
    }
  })
})

describe('segmentWidths', () => {
  it('scales widths by bytes, pinning tiny segments at the floor', () => {
    const w = segmentWidths([1, 1e6, 3e6, 0.5], 100, 4)
    ;[4, 23, 69, 4].forEach((v, i) => expect(w[i]).toBeCloseTo(v, 9))
  })

  it('splits evenly when the floors alone fill the width', () => {
    for (const v of segmentWidths([1, 2, 3], 10, 4)) expect(v).toBeCloseTo(10 / 3, 9)
  })
})

describe('group background', () => {
  it('holds every part caption and stays above the tape', () => {
    for (const c of [GPT_OSS_120B, GPT_OSS_20B, KIMI_K3, MINIMAX_M3_1_FLASH]) {
      for (const g of networkLayout(c, TOKENS).groups) {
        for (const part of [...g.parts, ...g.branches.flatMap((b) => b.parts)]) expect(part.captionY + (part.captions.length - 1) * CAP_PITCH + 4).toBeLessThanOrEqual(GROUP_BG_BOTTOM)
      }
    }
    expect(GROUP_BG_BOTTOM).toBeLessThan(TAPE_TOP)
  })
})
