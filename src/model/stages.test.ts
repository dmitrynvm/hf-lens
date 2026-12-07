import katex from 'katex'
import { describe, expect, it } from 'vitest'
import { BUILTIN_MODELS, GPT_OSS_120B, KIMI_K3, MINIMAX_M3_1_FLASH } from './config'
import { layerMemory } from './params'
import { endStages, layerStages, qkvHeads, sumFlops } from './stages'

const stage = (c: typeof GPT_OSS_120B, i: number, title: string) => layerStages(c, i).find((s) => s.title === title)!

describe('layerStages', () => {
  it('orders a layer op by op as the token flows through it', () => {
    const titles = (c: typeof GPT_OSS_120B, i: number) => layerStages(c, i).map((s) => s.title)
    expect(titles(GPT_OSS_120B, 3)).toEqual([
      'Normalization', 'Projection', 'Positional encoding', 'Grouping', 'Scoring', 'Softmax', 'P·V', 'O_proj', 'Residual add',
      'Normalization', 'Router', 'TopK', 'Softmax', 'Gate_up', 'SwiGLU', 'Down', 'Weighted sum', 'Residual add, to L4',
    ])
    // Block AttnRes reads the residual stream before each sublayer's norm.
    expect(titles(KIMI_K3, 3)).toEqual([
      'AttnRes', 'Normalization', 'Q_a', 'Q_b', 'KV_a', 'KV_b', 'Positional encoding', 'Scoring', 'Softmax', 'P·V', 'Gate', 'O_proj', 'Block sum add',
      'AttnRes', 'Normalization', 'Router', 'Sigmoid', 'TopK', 'Normalize', 'Latent_down', 'Gate_up', 'SiTU', 'Down', 'Weighted sum',
      'Latent_up', 'Shared gate_up', 'SiTU', 'Shared down', 'Add', 'Block sum add, to L4',
    ])
    expect(layerStages(GPT_OSS_120B, 35).at(-1)!.outputs[0].label).toBe('Layer output, to the final norm')
    expect(layerStages(KIMI_K3, 0).findLast((s) => s.kind === 'ffn')!.outputs[0].label).toBe('FFN output')
  })

  it('reads and writes the cache or state of the layer type', () => {
    const swa = stage(GPT_OSS_120B, 0, 'Scoring')
    expect(swa.inputs[3]).toEqual({ name: 'kv_cache', label: 'KV cache, n = last ≤ 128 tokens', value: '2 × [n × 8 × 64]' })
    expect(swa.outputs[1].value).toBe('2 × [8 × 64]')
    expect(stage(GPT_OSS_120B, 0, 'Projection').outputs.map((c) => c.value)).toEqual(['[64 × 64]', '[8 × 64]', '[8 × 64]'])
    expect(stage(GPT_OSS_120B, 1, 'Scoring').inputs[3].label).toBe('KV cache, n = all tokens so far')
    expect(stage(KIMI_K3, 0, 'Delta rule').inputs.find((x) => x.label === 'Recurrent state, per head')!.value).toBe('[96 × 128 × 128]')
    expect(stage(KIMI_K3, 3, 'Scoring').inputs.find((x) => x.label === 'Latent KV cache, t = tokens so far')!.value).toBe('[t × 576]')
  })

  it.each(BUILTIN_MODELS.map((m) => [m.id, m.config] as const))('splits every layer of %s into steps whose weights add up to the layer', (_, c) => {
    for (let i = 0; i < c.num_hidden_layers; i++) {
      const mem = layerMemory(c, i)
      const stages = layerStages(c, i)
      const sum = (f: (s: (typeof stages)[number]) => number) => stages.reduce((a, s) => a + f(s), 0)
      expect(sum((s) => s.totals.params)).toBe(mem.params)
      expect(sum((s) => s.totals.active)).toBeCloseTo(mem.active, 0)
      expect(sum((s) => s.totals.activeBytes)).toBeCloseTo(mem.activeBytes, 0)
    }
  })

  it.each(BUILTIN_MODELS.map((m) => [m.id, m.config] as const))('computes every step of %s from exactly its own tensors', (_, c) => {
    const ref = /\b(?:self_attn|mlp|block_sparse_moe|input_layernorm|post_attention_layernorm|attn_res_norm|attn_res_proj|mlp_res_norm|mlp_res_proj)\.[\w.]+/g
    for (let i = 0; i < c.num_hidden_layers; i++) {
      for (const s of layerStages(c, i)) {
        const used = new Set(s.code.flatMap((line) => line.match(ref) ?? []).map((r) => r.replace(/\.(T|view)$/, '')))
        expect([...used].sort(), `L${i} ${s.title}`).toEqual(s.weights.map((w) => w.label).sort())
      }
    }
  })

  it.each(BUILTIN_MODELS.map((m) => [m.id, m.config] as const))("names every tensor of %s as a variable its step's code uses", (_, c) => {
    const steps = [...Array.from({ length: c.num_hidden_layers }, (_, i) => layerStages(c, i)).flat(), ...endStages(c, 'embed'), ...endStages(c, 'head')]
    for (const s of steps) {
      const code = s.code.join('\n')
      const used = (part: string) => new RegExp(`\\b${part.replace('[-1]', '')}\\b`).test(code)
      const parts = (name: string) => name.split(', ')
      // A step assigns every variable it gives; of a tensor it takes, it may use only some parts (L2Norm passes v on).
      for (const o of s.outputs) expect(parts(o.name).every(used), `${s.title} gives ${o.name}`).toBe(true)
      for (const x of s.inputs) expect(parts(x.name).some(used), `${s.title} takes ${x.name}`).toBe(true)
    }
  })

  it.each(BUILTIN_MODELS.map((m) => [m.id, m.config] as const))('writes every step of %s as a formula and symbol table KaTeX typesets without an error', (_, c) => {
    const steps = [...Array.from({ length: c.num_hidden_layers }, (_, i) => layerStages(c, i)).flat(), ...endStages(c, 'embed'), ...endStages(c, 'head')]
    // A `\t` or `\n` written in a plain string literal turns into a control character that KaTeX typesets without complaint.
    const ok = (tex: string, where: string) => {
      expect(tex, where).not.toMatch(/\p{Cc}/u)
      expect(katex.renderToString(tex, { throwOnError: false }), where).not.toContain('katex-error')
    }
    for (const s of steps) {
      ok(s.math, `${s.title}: ${s.math}`)
      for (const v of s.vars) {
        ok(v.sym, `${s.title}: ${v.sym}`)
        ok(v.domain, `${s.title} ${v.sym}: ${v.domain}`)
      }
    }
  })

  it('charges attention per key only where it reads a cache', () => {
    const perKey = (c: typeof GPT_OSS_120B, i: number) => sumFlops(layerStages(c, i).filter((s) => s.kind === 'attention').map((s) => s.flops)).terms
    // gpt-oss: q·k and the value mix, 2 × 64 FLOPs each per key per query head.
    expect(perKey(GPT_OSS_120B, 3)).toEqual([[4 * 64 * 64, 'n']])
    expect(perKey(KIMI_K3, 0)).toEqual([])
    expect(perKey(KIMI_K3, 3)).toEqual([[2 * 96 * (512 + 576), 't']])
  })
})

describe('qkvHeads', () => {
  it('groups K/V heads under GQA and gives KDA one K/V head per query head', () => {
    expect(qkvHeads(GPT_OSS_120B, 0)).toEqual({ nh: 64, nKv: 8, dH: 64 })
    expect(qkvHeads(MINIMAX_M3_1_FLASH, 0)).toEqual({ nh: 64, nKv: 4, dH: 128 })
    expect(qkvHeads(KIMI_K3, 0)).toEqual({ nh: 96, nKv: 96, dH: 128 })
  })
})

describe('formulas', () => {
  it('writes one formula per line', () => {
    for (const { config: c } of BUILTIN_MODELS)
      for (const s of [...layerStages(c, 0), ...endStages(c, 'embed'), ...endStages(c, 'head')]) expect(s.math, s.title).not.toMatch(/,\s*\\quad/)
    expect(stage(GPT_OSS_120B, 0, 'Projection').math.split(' \\\\ ')).toHaveLength(5)
  })
})
