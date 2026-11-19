import { describe, expect, it } from 'vitest'
import { activationDtype, activationRow, illustrativeRow, SAMPLE_MAX, shapeSize, tensorKeys, withTokens } from './activations'
import { BUILTIN_MODELS, GPT_OSS_120B, KIMI_K3 } from './config'
import { endStages, layerStages } from './stages'
import { ropeRow } from './rope'

describe('shapeSize', () => {
  it('multiplies axes, repeats, adds parts and rounds block counts up', () => {
    expect(shapeSize('[8 × 64]', {})).toBe(512)
    expect(shapeSize('2 × [n × 8 × 64]', { n: 3 })).toBe(3072)
    expect(shapeSize('2 × [n × 4 × 128] + [n × 128]', { n: 2 })).toBe(2304)
    expect(shapeSize('[4 × n/128]', { n: 200 })).toBe(8)
    expect(() => shapeSize('[q × 8]', { n: 1 })).toThrow()
  })

  it("reads every step's every tensor shape, for every model", () => {
    for (const { config: c } of BUILTIN_MODELS) {
      const stages = [...Array.from({ length: c.num_hidden_layers }, (_, i) => layerStages(c, i)).flat(), ...endStages(c, 'head')]
      for (const cell of stages.flatMap((s) => [...s.inputs, ...s.outputs])) {
        const n = shapeSize(cell.value, { n: 5, t: 5, m: 2 })
        expect(Number.isInteger(n) && n > 0, `${cell.label} ${cell.value}`).toBe(true)
      }
    }
  })
})

describe('withTokens', () => {
  it('leads every tensor of a shape with T, repeats and sums included', () => {
    expect(withTokens('[2880]', 8)).toBe('[8 × 2880]')
    expect(withTokens('2 × [n × 4 × 128] + [n × 128]', 8)).toBe('2 × [8 × n × 4 × 128] + [8 × n × 128]')
  })
})

describe('activationDtype', () => {
  it('types ids int64, caches by the KV dtype, the KDA state fp32 and the rest bf16', () => {
    const typed = (labels: string[]) => labels.map((l) => activationDtype(l, 'fp8'))
    expect(typed(['Expert ids', 'Selected blocks'])).toEqual(['int64', 'int64'])
    expect(typed(['KV cache, n = last ≤ 128 tokens', 'Appended to latent KV cache', 'Cached values', 'KV cache + index keys, n = all tokens so far'])).toEqual(['fp8', 'fp8', 'fp8', 'fp8'])
    expect(typed(['Recurrent state, per head', 'Updated recurrent state'])).toEqual(['fp32', 'fp32'])
    expect(typed(['Hidden state (layer input)', 'Expert weights', 'Gathered values', 'Logits'])).toEqual(['bf16', 'bf16', 'bf16', 'bf16'])
  })
})

describe('tensorKeys', () => {
  it("gives a step's output and a later step's input of it one key; a later step giving the same label, a new one", () => {
    const stages = layerStages(GPT_OSS_120B, 0)
    const keys = tensorKeys(stages, 'L0').steps
    const at = (title: string, nth = 0) => stages.map((s, i) => [s, i] as const).filter(([s]) => s.title === title)[nth][1]
    const firstNorm = keys[at('Normalization')].outputs[0]
    const secondNorm = keys[at('Normalization', 1)].outputs[0]
    expect(keys[at('Projection')].inputs[0]).toBe(firstNorm)
    expect(keys[at('Router')].inputs[0]).toBe(secondNorm)
    expect(secondNorm).not.toBe(firstNorm)
  })

  it('tells apart a tensor a step takes from the one of the same label it gives (Kimi-K3 block sums)', () => {
    const stages = layerStages(KIMI_K3, 1)
    const keys = tensorKeys(stages, 'L1').steps
    const add = stages.findIndex((s) => s.title === 'Block sum add')
    const sum = (i: number, side: 'inputs' | 'outputs') => keys[i][side][stages[i][side].findIndex((c) => c.label === 'Current block sum')]
    const nextAttnRes = stages.findIndex((s, i) => i > add && s.kind === 'attnres')
    expect(sum(add, 'outputs')).not.toBe(sum(add, 'inputs'))
    expect(sum(nextAttnRes, 'inputs')).toBe(sum(add, 'outputs'))
  })

  it("passes a view step's input on as its output: Grouping regroups q, Scoring reads the same values", () => {
    const stages = layerStages(GPT_OSS_120B, 0)
    const keys = tensorKeys(stages, 'L0').steps
    const at = (title: string) => stages.findIndex((s) => s.title === title)
    const gqa = keys[at('Grouping')]
    expect(gqa.outputs[0]).toBe(gqa.inputs[0])
    expect(keys[at('Scoring')].inputs[0]).toBe(gqa.outputs[0])
    expect(keys[at('Positional encoding')].outputs[0]).toBe(gqa.inputs[0])
  })

  it("draws a RoPE output as its input's values turned to the token's position", () => {
    const stages = layerStages(GPT_OSS_120B, 0)
    const { steps, sources } = tensorKeys(stages, 'L0')
    const i = stages.findIndex((s) => s.title === 'Positional encoding')
    const rope = stages[i].derive
    if (rope?.kind !== 'rope') throw new Error('RoPE step without a rope derivation')
    const [ropeIn, ropeOut] = [steps[i].inputs[0], steps[i].outputs[0]]
    expect(activationRow(ropeOut, 'Query', 3, 1, 4096, sources))
      .toEqual(ropeRow(activationRow(ropeIn, 'Query', 3, 1, 4096, sources), 3, rope.rope))
    expect(activationRow(ropeOut, 'Query', 3, 1, 4096, sources)).not.toEqual(activationRow(ropeIn, 'Query', 3, 1, 4096, sources))
  })
})

describe('illustrativeRow', () => {
  it('repeats for the same tensor and token, differs by token, and caps its length', () => {
    const a = illustrativeRow('L0:0:x', 'Query', '0:10930', 4096)
    expect(a).toEqual(illustrativeRow('L0:0:x', 'Query', '0:10930', 4096))
    expect(a).not.toEqual(illustrativeRow('L0:0:x', 'Query', '1:261', 4096))
    expect(a).toHaveLength(SAMPLE_MAX)
    expect(illustrativeRow('L0:0:x', 'Query', '0:10930', 5)).toHaveLength(5)
  })

  it('keeps probabilities, gates and ids non-negative', () => {
    for (const label of ['Attention weights', 'Expert weights', 'Expert ids', 'Write strength β']) {
      expect(Math.min(...illustrativeRow('k', label, '0:1', 512)), label).toBeGreaterThanOrEqual(0)
    }
    expect(Math.min(...illustrativeRow('k', 'Scores', '0:1', 512))).toBeLessThan(0)
  })
})
