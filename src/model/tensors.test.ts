import { describe, expect, it } from 'vitest'
import { GPT_OSS_120B as c, GPT_OSS_20B, KIMI_K3, MINIMAX_M3_1_FLASH } from './config'
import { attentionParams, expertMatrixParams, expertParams, layerMemory, routerParams } from './params'
import { dtypeTotals, globalTensors, layerTensors } from './tensors'

const product = (shape: number[]) => shape.reduce((a, b) => a * b, 1)
const total = (specs: { shape: number[] }[]) => specs.reduce((a, t) => a + product(t.shape), 0)

describe('layerTensors', () => {
  it.each([0, 35])('layer %i lists every tensor and sums to the per-layer param count', (i) => {
    const tensors = layerTensors(c, i)
    expect(tensors).toHaveLength(17)
    for (const t of tensors) expect(t.name.startsWith(`model.layers.${i}.`)).toBe(true)
    expect(total(tensors)).toBe(
      attentionParams(c) + routerParams(c) + c.num_local_experts * expertParams(c) + 2 * c.hidden_size,
    )
  })

  it('marks exactly the two expert projection weights as mxfp4', () => {
    const mx = layerTensors(c, 0).filter((t) => t.dtype === 'mxfp4')
    expect(mx.map((t) => t.name.split('.').at(-1))).toEqual(['gate_up_proj', 'down_proj'])
    expect(total(mx)).toBe(c.num_local_experts * expertMatrixParams(c))
  })

  it.each([0, 1, 3])('Kimi-K3 layer %i tensors sum to layerMemory(KIMI_K3, %i).params', (i) => {
    const tensors = layerTensors(KIMI_K3, i)
    expect(total(tensors)).toBe(layerMemory(KIMI_K3, i).params)
  })

  it.each([0, 3])('MiniMax layer %i tensors sum to layerMemory', (i) => {
    expect(total(layerTensors(MINIMAX_M3_1_FLASH, i))).toBe(layerMemory(MINIMAX_M3_1_FLASH, i).params)
  })
})

describe('globalTensors', () => {
  it('covers embedding, final norm and lm_head', () => {
    const g = globalTensors(c)
    expect(g.map((t) => t.group)).toEqual(['embed', 'norm', 'lm_head'])
    expect(total(g)).toBe(2 * c.vocab_size * c.hidden_size + c.hidden_size)
  })
})

describe('dtypeTotals', () => {
  it.each([
    ['120b', c, 2167371072, 114661785600],
    ['20b', GPT_OSS_20B, 1804459584, 19110297600],
  ] as const)('gpt-oss-%s matches the hub per-dtype counts', (_, cfg, bf, mx) => {
    expect(dtypeTotals(cfg)).toEqual([
      { dtype: 'bf16', params: bf, bytes: bf * 2 },
      { dtype: 'mxfp4', params: mx, bytes: (mx * 17) / 32 },
    ])
  })

  it('splits MiniMax storage like the hub safetensors counts', () => {
    expect(dtypeTotals(MINIMAX_M3_1_FLASH).map((t) => [t.dtype, t.params])).toEqual([
      ['bf16', 2_503_994_496],
      ['mxfp8', 10_560_208_896],
      ['nvfp4', 413_122_166_784],
    ])
  })
})
