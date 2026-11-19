import { describe, expect, it } from 'vitest'
import { CHART_SIDE, expertGrid, maskChart } from './blockCharts'
import { GPT_OSS_120B, GPT_OSS_20B, KIMI_K3, MINIMAX_M3_1_FLASH, type LayerType } from './config'

describe('maskChart', () => {
  it('draws each layer type as its own mask', () => {
    const kinds: Record<LayerType, string> = { sliding_attention: 'sliding', full_attention: 'full', linear_attention: 'linear', sparse_attention: 'sparse' }
    for (const c of [GPT_OSS_120B, GPT_OSS_20B, KIMI_K3, MINIMAX_M3_1_FLASH])
      c.layer_types.forEach((t, i) => expect(maskChart(c, i).kind).toBe(kinds[t]))
  })

  it('draws the sliding band and the causal triangle', () => {
    expect(maskChart(GPT_OSS_120B, 2)).toMatchObject({ points: '0,0 120,120 90,120 0,30', keys: 128, shown: 512 })
    expect(maskChart(GPT_OSS_120B, 3)).toMatchObject({ points: '0,0 120,120 0,120', keys: 512, shown: 512 })
  })

  it('draws KDA as a fading causal triangle, not a window', () => {
    const kda = maskChart(KIMI_K3, 1)
    expect(kda).toMatchObject({ kind: 'linear', points: '0,0 120,120 0,120', keys: 512, shown: 512 })
    expect(kda.title).toContain('∏α')
  })

  it('draws MiniMax sparse attention as picked blocks', () => {
    expect(maskChart(MINIMAX_M3_1_FLASH, 3)).toMatchObject({ kind: 'sparse', keys: 2048, shown: 4096 })
  })
})

describe('expertGrid', () => {
  it('fits every expert in a near-square grid CHART_SIDE wide', () => {
    const shape = (c: typeof GPT_OSS_120B) => {
      const gr = expertGrid(c)
      expect(gr.width).toBe(CHART_SIDE)
      expect(gr.cols * gr.pitch).toBeCloseTo(gr.width)
      expect(gr.rows * gr.pitch).toBeCloseTo(gr.height)
      expect(gr.height).toBeLessThanOrEqual(gr.width)
      expect(gr.cols * gr.rows).toBeGreaterThanOrEqual(gr.experts)
      return [gr.cols, gr.rows]
    }
    expect(shape(GPT_OSS_120B)).toEqual([12, 11])
    expect(shape(GPT_OSS_20B)).toEqual([6, 6])
    expect(shape(KIMI_K3)).toEqual([30, 30])
  })
})
