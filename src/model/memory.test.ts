import { describe, expect, it } from 'vitest'
import { GPT_OSS_120B, GPT_OSS_20B, KIMI_K3, MINIMAX_M3_1_FLASH } from './config'
import { groupMemory, modelMemory, type MemorySegment } from './memory'
import { formatBytes, layerMemory, paramBreakdown } from './params'
import { dtypeTotals } from './tensors'

const configs = [GPT_OSS_120B, GPT_OSS_20B, KIMI_K3, MINIMAX_M3_1_FLASH]
const sum = (segs: MemorySegment[]) => segs.reduce((s, x) => s + x.bytes, 0)

describe('modelMemory', () => {
  it('weighs the whole checkpoint', () => {
    for (const c of configs) {
      const weights = sum(modelMemory(c))
      expect(weights).toBeCloseTo(paramBreakdown(c).bytes, 0)
      expect(weights).toBeCloseTo(dtypeTotals(c).reduce((s, t) => s + t.bytes, 0), 0)
    }
  })

  it('has no dense MLP in gpt-oss', () => {
    expect(modelMemory(GPT_OSS_120B).map((s) => s.part)).not.toContain('dense_mlp')
  })
})

describe('groupMemory', () => {
  it('splits a gpt-oss-120b sliding block into what a token reads and the idle experts', () => {
    const segs = groupMemory(GPT_OSS_120B, 32)
    expect(segs.map((s) => s.part)).toEqual(['sliding_attention', 'router', 'experts_read', 'experts_idle', 'norms'])
    expect(segs.map((s) => formatBytes(s.bytes))).toEqual(['50.64 MiB', '720.25 KiB', '50.49 MiB', '1.53 GiB', '11.25 KiB'])
    expect(segs.filter((s) => s.idle).map((s) => s.part)).toEqual(['experts_idle'])
  })

  it('sums each block to its layer memory, and its non-idle weights to the bytes read per token', () => {
    for (const c of configs) {
      for (let i = 0; i < c.num_hidden_layers; i++) {
        const weights = groupMemory(c, i)
        const mem = layerMemory(c, i)
        expect(sum(weights)).toBeCloseTo(mem.bytes, 0)
        expect(sum(weights.filter((s) => !s.idle))).toBeCloseTo(mem.activeBytes, 0)
      }
    }
  })

  it('draws a dense Kimi-K3 L0 without router or idle experts', () => {
    expect(groupMemory(KIMI_K3, 0).map((s) => s.part)).toEqual(['linear_attention', 'dense_mlp', 'norms'])
  })

  it('never gives neighbouring segments the same colour', () => {
    const colour = (s: MemorySegment) => `${s.kind}${s.alt ? '-alt' : ''}${s.idle ? '-tint' : ''}`
    for (const c of configs) {
      const bars = [modelMemory(c), groupMemory(c, 'embed'), groupMemory(c, 'head'), ...c.layer_types.map((_, i) => groupMemory(c, i))]
      for (const bar of bars) {
        bar.slice(1).forEach((s, j) => expect(colour(s), `${bar[j].part} → ${s.part}`).not.toBe(colour(bar[j])))
      }
    }
  })
})
