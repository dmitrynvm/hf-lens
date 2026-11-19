import { describe, expect, it } from 'vitest'
import { findMatrixKey, rowByteRange, rowStats } from './embedRows'

describe('embedding rows', () => {
  it('places a row after the length prefix, the header and the tensor offset', () => {
    expect(rowByteRange({ dtype: 'BF16', H: 2880, headerLen: 2496, dataStart: 1158266880 }, 13225)).toEqual([1234445384, 1234451143])
  })

  it('finds the embedding and lm_head tensors by name, never one for the other', () => {
    const names = ['language_model.lm_head.weight', 'language_model.model.embed_tokens.weight']
    expect(findMatrixKey(names, 'embed')).toBe('language_model.model.embed_tokens.weight')
    expect(findMatrixKey(names, 'head')).toBe('language_model.lm_head.weight')
    expect(findMatrixKey(['lm_head.weight'], 'embed')).toBeUndefined()
    expect(findMatrixKey(['model.embed_tokens.weight'], 'head')).toBeUndefined()
  })

  it('measures rms and max |x|', () => {
    const s = rowStats(Float32Array.of(3, -4))
    expect(s.rms).toBeCloseTo(Math.sqrt(12.5), 10)
    expect(s.maxAbs).toBe(4)
  })
})
