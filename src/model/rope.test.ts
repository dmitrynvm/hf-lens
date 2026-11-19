import { describe, expect, it } from 'vitest'
import { GPT_OSS_120B, MINIMAX_M3_1_FLASH } from './config'
import { ropeRow, ropeSpec, type RopeSpec } from './rope'

const seq = (n: number) => Float32Array.from({ length: n }, (_, i) => Math.sin(i * 1.7 + 0.3) * (1 + (i % 5)))

describe('ropeSpec', () => {
  it("follows transformers' YaRN for gpt-oss: fast pairs kept, slow pairs slowed by the factor, scaled by 0.1·ln(factor) + 1", () => {
    const s = ropeSpec(GPT_OSS_120B, { headDim: 64, rotated: 64, pairing: 'half' })
    expect(s.invFreq).toHaveLength(32)
    expect(s.invFreq[0]).toBeCloseTo(1, 9)
    const slow = 1 / (32 * 150000 ** (62 / 64))
    expect(Math.abs(s.invFreq[31] - slow) / slow).toBeLessThan(1e-9)
    expect(s.scale).toBeCloseTo(0.1 * Math.log(32) + 1, 12)
    expect(s.scale).toBeCloseTo(1.34657, 5)
  })

  it('gives plain RoPE over the rotated channels when there is no YaRN (MiniMax)', () => {
    const s = ropeSpec(MINIMAX_M3_1_FLASH, { headDim: 128, rotated: 64, pairing: 'half' })
    expect(s.invFreq).toEqual(Array.from({ length: 32 }, (_, i) => 1e7 ** (-2 * i / 64)))
    expect(s.scale).toBe(1)
  })
})

describe('ropeRow', () => {
  const unit = (pairing: RopeSpec['pairing']): RopeSpec => ({ headDim: 8, rotated: 8, invFreq: [1, 0, 0, 0], scale: 1, pairing })

  it('leaves position 0 unchanged at scale 1', () => {
    const x = seq(32)
    expect(ropeRow(x, 0, unit('half'))).toEqual(x)
  })

  it("turns the pair the layout names: i with i + rotated/2 ('half'), 2i with 2i+1 ('interleaved')", () => {
    const x = seq(8)
    const [c, s] = [Math.cos(1), Math.sin(1)]
    const half = ropeRow(x, 1, unit('half'))
    expect(half[0]).toBeCloseTo(x[0] * c - x[4] * s, 6)
    expect(half[4]).toBeCloseTo(x[4] * c + x[0] * s, 6)
    expect(half[1]).toBe(x[1])
    const inter = ropeRow(x, 1, unit('interleaved'))
    expect(inter[0]).toBeCloseTo(x[0] * c - x[1] * s, 6)
    expect(inter[1]).toBeCloseTo(x[1] * c + x[0] * s, 6)
    expect(inter[4]).toBe(x[4])
  })

  it('keeps each pair\'s norm (× scale) and passes the unrotated channels of every head through', () => {
    const spec = { ...ropeSpec(MINIMAX_M3_1_FLASH, { headDim: 128, rotated: 64, pairing: 'half' }), scale: 1.5 }
    const x = seq(1024 + 40)
    const y = ropeRow(x, 37, spec)
    for (let h = 0; h < 8; h++) {
      const o = h * 128
      for (let i = 0; i < 32; i++) {
        expect(Math.hypot(y[o + i], y[o + i + 32])).toBeCloseTo(1.5 * Math.hypot(x[o + i], x[o + i + 32]), 4)
      }
      expect(y.subarray(o + 64, o + 128)).toEqual(x.subarray(o + 64, o + 128))
    }
    // A trailing partial head is copied as is.
    expect(y.subarray(1024)).toEqual(x.subarray(1024))
  })
})
