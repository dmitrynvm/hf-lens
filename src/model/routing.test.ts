import { describe, expect, it } from 'vitest'
import { BUILTIN_MODELS } from './config'
import { hashSeed, simulateRouting } from './routing'

describe('hashSeed', () => {
  it('tells apart keys that share a prefix', () => {
    expect(hashSeed('L0:1')).not.toBe(hashSeed('L0:10'))
  })
})

describe('simulateRouting', () => {
  it('generates deterministic routes with correct layer count and top-k experts', () => {
    const model = BUILTIN_MODELS[0] // 120b
    const config = model.config
    const routes1 = simulateRouting(config, 42)
    const routes2 = simulateRouting(config, 42)

    expect(routes1).toHaveLength(config.num_hidden_layers)
    expect(routes1).toEqual(routes2)

    for (const r of routes1) {
      expect(r.experts).toHaveLength(config.num_experts_per_tok)
      expect(r.weights).toHaveLength(config.num_experts_per_tok)

      // All expert IDs must be in valid range [0, num_local_experts - 1]
      for (const e of r.experts) {
        expect(e).toBeGreaterThanOrEqual(0)
        expect(e).toBeLessThan(config.num_local_experts)
      }

      // Expert IDs must be distinct
      const unique = new Set(r.experts)
      expect(unique.size).toBe(config.num_experts_per_tok)

      // Softmax weights must sum to 1 (within floating point precision)
      const sum = r.weights.reduce((a, b) => a + b, 0)
      expect(sum).toBeCloseTo(1, 5)

      // Weights must be sorted descending
      for (let i = 0; i < r.weights.length - 1; i++) {
        expect(r.weights[i]).toBeGreaterThanOrEqual(r.weights[i + 1])
      }
    }
  })

  it('works for 20b and Kimi-K3 configurations', () => {
    for (const model of BUILTIN_MODELS) {
      const routes = simulateRouting(model.config, 123)
      expect(routes).toHaveLength(model.config.num_hidden_layers)
      expect(routes[0].experts).toHaveLength(model.config.num_experts_per_tok)
      expect(routes[0].weights).toHaveLength(model.config.num_experts_per_tok)
    }
  })
})
