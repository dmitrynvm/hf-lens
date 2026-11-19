import { describe, expect, it } from 'vitest'
import { GPT_OSS_120B as c, GPT_OSS_20B, KIMI_K3, MINIMAX_M3_1_FLASH } from './config'
import { contextStops, defaultKvDtype, kvCacheBytes, KV_DTYPES, layerKvCache } from './kvcache'

describe('kvCacheBytes', () => {
  it('holds the window plus one batch on sliding layers at full context', () => {
    expect(kvCacheBytes(c, 131072)).toBe(5_139_136_512)
    expect(kvCacheBytes(c, 131072, { useSliding: false })).toBe(9_663_676_416)
    expect(kvCacheBytes(c, 131072, { kvHeads: c.num_attention_heads, useSliding: false })).toBe(77_309_411_328)
  })

  it('holds a sliding layer at the window plus one batch, in 16-token blocks, while a full layer grows with context', () => {
    const perToken = 2 * c.num_key_value_heads * c.head_dim * 2
    expect(layerKvCache(c, 'sliding_attention', 100).bytes).toBe(8 * 16 * perToken)
    expect(layerKvCache(c, 'sliding_attention', 1024).bytes).toBe(65 * 16 * perToken)
    expect(layerKvCache(c, 'sliding_attention', 131072).bytes).toBe(521 * 16 * perToken)
    expect(layerKvCache(c, 'full_attention', 131072).bytes).toBe(131072 * perToken)
  })

  it('caches K/V plus one index key per token on a MiniMax sparse layer', () => {
    expect(layerKvCache(MINIMAX_M3_1_FLASH, 'sparse_attention', 1).bytes).toBe(2304)
  })

  it('halves token-indexed caches in fp8 but keeps the KDA state in its own formats', () => {
    expect(layerKvCache(c, 'full_attention', 131072, { dtype: 'fp8' }).bytes).toBe(128 * 2 ** 20)
    expect(layerKvCache(MINIMAX_M3_1_FLASH, 'sparse_attention', 1, { dtype: 'fp8' }).bytes).toBe(1152)
    expect(layerKvCache(KIMI_K3, 'full_attention', 1, { dtype: 'fp8' }).bytes).toBe(576)
    expect(layerKvCache(KIMI_K3, 'linear_attention', 1048576, { dtype: 'fp8' }).bytes).toBe(6_512_640)
    expect(layerKvCache(KIMI_K3, 'linear_attention', 1048576).bytes).toBe(6_512_640)
    expect(kvCacheBytes(KIMI_K3, 1048576, { dtype: 'fp8' })).toBe(14_944_886_784)
  })
})

describe('layerKvCache formula', () => {
  const evalFormula = (f: string): number => Function(`return ${f
    .replaceAll('(K, V)', '')
    .replace(/(\d),(?=\d)/g, '$1').replace(/[A-Za-z][\w-]*/g, '').replaceAll('×', '*')}`)() as number

  it('multiplies out to the bytes it explains, for every layer type, context and dtype', () => {
    for (const model of [c, GPT_OSS_20B, KIMI_K3, MINIMAX_M3_1_FLASH]) {
      for (const type of new Set(model.layer_types)) {
        for (const ctx of [1024, model.max_position_embeddings]) {
          for (const dtype of KV_DTYPES) {
            const r = layerKvCache(model, type, ctx, { dtype })
            expect(evalFormula(r.formula)).toBe(r.bytes)
          }
        }
      }
    }
  })
})

describe('defaultKvDtype', () => {
  it('starts at fp8 only when the config declares an 8-bit kv_cache_scheme', () => {
    expect(defaultKvDtype({ ...c, quantization_config: { ...c.quantization_config, kv_cache_scheme: { num_bits: 8, type: 'float' } } })).toBe('fp8')
    expect(defaultKvDtype(KIMI_K3)).toBe('bf16')
    expect(defaultKvDtype(c)).toBe('bf16')
  })
})

describe('contextStops', () => {
  it("steps through powers of two from 1K, ending at the model's maximum", () => {
    expect(contextStops(131072)).toEqual([1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072])
    const m = contextStops(1048576)
    expect(m).toHaveLength(11)
    expect(m.at(-1)).toBe(1048576)
    expect(contextStops(40960)).toEqual([1024, 2048, 4096, 8192, 16384, 32768, 40960])
    expect(contextStops(512)).toEqual([512])
  })
})
