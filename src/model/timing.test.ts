import { describe, expect, it } from 'vitest'
import { GPT_OSS_120B as c } from './config'
import { layerKvCache, type KvSetup } from './kvcache'
import { layerStages } from './stages'
import { GPU, stageMs } from './timing'
const kv = (ctx: number, seqs = 1, dtype: KvSetup['dtype'] = 'bf16'): KvSetup => ({ ctx, dtype, seqs })
const full = c.layer_types.indexOf('full_attention')
const sliding = c.layer_types.indexOf('sliding_attention')
const step = (i: number, title: string) => layerStages(c, i).find((s) => s.title === title)!

describe('stageMs', () => {
  it('reads a full-attention layer’s whole KV cache across Scoring and P·V', () => {
    const ctx = 65536
    const attend = (setup: KvSetup) => stageMs(c, full, step(full, 'Scoring'), setup) + stageMs(c, full, step(full, 'P·V'), setup)
    // Only the cache depends on its dtype: halving its bytes (bf16 → fp8) saves half the layer's cache at full bandwidth.
    const saved = attend(kv(ctx)) - attend(kv(ctx, 1, 'fp8'))
    expect(saved).toBeCloseTo((layerKvCache(c, 'full_attention', ctx).bytes / 2 / GPU.bytesPerS) * 1e3, 9)
  })

  it('caps a sliding layer’s keys at its window', () => {
    const scoring = step(sliding, 'Scoring')
    expect(stageMs(c, sliding, scoring, kv(131072))).toBe(stageMs(c, sliding, scoring, kv(c.sliding_window)))
  })

  it('reads routed experts per sequence, but never more than all of them', () => {
    const at = (seqs: number) => stageMs(c, full, step(full, 'Gate_up'), kv(1, seqs))
    expect(at(2)).toBeCloseTo(2 * at(1), 12)
    // Past E/k sequences every expert is read already: one more sequence adds only its activations.
    expect(at(256) - at(255)).toBeLessThan((at(2) - at(1)) / 100)
  })
})
