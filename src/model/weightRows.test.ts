import { describe, expect, it } from 'vitest'
import { decodeFloats } from './checkpoint'
import { dequantFp4, dequantFp8, e4m3, e8m0, pickRows, resolveWeight } from './weightRows'

describe('resolveWeight', () => {
  // Names as the checkpoints spell them (from their safetensors headers).
  const gptOss = new Set([
    'model.layers.0.self_attn.q_proj.weight',
    'model.layers.0.mlp.experts.gate_up_proj_blocks',
    'model.layers.0.mlp.experts.gate_up_proj_scales',
    'model.layers.0.mlp.experts.gate_up_proj_bias',
  ])
  const kimi = new Set([
    'language_model.model.layers.0.mlp.gate_proj.weight',
    'language_model.model.layers.1.self_attention_res_norm.weight',
    'language_model.model.layers.1.block_sparse_moe.gate.weight',
    'language_model.model.layers.1.block_sparse_moe.routed_expert_down_proj.weight',
    'language_model.model.layers.1.block_sparse_moe.shared_experts.up_proj.weight',
    'language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_packed',
    'language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_scale',
    'language_model.model.norm.weight',
    'language_model.lm_head.weight',
  ])
  const miniMax = new Set([
    'language_model.model.layers.3.self_attn.q_proj.weight',
    'language_model.model.layers.3.self_attn.q_proj.weight_scale_inv',
  ])

  it("finds gpt-oss's MXFP4 experts as blocks and scales, and plain tensors as they are", () => {
    expect(resolveWeight(gptOss, 'model.layers.0.mlp.experts.gate_up_proj')).toEqual({
      kind: 'blocks', blocks: 'model.layers.0.mlp.experts.gate_up_proj_blocks', scales: 'model.layers.0.mlp.experts.gate_up_proj_scales',
    })
    expect(resolveWeight(gptOss, 'model.layers.0.mlp.experts.gate_up_proj_bias')).toEqual({ kind: 'tensor', name: 'model.layers.0.mlp.experts.gate_up_proj_bias' })
    expect(resolveWeight(gptOss, 'model.layers.0.self_attn.q_proj.weight')).toEqual({ kind: 'tensor', name: 'model.layers.0.self_attn.q_proj.weight' })
  })

  it("maps Kimi-K3's renamed modules under language_model, and its per-expert packed weights", () => {
    const at = (s: string) => resolveWeight(kimi, `model.layers.1.${s}`)
    expect(at('attn_res_norm.weight')).toEqual({ kind: 'tensor', name: 'language_model.model.layers.1.self_attention_res_norm.weight' })
    expect(at('mlp.gate.weight')).toEqual({ kind: 'tensor', name: 'language_model.model.layers.1.block_sparse_moe.gate.weight' })
    expect(at('mlp.fc_latent_down.weight')).toEqual({ kind: 'tensor', name: 'language_model.model.layers.1.block_sparse_moe.routed_expert_down_proj.weight' })
    expect(at('mlp.shared_experts.up_proj.weight')).toEqual({ kind: 'tensor', name: 'language_model.model.layers.1.block_sparse_moe.shared_experts.up_proj.weight' })
    expect(at('mlp.experts.w1')).toEqual({ kind: 'experts', head: 'language_model.model.layers.1.block_sparse_moe.experts.', leaf: 'w1' })
    // A dense layer's `mlp.gate_proj` is not the router `mlp.gate`.
    expect(resolveWeight(kimi, 'model.layers.0.mlp.gate_proj.weight')).toEqual({ kind: 'tensor', name: 'language_model.model.layers.0.mlp.gate_proj.weight' })
  })

  it('pairs an F8 matrix with its block scales, and finds the final norm and lm_head', () => {
    expect(resolveWeight(miniMax, 'model.layers.3.self_attn.q_proj.weight')).toEqual({
      kind: 'tensor', name: 'language_model.model.layers.3.self_attn.q_proj.weight', scale: 'language_model.model.layers.3.self_attn.q_proj.weight_scale_inv',
    })
    expect(resolveWeight(kimi, 'model.norm.weight')).toEqual({ kind: 'tensor', name: 'language_model.model.norm.weight' })
    expect(resolveWeight(kimi, 'lm_head.weight')).toEqual({ kind: 'tensor', name: 'language_model.lm_head.weight' })
  })

  it('finds nothing for a tensor of another layer', () => {
    expect(resolveWeight(kimi, 'model.layers.2.mlp.gate.weight')).toBeUndefined()
  })
})

describe('pickRows', () => {
  it('draws a vector whole, a matrix as rows spread evenly, expert weights as routed experts', () => {
    expect(pickRows(1)).toEqual([{ label: '', row: 0 }])
    expect(pickRows(4096).map((p) => p.row)).toEqual([0, 1024, 2048, 3072])
    expect(pickRows(2).map((p) => p.label)).toEqual(['[0]', '[1]'])
    expect(pickRows(5760, [75, 88, 102, 56, 3])).toEqual([75, 88, 102, 56].map((e) => ({ label: `E${e}`, expert: e, row: 0 })))
  })
})

describe('dequantization', () => {
  it('reads E8M0 and FP8 E4M3 (normal, subnormal, max, NaN)', () => {
    expect(e8m0(127)).toBe(1)
    expect(e8m0(120)).toBe(2 ** -7)
    expect(e4m3(0x38)).toBe(1)
    expect(e4m3(0xb8)).toBe(-1)
    expect(e4m3(0x7e)).toBe(448)
    expect(e4m3(0x01)).toBe(2 ** -9)
    expect(e4m3(0x7f)).toBeNaN()
  })

  it('unpacks FP4 low nibble first and scales each block', () => {
    // 0x21: 0.5 then 1; 0x9f: -6 then -0.5, in the second block (×4).
    expect([...dequantFp4(Uint8Array.of(0x21, 0x9f), [1, 4], 2)]).toEqual([0.5, 1, -24, -2])
  })

  it('scales FP8 values by their block', () => {
    expect([...dequantFp8(Uint8Array.of(0x38, 0x40), [2, 0.5], 1)]).toEqual([2, 1])
  })

  it('decodes little-endian BF16 as the high half of f32, and F16', () => {
    expect([...decodeFloats('BF16', Uint8Array.of(0x80, 0x3f, 0x00, 0xc0).buffer)]).toEqual([1, -2])
    expect([...decodeFloats('F16', Uint8Array.of(0x00, 0x3c, 0x00, 0xc0).buffer)]).toEqual([1, -2])
  })
})
