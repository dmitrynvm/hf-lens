import { describe, expect, it } from 'vitest'
import { chatSegments, MINIMAX_SYSTEM } from './chatTemplate'
import { GPT_OSS_120B, KIMI_K3, MINIMAX_M3_1_FLASH, type GptOssConfig } from './config'

const render = (c: GptOssConfig) => chatSegments(c, 'Hello world', '2026-11-17')
const SPECIAL = /^(<\|[a-z_]+\|>|\]~!b\[|\]~b\]|\[e~\[)$/

describe('chatSegments', () => {
  it('renders gpt-oss harmony with its system message', () => {
    expect(render(GPT_OSS_120B).map((s) => s.text).join('')).toBe(
      '<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: 2026-11-17\n\nReasoning: medium\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|><|start|>user<|message|>Hello world<|end|><|start|>assistant',
    )
  })

  it('renders MiniMax with its system and developer turns', () => {
    expect(render(MINIMAX_M3_1_FLASH).map((s) => s.text).join('')).toBe(
      ']~!b[]~b]system\n' + MINIMAX_SYSTEM + '[e~[\n]~b]developer\nYou are a helpful assistant.[e~[\n]~b]user\nHello world[e~[\n]~b]ai\n',
    )
  })

  it('renders Kimi with an open think block', () => {
    expect(render(KIMI_K3).map((s) => s.text).join('')).toBe(
      '<|open|>message role="user"<|sep|>Hello world<|close|>message<|sep|><|end_of_msg|><|open|>message role="assistant"<|sep|><|open|>think<|sep|>',
    )
  })

  it.each([GPT_OSS_120B, MINIMAX_M3_1_FLASH, KIMI_K3])('marks exactly the special-token segments special (%#)', (c) => {
    for (const s of render(c)) expect(s.special).toBe(SPECIAL.test(s.text))
  })
})
