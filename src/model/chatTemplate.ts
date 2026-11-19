import { isMiniMax, type GptOssConfig } from './config'

/** Which tokenizer a checkpoint ships: Kimi's tiktoken file, or a Hugging Face `tokenizer.json`. */
export type TokenizerFamily = 'kimi' | 'hf'

export const tokenizerFamily = (c: GptOssConfig): TokenizerFamily =>
  c.model_type === 'kimi_k3' || c.model_type === 'kimi_linear' ? 'kimi' : 'hf'

/** A run of template text; `special` runs are one special token each. */
export interface Segment {
  text: string
  special: boolean
}

const sp = (text: string): Segment => ({ text, special: true })
const tx = (text: string): Segment => ({ text, special: false })

/** The system prompt of MiniMax-M3.1's chat template. */
export const MINIMAX_SYSTEM = `Your model version is MiniMax-M3.1, developed by MiniMax. Knowledge cutoff: January 2026. Founded in early 2022, MiniMax is a global AI foundation model company committed to advancing the frontiers of AI towards AGI.

<thinking_instructions>
You have a thinking capability that allows you to reason step by step before responding. When thinking is enabled, wrap your reasoning in <mm:think></mm:think> tags before your response. When thinking is disabled, begin your response directly after the </mm:think> prefix. When thinking is adaptive, decide on your own whether to think for the current turn.
Current thinking mode: adaptive. You are encouraged to think for complex decision-making, multi-step reasoning, or when analyzing function/tool results.
</thinking_instructions>

<model_id>8bb8149fe</model_id>`

/** One user message rendered by the model's chat template with `add_generation_prompt`. */
export function chatSegments(c: GptOssConfig, user: string, date: string): Segment[] {
  if (tokenizerFamily(c) === 'kimi') {
    // `build_chat_segments` of the Kimi-K3 repo's `encoding_k3.py`; each segment is encoded on its own.
    return [
      sp('<|open|>'), tx('message'), tx(' role'), tx('="'), tx('user'), tx('"'), sp('<|sep|>'), tx(user),
      sp('<|close|>'), tx('message'), sp('<|sep|>'), sp('<|end_of_msg|>'),
      sp('<|open|>'), tx('message'), tx(' role'), tx('="'), tx('assistant'), tx('"'), sp('<|sep|>'),
      sp('<|open|>'), tx('think'), sp('<|sep|>'),
    ]
  }
  if (isMiniMax(c)) {
    return [
      sp(']~!b['), sp(']~b]'), tx('system\n' + MINIMAX_SYSTEM), sp('[e~['), tx('\n'),
      sp(']~b]'), tx('developer\nYou are a helpful assistant.'), sp('[e~['), tx('\n'),
      sp(']~b]'), tx('user\n' + user), sp('[e~['), tx('\n'),
      sp(']~b]'), tx('ai\n'),
    ]
  }
  return [
    sp('<|start|>'), tx('system'), sp('<|message|>'),
    tx(`You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: ${date}\n\nReasoning: medium\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.`),
    sp('<|end|>'), sp('<|start|>'), tx('user'), sp('<|message|>'), tx(user), sp('<|end|>'),
    sp('<|start|>'), tx('assistant'),
  ]
}
