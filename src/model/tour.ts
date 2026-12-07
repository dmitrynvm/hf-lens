import type { GptOssConfig } from './config'
import type { Target } from './network'
import { layerStages, type LayerStage } from './stages'

/** Where the tour is: before the token sets off, or in one of the contents' chapters. */
export type Chapter = 'intro' | 'input' | 'attention' | 'ffn' | 'output'
export type TourChapter = Exclude<Chapter, 'intro'>

/** The contents, in order. */
export const CHAPTERS: { id: TourChapter; title: string }[] = [
  { id: 'input', title: 'Input' },
  { id: 'attention', title: 'Attention' },
  { id: 'ffn', title: 'FFN' },
  { id: 'output', title: 'Output' },
]

/** The chapter a group's step belongs to: a block's steps up to and including its first residual add are attention, the rest feed-forward. */
export function chapterOf(target: Target, stages: LayerStage[], stageNo: number): TourChapter {
  if (target === 'embed') return 'input'
  if (target === 'head') return 'output'
  return stageNo <= stages.findIndex((s) => s.kind === 'residual') + 1 ? 'attention' : 'ffn'
}

/** Where a chapter starts: the flow step and the inspector step number (1-based). Attention and Feed-forward start in L0. */
export function chapterStart(c: GptOssConfig, ch: TourChapter): { step: number; stageNo: number } {
  switch (ch) {
    case 'input': return { step: -1, stageNo: 1 }
    case 'attention': return { step: 0, stageNo: 1 }
    case 'ffn': return { step: 0, stageNo: layerStages(c, 0).findIndex((s) => s.kind === 'residual') + 2 }
    case 'output': return { step: c.num_hidden_layers, stageNo: 1 }
  }
}

/** The concept behind an op, by its card title; Softmax and the residual add read differently by where they sit. */
function explain(s: LayerStage, chapter: Chapter): string | null {
  if (s.title.startsWith('Residual add')) {
    return chapter === 'attention'
      ? 'The attention output is added to the residual stream; the block’s input goes around the attention unchanged.'
      : 'The feed-forward output joins the residual stream. That completes one block; the next block repeats every step with its own weights.'
  }
  switch (s.title) {
    case 'Tokenize': return 'The prompt is cut into tokens, and each token becomes its id in the vocabulary.'
    case 'Embed': return 'Each id picks one row of the embedding matrix. That row is the token’s residual stream, which every block reads from and adds to.'
    case 'Normalization': return 'RMSNorm rescales the vector to a steady size and multiplies each channel by a learned weight, so the next operation sees inputs of a predictable scale.'
    case 'Projection': return 'Matrix multiplies turn the normalized vector into queries, keys and values, split into attention heads.'
    case 'Positional encoding': return 'RoPE rotates pairs of query and key channels by angles that grow with the token’s position, so a query·key product depends on how far apart two tokens are.'
    case 'Grouping': return 'Several query heads share one key/value head (grouped-query attention). This step only regroups the queries by the head they share; nothing is computed.'
    case 'Scoring': return 'Each query head takes a dot product with the key of every token it may see, scaled by 1/√d_h. The mask on this card shows which keys those are.'
    case 'Softmax':
      if (s.kind === 'attention') return 'Softmax turns each row of scores into weights that are positive and sum to 1.'
      if (s.kind === 'ffn') return 'Softmax over the picked experts’ scores gives their mixing weights.'
      return null
    case 'P·V': return 'Each head sums the value vectors weighted by its attention weights, pulling in information from the tokens it attends to.'
    case 'O_proj': return 'The heads are concatenated, and one matrix multiply maps them back to the width of the residual stream.'
    case 'Router': return 'A small matrix multiply scores every expert for this token.'
    case 'TopK': return 'Only the best-scoring experts run; the other experts’ weights are not read for this token.'
    case 'Gate_up': return 'Each picked expert multiplies the vector by its gate and up matrices, widening it.'
    case 'SwiGLU':
    case 'SiTU': return 'The gate branch, through a smooth nonlinearity, scales the up branch channel by channel.'
    case 'Down': return 'Each expert’s down matrix maps its activations back to the stream’s width.'
    case 'Weighted sum': return 'The experts’ outputs are mixed with the router’s weights.'
    case 'Output': return 'One matrix multiply with the unembedding matrix scores every vocabulary entry: the logits.'
    case 'Prediction': return 'Softmax turns the logits into next-token probabilities. The token picked from them is appended, and the whole pass runs again.'
    default: return null
  }
}

/** What the tour says at a step: the concept, or null when none is written for this op; and its tensors in and out from the card. */
export function tourText(s: LayerStage, chapter: Chapter): { explain: string | null; io: string } {
  const ins = s.inputs.map((i) => `${i.name} ${i.value}`).join(', ') || 'the prompt'
  const outs = s.outputs.map((o) => `${o.name} ${o.value}`).join(', ')
  return { explain: explain(s, chapter), io: `In: ${ins}. Out: ${outs}.` }
}
