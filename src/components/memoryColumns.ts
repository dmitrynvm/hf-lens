import type { CSSProperties } from 'react'

/**
 * The columns every memory row shares (head, weights bar, KV segment), as CSS variables for an ancestor of the rows: the
 * model's weights and its KV cache split the width ∝ bytes, so the Network and Layer rows draw their bars and their KV
 * segments at one width and one place. Shares of 1000 keep the fr total above 1 (a smaller total would leave space unfilled).
 */
export function memoryColumns(weights: number, kvBytes: number): CSSProperties {
  const total = weights + kvBytes
  return { '--mem-w': `${(1000 * weights) / total}fr`, '--mem-kv': `${(1000 * kvBytes) / total}fr` } as CSSProperties
}
