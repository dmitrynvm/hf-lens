import type { CSSProperties } from 'react'

/**
 * A memory row's columns (head, weights bar, KV segment), as CSS variables for the row or an ancestor: weights and KV
 * cache split the width ∝ bytes. The panel sets the model's split, which the Network row and the timeline's bands share;
 * the Layer row overrides it with its group's own. Shares of 1000 keep the fr total above 1 (a smaller total would leave
 * space unfilled).
 */
export function memoryColumns(weights: number, kvBytes: number): CSSProperties {
  const total = weights + kvBytes
  return { '--mem-w': `${(1000 * weights) / total}fr`, '--mem-kv': `${(1000 * kvBytes) / total}fr` } as CSSProperties
}
