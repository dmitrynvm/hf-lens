/** Where a colour theme comes from, as the Theme select groups them. */
export type PaletteGroup = 'Design systems' | 'UI frameworks' | 'Editor themes'

/**
 * A colour theme: a published palette mapped onto the app's colour tokens, for light and dark alike. Radix is the
 * default, in index.css; every other one is `src/themes/<id>.css`, its tokens under `:root[data-palette='<id>']`.
 */
export interface Palette {
  id: string
  name: string
  group: PaletteGroup
}

export const DEFAULT_PALETTE = 'radix'

/** Every theme, in the Theme select's order. */
export const PALETTES: readonly Palette[] = [
  { id: 'radix', name: 'Radix', group: 'Design systems' },
  { id: 'open-color', name: 'Open Color', group: 'UI frameworks' },
  { id: 'solarized', name: 'Solarized', group: 'Editor themes' },
  { id: 'ayu', name: 'Ayu', group: 'Editor themes' },
  { id: 'nord', name: 'Nord', group: 'Editor themes' },
]

export const PALETTE_GROUPS: readonly PaletteGroup[] = ['Design systems', 'UI frameworks', 'Editor themes']
