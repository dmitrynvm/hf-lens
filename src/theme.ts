export type Theme = 'light' | 'dark'

/** localStorage key of the theme picked in Controls. The inline script in index.html reads it too. */
const THEME_KEY = 'gpt-oss.theme'

/** The theme picked in Controls, or null before the first pick. */
export function storedTheme(storage: Pick<Storage, 'getItem'> = localStorage): Theme | null {
  const t = storage.getItem(THEME_KEY)
  return t === 'light' || t === 'dark' ? t : null
}

export const saveTheme = (t: Theme, storage: Pick<Storage, 'setItem'> = localStorage) => storage.setItem(THEME_KEY, t)

/** The theme to start in: the last one picked, else (first visit) the OS's at load, not followed afterwards. */
export const initialTheme = (): Theme =>
  storedTheme() ?? (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light')

export const applyTheme = (t: Theme) => {
  document.documentElement.dataset.theme = t
}
