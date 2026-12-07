/// <reference types="node" />
// Vitest stubs CSS imports (`?raw` included) to empty strings, so the stylesheets are read from disk.
import { readdirSync, readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { DEFAULT_PALETTE, PALETTES } from '.'

const dir = new URL('.', import.meta.url)
const radix = readFileSync(new URL('../index.css', dir), 'utf8')
const files = Object.fromEntries(readdirSync(dir).filter((f) => f.endsWith('.css')).map((f) => [`./${f}`, readFileSync(new URL(f, dir), 'utf8')]))

/** The custom properties a rule block sets, from its selector to its closing brace. */
function tokensOf(css: string, selector: string): Map<string, string> | undefined {
  const at = css.indexOf(`${selector} {`)
  if (at < 0) return undefined
  const body = css.slice(at + selector.length + 2, css.indexOf('\n}', at))
  return new Map([...body.matchAll(/^\s*--([a-z0-9-]+):\s*([^;]+);/gm)].map((m) => [m[1], m[2].trim()]))
}

/** Every colour token a theme must set: those Radix (index.css's light block) gives a colour of its own, not one derived from another token. */
const isColour = (v: string) => /^(#|color-mix\(|oklch\()/.test(v) && !v.includes('var(')
const colourTokens = [...tokensOf(radix, ':root')!].filter(([, v]) => isColour(v)).map(([k]) => k).sort()

// sRGB ⇄ OKLab, enough to resolve the values themes use: hex, color-mix(in oklab, A p%, B), oklch(from A L C h).
const lin = (c: number) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4)
const gam = (c: number) => { c = Math.min(1, Math.max(0, c)); return c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055 }
type Rgb = [number, number, number]
function toLab([r, g, b]: Rgb): Rgb {
  const [R, G, B] = [r, g, b].map(lin)
  const l = Math.cbrt(0.4122214708 * R + 0.5363325363 * G + 0.0514459929 * B), m = Math.cbrt(0.2119034982 * R + 0.6806995451 * G + 0.1073969566 * B), s = Math.cbrt(0.0883024619 * R + 0.2817188376 * G + 0.6299787005 * B)
  return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s, 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s]
}
function fromLab([L, a, b]: Rgb): Rgb {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3, m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3, s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3
  return [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s, -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s].map(gam) as Rgb
}
function resolve(v: string, backdrop: Rgb): Rgb {
  const hex = v.match(/^#([0-9a-f]{6})([0-9a-f]{2})?$/i)
  if (hex) {
    const c = [0, 2, 4].map((i) => parseInt(hex[1].slice(i, i + 2), 16) / 255) as Rgb
    const a = hex[2] ? parseInt(hex[2], 16) / 255 : 1
    return c.map((x, i) => x * a + backdrop[i] * (1 - a)) as Rgb
  }
  const mix = v.match(/^color-mix\(in oklab, (.+) ([\d.]+)%, (.+)\)$/)
  if (mix) { const p = +mix[2] / 100, x = toLab(resolve(mix[1], backdrop)), y = toLab(resolve(mix[3], backdrop)); return fromLab(x.map((c, i) => c * p + y[i] * (1 - p)) as Rgb) }
  const rel = v.match(/^oklch\(from (#[0-9a-f]{6}) ([\d.]+) ([\d.]+) h\)$/i)
  if (rel) { const [, a, b] = toLab(resolve(rel[1], backdrop)), h = Math.atan2(b, a), C = +rel[3]; return fromLab([+rel[2], C * Math.cos(h), C * Math.sin(h)]) }
  throw new Error(`unresolved colour ${v}`)
}
const luminance = (c: Rgb) => c.map(lin).reduce((s, x, i) => s + x * [0.2126, 0.7152, 0.0722][i], 0)
const contrast = (a: Rgb, b: Rgb) => { const [x, y] = [luminance(a), luminance(b)].sort((p, q) => q - p); return (x + 0.05) / (y + 0.05) }

/** Each theme's colours per mode, resolved: Radix's dark block over its light one, every other theme's own two blocks. */
function themeColours(): [string, Map<string, Rgb>][] {
  const sets: [string, Map<string, string>][] = [['radix light', tokensOf(radix, ':root')!], ['radix dark', new Map([...tokensOf(radix, ':root')!, ...tokensOf(radix, ":root[data-theme='dark']")!])]]
  for (const [file, css] of Object.entries(files)) {
    const id = file.slice(2, -4)
    sets.push([`${id} light`, tokensOf(css, `:root[data-palette='${id}']`)!], [`${id} dark`, tokensOf(css, `:root[data-palette='${id}'][data-theme='dark']`)!])
  }
  return sets.map(([name, t]) => {
    const value = (k: string): string => { const v = t.get(k)!; const ref = v.match(/^var\(--([a-z0-9-]+)\)$/); return ref ? value(ref[1]) : v }
    const paper = resolve(value('paper'), [1, 1, 1])
    return [name, new Map(colourTokens.map((k) => [k, resolve(value(k), paper)]))]
  })
}

describe('colour themes', () => {
  it('lists every theme file, and has a file for every listed theme but the default', () => {
    const ids = Object.keys(files).map((f) => f.slice(2, -4)).sort()
    expect(ids).toEqual(PALETTES.map((p) => p.id).filter((id) => id !== DEFAULT_PALETTE).sort())
  })

  // A token a theme leaves out falls back to Radix's, or in dark to the theme's own light value: a wrong colour, silently.
  it('sets every colour token, and only those, in both light and dark', () => {
    expect(colourTokens.length).toBeGreaterThan(30)
    for (const [file, css] of Object.entries(files)) {
      const id = file.slice(2, -4)
      for (const selector of [`:root[data-palette='${id}']`, `:root[data-palette='${id}'][data-theme='dark']`]) {
        const tokens = tokensOf(css, selector)
        expect(tokens, `${file} ${selector}`).toBeDefined()
        expect([...tokens!.keys()].sort(), `${file} ${selector}`).toEqual(colourTokens)
      }
    }
  })

  // Harmonized in every theme: controls and diagram lines stand off every surface they sit on (WCAG 1.4.11), text
  // reads on every surface (1.4.3), and the accent and the text on it both hold.
  it('keeps every theme readable: control edges, wires and the accent at 3:1, text at 4.5:1', () => {
    const floors: [string, number, string[]][] = [
      ['field-edge', 3, ['paper', 'chrome', 'field', 'track']],
      ['frame', 3, ['paper', 'chrome', 'field']],
      ['wire', 3, ['paper', 'field', 'sliding-wash', 'full-wash']],
      ['line', 3, ['paper', 'chrome', 'field']],
      ['on-line', 4.5, ['line']],
      ['muted', 4.5, ['paper', 'chrome', 'field']],
      ...['sliding-text', 'full-text', 'bf16-text', 'mxfp4-text', 'mxfp8-text', 'nvfp4-text', 'fail'].map((t): [string, number, string[]] => [t, 4.5, ['paper', 'chrome', 'field']]),
    ]
    for (const [theme, c] of themeColours()) {
      for (const [token, min, backs] of floors) for (const back of backs) {
        expect(contrast(c.get(token)!, c.get(back)!), `${theme}: --${token} on --${back}`).toBeGreaterThanOrEqual(min)
      }
      // the raised field stands off the page, in its mode's direction
      const [field, paper] = [luminance(c.get('field')!), luminance(c.get('paper')!)]
      expect(theme.endsWith('dark') ? field > paper : field >= paper, `${theme}: field raised`).toBe(true)
    }
  })
})
