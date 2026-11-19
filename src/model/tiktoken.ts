/**
 * Kimi's tokenizer: tiktoken byte-pair encoding over `tiktoken.model` (`base64 rank` per line), split first by the
 * pattern of `tokenization_kimi.py`. Byte strings are latin1 JS strings, one char per byte (what `atob` returns).
 */

const UPPER = String.raw`[[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]--\p{Script=Han}]`
const LOWER = String.raw`[[\p{Ll}\p{Lm}\p{Lo}\p{M}]--\p{Script=Han}]`
/** Python's `(?i:'s|'t|'re|'ve|'m|'ll|'d)?`; JS regexes have no inline case modifier. */
const CONTRACTION = String.raw`(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?`
export const KIMI_PATTERN = [
  String.raw`\p{Script=Han}+`,
  String.raw`[^\r\n\p{L}\p{N}]?${UPPER}*${LOWER}+${CONTRACTION}`,
  String.raw`[^\r\n\p{L}\p{N}]?${UPPER}+${LOWER}*${CONTRACTION}`,
  String.raw`\p{N}{1,3}`,
  String.raw` ?[^\s\p{L}\p{N}]+[\r\n]*`,
  String.raw`\s*[\r\n]+`,
  String.raw`\s+(?!\S)`,
  String.raw`\s+`,
].join('|')

/** Built with the constructor: the `v` flag is rejected in literals at the es2023 target. */
const PIECES = new RegExp(KIMI_PATTERN, 'gv')

/** The pre-tokenizer's pieces; they concatenate back to `text`. */
export function kimiPieces(text: string): string[] {
  return [...text.matchAll(PIECES)].map((m) => m[0])
}

/**
 * tiktoken's `_byte_pair_merge` on a latin1 piece: from single bytes, merge the adjacent pair whose concatenation has
 * the lowest rank (lowest index on ties) until no adjacent pair has a rank.
 */
export function bytePairEncode(piece: string, ranks: Map<string, number>): number[] {
  const whole = ranks.get(piece)
  if (whole !== undefined) return [whole]
  const parts = Array.from(piece)
  for (const b of parts) {
    if (!ranks.has(b)) throw new Error(`byte 0x${b.charCodeAt(0).toString(16).padStart(2, '0')} missing from tiktoken.model`)
  }
  const pairRank = (i: number) => ranks.get(parts[i] + parts[i + 1]) ?? Infinity
  const pairs = parts.slice(0, -1).map((_, i) => pairRank(i))
  for (;;) {
    let best = -1
    for (let i = 0; i < pairs.length; i++) if (pairs[i] !== Infinity && (best < 0 || pairs[i] < pairs[best])) best = i
    if (best < 0) break
    parts.splice(best, 2, parts[best] + parts[best + 1])
    pairs.splice(best, 1)
    if (best > 0) pairs[best - 1] = pairRank(best - 1)
    if (best < pairs.length) pairs[best] = pairRank(best)
  }
  return parts.map((p) => ranks.get(p)!)
}

const latin1 = (bytes: Uint8Array) => {
  let s = ''
  for (const b of bytes) s += String.fromCharCode(b)
  return s
}

export class TiktokenEncoder {
  private readonly ranks = new Map<string, number>()
  private readonly bytesOf: string[] = []
  private readonly names = new Map<number, string>()
  private readonly specials: Map<string, number>

  constructor(ranksFile: string, specials: Map<string, number>) {
    for (const line of ranksFile.split('\n')) {
      if (!line) continue
      const [b64, rank] = line.split(' ')
      const bytes = atob(b64)
      this.ranks.set(bytes, Number(rank))
      this.bytesOf[Number(rank)] = bytes
    }
    this.specials = specials
    for (const [name, id] of specials) this.names.set(id, name)
  }

  get baseSize(): number {
    return this.ranks.size
  }

  /** Ordinary text only: special-token strings are encoded as text, as Kimi does user text (`allow_special=False`). */
  encode(text: string): number[] {
    const utf8 = new TextEncoder()
    return kimiPieces(text).flatMap((p) => bytePairEncode(latin1(utf8.encode(p)), this.ranks))
  }

  specialId(name: string): number {
    const id = this.specials.get(name)
    if (id === undefined) throw new Error(`${name} is not a Kimi special token`)
    return id
  }

  piece(id: number): string {
    if (id >= this.baseSize) return this.names.get(id) ?? `<|reserved_token_${id}|>`
    return new TextDecoder().decode(Uint8Array.from(this.bytesOf[id], (c) => c.charCodeAt(0)))
  }
}
