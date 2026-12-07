import { Tokenizer } from '@huggingface/tokenizers'
import type { Segment, TokenizerFamily } from './chatTemplate'
import { HUB } from './hub'
import { TiktokenEncoder } from './tiktoken'

/** A token of the prompt: its id, its text, and whether it is a control (special/added) token. */
export interface PromptToken {
  id: number
  piece: string
  control: boolean
}

/** A checkpoint's tokenizer, whichever file it ships. */
export interface PromptTokenizer {
  /** Ordinary text to ids, no special tokens added. */
  encode(text: string): number[]
  /** The id of one special token's text. */
  specialId(text: string): number
  isControl(id: number): boolean
  piece(id: number): string
}

/** A request to the tokenizer worker: tokenize each segment list with `repo`'s tokenizer. */
export interface TokenizeRequest {
  id: number
  repo: string
  family: TokenizerFamily
  lists: Segment[][]
}
/** The worker's answer to request `id`: one token list per segment list, or why it failed. */
export type TokenizeReply = { id: number; tokens: PromptToken[][] } | { id: number; error: string }

const cache = new Map<string, Promise<PromptTokenizer>>()

async function hubFile(repo: string, file: string): Promise<Response> {
  const res = await fetch(`${HUB}/${repo}/resolve/main/${file}`)
  if (!res.ok) throw new Error(`${file}: HTTP ${res.status} from ${repo}`)
  return res
}

async function loadHf(repo: string): Promise<PromptTokenizer> {
  const [json, config] = await Promise.all([
    hubFile(repo, 'tokenizer.json').then((r) => r.json() as Promise<{ added_tokens: { id: number }[] }>),
    hubFile(repo, 'tokenizer_config.json').then((r) => r.json() as Promise<object>),
  ])
  const tok = new Tokenizer(json, config)
  const controlIds = new Set(json.added_tokens.map((a) => a.id))
  return {
    encode: (text) => tok.encode(text, { add_special_tokens: false }).ids,
    specialId: (text) => {
      const id = tok.token_to_id(text)
      if (id === undefined) throw new Error(`${text} is not in ${repo}'s vocabulary`)
      return id
    },
    isControl: (id) => controlIds.has(id),
    piece: (id) => tok.decode([id], { skip_special_tokens: false, clean_up_tokenization_spaces: false }),
  }
}

async function loadKimi(repo: string): Promise<PromptTokenizer> {
  const [ranks, config] = await Promise.all([
    hubFile(repo, 'tiktoken.model').then((r) => r.text()),
    hubFile(repo, 'tokenizer_config.json').then((r) => r.json() as Promise<{ added_tokens_decoder?: Record<string, { content: string }> }>),
  ])
  const specials = new Map(Object.entries(config.added_tokens_decoder ?? {}).map(([id, t]) => [t.content, Number(id)]))
  const enc = new TiktokenEncoder(ranks, specials)
  return {
    encode: (text) => enc.encode(text),
    specialId: (text) => enc.specialId(text),
    isControl: (id) => id >= enc.baseSize,
    piece: (id) => enc.piece(id),
  }
}

/** The repo's tokenizer, fetched once per repo; a failed load is forgotten so a retry refetches. */
export function loadPromptTokenizer(repo: string, family: TokenizerFamily): Promise<PromptTokenizer> {
  let p = cache.get(repo)
  if (!p) {
    p = family === 'kimi' ? loadKimi(repo) : loadHf(repo)
    p.catch(() => cache.delete(repo))
    cache.set(repo, p)
  }
  return p
}

/** Special segments are one special token each; plain ones are encoded as text. */
export function tokenizeSegments(t: PromptTokenizer, segments: Segment[]): PromptToken[] {
  return segments
    .flatMap((s) => (s.special ? [t.specialId(s.text)] : t.encode(s.text)))
    .map((id) => ({ id, piece: t.piece(id), control: t.isControl(id) }))
}

/** Whitespace made visible: space ·, newline ↵, tab ⇥. */
export const showPiece = (s: string) => s.replaceAll(' ', '·').replaceAll('\n', '↵').replaceAll('\t', '⇥')
