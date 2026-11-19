import { useEffect, useMemo, useState } from 'react'
import { chatSegments } from '../model/chatTemplate'
import type { GptOssConfig } from '../model/config'
import { loadRow, loadRowTable, type RowMatrix, type RowTable } from '../model/embedRows'
import { loadPromptTokenizer, tokenizeSegments, type PromptToken, type PromptTokenizer } from '../model/promptTokenizer'
import { loadWeightRow, loadWeightView, pickRows, PICKS, type RowPick } from '../model/weightRows'

/** The vector strips (embedding and lm_head) show the first this many tokens. */
export const TOKENS_SHOWN = 16

/** The inspector's prompt: fixed, so every model shows how its own tokenizer splits the same text. */
export const PROMPT = 'Write a Hello World program in C++.'
/** A typical reply to PROMPT, written by hand (the app runs no layers): the Output cards' starting answer. */
export const EXAMPLE_ANSWER = `Here is a simple Hello World program in C++:

\`\`\`cpp
#include <iostream>

int main() {
    std::cout << "Hello, World!" << std::endl;
    return 0;
}
\`\`\`
`

export type Status = 'idle' | 'loading' | 'ready' | 'error'

const message = (e: unknown) => (e instanceof Error ? e.message : String(e))

export interface PromptTokens {
  status: Status
  error?: string
  /** The prompt alone, as the model's tokenizer splits it. */
  prompt: PromptToken[]
  /** The prompt inside the chat template, as the model receives it. */
  chat: PromptToken[]
  /** The answer text, as the model would emit it token by token. */
  answer: PromptToken[]
}

const NO_TOKENS: PromptToken[] = []
const none = (status: Status, error?: string): PromptTokens => ({ status, error, prompt: NO_TOKENS, chat: NO_TOKENS, answer: NO_TOKENS })

/** The prompt and an answer tokenized by the repo's tokenizer. */
export function usePromptTokens(repo: string, c: GptOssConfig, prompt: string, answer: string): PromptTokens {
  // The loaded tokenizer, tagged with what it was loaded for so a stale result is never shown.
  const [loaded, setLoaded] = useState<{ repo: string; tokenizer?: PromptTokenizer; error?: string }>()
  useEffect(() => {
    let live = true
    loadPromptTokenizer(repo, c).then(
      (tokenizer) => live && setLoaded({ repo, tokenizer }),
      (e: unknown) => live && setLoaded({ repo, error: message(e) }),
    )
    return () => {
      live = false
    }
  }, [repo, c])

  // The template's "Current date", fixed when the inspector mounts.
  const [date] = useState(() => new Date().toLocaleDateString('en-CA'))
  const current = loaded?.repo === repo ? loaded : undefined
  const tokenizer = current?.tokenizer
  const tokens = useMemo(() => {
    if (!tokenizer) return undefined
    try {
      return {
        prompt: tokenizeSegments(tokenizer, [{ text: prompt, special: false }]),
        chat: tokenizeSegments(tokenizer, chatSegments(c, prompt, date)),
        answer: tokenizeSegments(tokenizer, [{ text: answer, special: false }]),
      }
    } catch (e) {
      return { error: message(e) }
    }
  }, [tokenizer, prompt, answer, c, date])

  if (current?.error) return none('error', current.error)
  if (!tokens) return none('loading')
  if ('error' in tokens) return none('error', tokens.error)
  return { status: 'ready', ...tokens }
}

export interface MatrixRows {
  status: Status
  error?: string
  table?: RowTable
  rows: Map<number, Float32Array>
}

/** Rows `ids` of the embedding or lm_head matrix, fetched by HTTP range from the checkpoint only while `active`. */
export function useMatrixRows(repo: string, matrix: RowMatrix, ids: number[], active: boolean): MatrixRows {
  const key = ids.join(',')
  const [loaded, setLoaded] = useState<{ repo: string; matrix: RowMatrix; key: string; table?: RowTable; rows?: Map<number, Float32Array>; error?: string }>()
  useEffect(() => {
    if (!active) return
    let live = true
    const wanted = key ? key.split(',').map(Number) : []
    loadRowTable(repo, matrix)
      .then(async (table) => {
        const rows = await Promise.all(wanted.map((id) => loadRow(table, id)))
        if (live) setLoaded({ repo, matrix, key, table, rows: new Map(wanted.map((id, i) => [id, rows[i]])) })
      })
      .catch((e: unknown) => live && setLoaded({ repo, matrix, key, error: message(e) }))
    return () => {
      live = false
    }
  }, [repo, matrix, key, active])

  const current = loaded?.repo === repo && loaded.matrix === matrix && loaded.key === key ? loaded : undefined
  if (!active) return { status: 'idle', rows: new Map() }
  if (current?.error) return { status: 'error', error: current.error, rows: new Map() }
  if (!current?.rows) return { status: 'loading', rows: new Map() }
  return { status: 'ready', table: current.table, rows: current.rows }
}

export interface WeightRows {
  status: Status
  error?: string
  rows: { pick: RowPick; values: Float32Array }[]
}

const NO_ROWS: WeightRows['rows'] = []

/** A few real rows of weight `name` (`TensorSpec.name`) from the checkpoint; expert weights show the routed experts `routed`. */
export function useWeightRows(repo: string, name: string, routed: readonly number[] | undefined): WeightRows {
  const experts = (routed ?? Array.from({ length: PICKS }, (_, e) => e)).join(',')
  const key = `${repo}|${name}|${experts}`
  const [loaded, setLoaded] = useState<{ key: string; rows?: WeightRows['rows']; error?: string }>()
  useEffect(() => {
    let live = true
    loadWeightView(repo, name)
      .then(async (view) => {
        const picks = pickRows(view.rows, view.experts ? experts.split(',').map(Number) : undefined)
        const values = await Promise.all(picks.map((p) => loadWeightRow(repo, view, p)))
        if (live) setLoaded({ key, rows: picks.map((pick, i) => ({ pick, values: values[i] })) })
      })
      .catch((e: unknown) => live && setLoaded({ key, error: message(e) }))
    return () => {
      live = false
    }
  }, [repo, name, experts, key])

  const current = loaded?.key === key ? loaded : undefined
  if (current?.error) return { status: 'error', error: current.error, rows: NO_ROWS }
  if (!current?.rows) return { status: 'loading', rows: NO_ROWS }
  return { status: 'ready', rows: current.rows }
}
