import { tokenizerFamily, type Segment } from './chatTemplate'
import type { GptOssConfig } from './config'
import type { PromptToken, TokenizeReply, TokenizeRequest } from './promptTokenizer'

let worker: Worker | undefined
let nextId = 0
const pending = new Map<number, { resolve: (tokens: PromptToken[][]) => void; reject: (e: Error) => void }>()

function tokenizerWorker(): Worker {
  if (worker) return worker
  const w = new Worker(new URL('./tokenizer.worker.ts', import.meta.url), { type: 'module' })
  w.onmessage = (e: MessageEvent<TokenizeReply>) => {
    const p = pending.get(e.data.id)
    if (!p) return
    pending.delete(e.data.id)
    if ('error' in e.data) p.reject(new Error(e.data.error))
    else p.resolve(e.data.tokens)
  }
  // The worker itself failed (its script did not load): fail what waits on it; the next request starts a new one.
  w.onerror = (e) => {
    e.preventDefault()
    for (const p of pending.values()) p.reject(new Error(e.message || 'The tokenizer worker failed'))
    pending.clear()
    w.terminate()
    worker = undefined
  }
  worker = w
  return w
}

/** Each segment list tokenized by `repo`'s tokenizer, in a worker: the tokenizer loads there, once per repo. */
export function tokenizeOffThread(repo: string, c: GptOssConfig, lists: Segment[][]): Promise<PromptToken[][]> {
  const id = nextId++
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject })
    tokenizerWorker().postMessage({ id, repo, family: tokenizerFamily(c), lists } satisfies TokenizeRequest)
  })
}
