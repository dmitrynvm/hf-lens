import { loadPromptTokenizer, tokenizeSegments, type TokenizeReply, type TokenizeRequest } from './promptTokenizer'

// Loading a tokenizer parses tens of MB of JSON and builds its vocabulary (~400 ms for gpt-oss): here, off the main thread.
addEventListener('message', async (e: MessageEvent<TokenizeRequest>) => {
  const { id, repo, family, lists } = e.data
  let reply: TokenizeReply
  try {
    const t = await loadPromptTokenizer(repo, family)
    reply = { id, tokens: lists.map((s) => tokenizeSegments(t, s)) }
  } catch (err) {
    reply = { id, error: err instanceof Error ? err.message : String(err) }
  }
  postMessage(reply)
})
