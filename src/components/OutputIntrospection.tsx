import type { GptOssConfig } from '../model/config'
import { showPiece, type PromptToken } from '../model/promptTokenizer'
import { LoadStatus, RowViews, TokenChips } from './InputIntrospection'
import { TOKENS_SHOWN, type MatrixRows, type PromptTokens } from './inputHooks'

/** RMSNorm card of the Output group: the one position the head reads, the last token of the chat-templated prompt. */
export function HeadPositionView({ chat }: { chat: PromptToken[] }) {
  const T = chat.length
  if (T === 0) return null
  return (
    <div>
      <span className="inspector-label">Reads position</span>
      <p className="mono">{T} of {T}: the last chat-template token</p>
      <TokenChips tokens={chat.slice(-1)} />
      <p className="muted">
        Generation needs only this position's logits: they pick token {T + 1}. Positions 1–{T - 1} matter here only through
        the keys and values the attention layers read.
      </p>
    </div>
  )
}

/** Output card: the answer box, its tokens, and the lm_head rows that score them, fetched from the checkpoint. */
export function OutputViews({ repo, answer, onAnswer, tokens, rowsState }: {
  repo: string
  answer: string
  onAnswer: (a: string) => void
  tokens: PromptTokens
  rowsState: MatrixRows
}) {
  return (
    <div>
      <span className="inspector-label">Answer</span>
      <p className="muted">
        An example reply, written by hand, not generated: the app runs no layers. Paste a real reply (for example from
        probe.py) to see the tokens the model would emit. Reply text only: the chat format's own tokens around it
        (reasoning or channel markers, the end-of-turn token) are not counted.
      </p>
      <textarea
        className="prompt-input mono"
        rows={8}
        maxLength={8000}
        aria-label="Answer to tokenize"
        value={answer}
        onChange={(e) => onAnswer(e.target.value)}
      />
      <LoadStatus status={tokens.status} error={tokens.error} loading={`Loading the tokenizer from ${repo}…`} />
      {tokens.status === 'ready' && (
        <>
          <span className="inspector-label">Answer tokens · {tokens.answer.length}</span>
          <TokenChips tokens={tokens.answer} />
          <p className="muted">
            Each answer token is one pass through every layer and this lm_head: logit[i] = x · lm_head.weight[i]. The rows below
            are the ones that score these tokens.
          </p>
          <RowViews repo={repo} tokens={tokens.answer} rowsState={rowsState} noun="lm_head" />
        </>
      )}
    </div>
  )
}

/** Softmax card: the answer as decoding steps, each a softmax over the vocabulary at a context one token longer. */
export function DecodeSteps({ c, tokens }: { c: GptOssConfig; tokens: PromptTokens }) {
  if (tokens.status !== 'ready') return null
  const T = tokens.chat.length
  const N = tokens.answer.length
  return (
    <div className="expert-grid-section">
      <span className="inspector-label">Decoding steps · {N}</span>
      <p className="muted">
        Each step turns the last position's logits into p over all {c.vocab_size.toLocaleString('en-US')} ids; sampling
        picks one, which joins the context for the next step. {N > 0 && `After ${N} steps the context is ${T + N} tokens (${T} prompt + ${N} answer).`}
      </p>
      {N > 0 && (
        <table className="expert-route-table">
          <thead>
            <tr>
              <th className="num">Step</th>
              <th className="num">Context</th>
              <th className="num">Position</th>
              <th>Emits</th>
              <th className="num">Id</th>
            </tr>
          </thead>
          <tbody>
            {tokens.answer.slice(0, TOKENS_SHOWN).map((t, k) => (
              <tr key={k}>
                <td className="num mono">{k + 1}</td>
                <td className="num mono">{T + k}</td>
                <td className="num mono">{T + k + 1}</td>
                <td className="mono">{showPiece(t.piece)}</td>
                <td className="num mono">{t.id}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {N > TOKENS_SHOWN && <p className="muted">First {TOKENS_SHOWN} of {N} steps.</p>}
    </div>
  )
}
