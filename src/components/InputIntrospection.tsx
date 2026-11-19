import { rowStats } from '../model/embedRows'
import { showPiece, type PromptToken } from '../model/promptTokenizer'
import { TOKENS_SHOWN, type MatrixRows, type PromptTokens, type Status } from './inputHooks'
import { VectorStrip } from './VectorStrip'

export function LoadStatus({ status, error, loading }: { status: Status; error?: string; loading: string }) {
  if (status === 'loading') return <p className="muted">{loading}</p>
  if (status === 'error') return <p className="field-error" role="alert">{error}</p>
  return null
}

/** One token: its text over its id; given the largest id, a meter along the bottom edge places the id in 0 … maxId. */
function TokenChip({ token: t, maxId }: { token: PromptToken; maxId?: number }) {
  return (
    <span
      className={`token-chip${t.control ? ' control' : ''}${maxId === undefined ? '' : ' metered'}`}
      title={maxId === undefined ? undefined : `id ${t.id.toLocaleString('en-US')} of 0 – ${maxId.toLocaleString('en-US')}`}
    >
      <span className="token-text mono">{showPiece(t.piece)}</span>
      <span className="token-id mono">{t.id}</span>
      {maxId !== undefined && (
        <span className="token-meter" aria-hidden="true">
          <span style={{ width: `${(100 * t.id) / maxId}%` }} />
        </span>
      )}
    </span>
  )
}

export function TokenChips({ tokens, maxId }: { tokens: PromptToken[]; maxId?: number }) {
  return (
    <ol className="token-chips">
      {tokens.map((t, i) => (
        <li key={i}>
          <TokenChip token={t} maxId={maxId} />
        </li>
      ))}
    </ol>
  )
}

/** Tokenize card, one row: the fixed prompt → its tokens; each chip's meter places its id within the vocabulary. */
export function InputViews({ repo, vocab, prompt, tokens }: { repo: string; vocab: number; prompt: string; tokens: PromptTokens }) {
  return (
    <div className="prompt-row">
      <div>
        <span className="var-label">prompt<span className="tensor-sig"> str</span></span>
        <p className="prompt-input prompt-text mono">{prompt}</p>
      </div>
      <span className="io-arrow input-arrow" aria-hidden="true">→</span>
      <div>
        <span className="var-label">input_ids{tokens.status === 'ready' && <span className="tensor-sig"> [{tokens.prompt.length}] int64 ∈ [0, {vocab - 1}]</span>}</span>
        <div>
          <LoadStatus status={tokens.status} error={tokens.error} loading={`Loading the tokenizer from ${repo}…`} />
          {tokens.status === 'ready' && <TokenChips tokens={tokens.prompt} maxId={vocab - 1} />}
        </div>
      </div>
    </div>
  )
}

/** The variables the two columns hold, as the step's code names them: the token ids, and each id's row of the matrix. */
const ROW_NAMES = {
  Embedding: ['input_ids', 'hidden_states'], // hidden_states = model.embed_tokens.weight[input_ids]
  lm_head: ['input_ids', 'lm_head.weight[input_ids]'],
} as const

/** Embed or Output card: each token's chip → its row of the embedding (`Embedding`) or lm_head (`lm_head`) matrix as bars, fetched from the checkpoint. */
export function RowViews({ repo, tokens, rowsState, noun }: { repo: string; tokens: PromptToken[]; rowsState: MatrixRows; noun: 'Embedding' | 'lm_head' }) {
  const shown = tokens.slice(0, TOKENS_SHOWN)
  const { table, rows, status } = rowsState
  const stats = new Map([...rows].map(([id, row]) => [id, rowStats(row)]))
  const maxAbs = Math.max(0, ...[...stats.values()].map((s) => s.maxAbs))
  const lower = noun === 'Embedding' ? 'embedding' : noun

  return (
    <div>
      {tokens.length > TOKENS_SHOWN && <p className="muted">First {TOKENS_SHOWN} of {tokens.length} tokens.</p>}
      <LoadStatus status={status} error={rowsState.error} loading={`Fetching ${lower} rows from ${repo}…`} />
      {status === 'ready' && table && (
        <ol className="embed-vectors">
          <li className="embed-vector embed-head">
            <span className="var-label io-head">{ROW_NAMES[noun][0]}<span className="tensor-sig">[{tokens.length}] int64</span></span>
            <span className="var-label io-head">
              {ROW_NAMES[noun][1]}
              <span className="tensor-sig">[{tokens.length} × {table.H}] {table.dtype.toLowerCase()}</span>
            </span>
          </li>
          {shown.map((t, k) => (
            <li key={k} className="embed-vector">
              <TokenChip token={t} maxId={table.rows - 1} />
              <span className="io-arrow input-arrow" aria-hidden="true">→</span>
              <VectorStrip row={rows.get(t.id)!} rms={stats.get(t.id)!.rms} maxAbs={maxAbs} label={`${noun} row ${t.id}`} />
            </li>
          ))}
        </ol>
      )}
    </div>
  )
}
