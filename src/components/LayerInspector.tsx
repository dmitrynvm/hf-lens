import katex from 'katex'
import 'katex/dist/katex.min.css'
import { memo, useId, useMemo, useState } from 'react'
import { tensorKeys, type ScopeTensors, type StageKeys } from '../model/activations'
import { expertGrid, maskChart } from '../model/blockCharts'
import type { GptOssConfig } from '../model/config'
import type { KvDtype } from '../model/kvcache'
import type { Target } from '../model/network'
import type { PromptToken } from '../model/promptTokenizer'
import type { LayerRoute } from '../model/routing'
import { endStages, KV_CACHE_DTYPE, layerStages, qkvHeads, type IoCell, type LayerStage, type StageIO } from '../model/stages'
import { ExpertFigure, MaskFigure } from './BlockCharts'
import { InputViews, LoadStatus, RowViews } from './InputIntrospection'
import { EXAMPLE_ANSWER, PROMPT, TOKENS_SHOWN, useMatrixRows, usePromptTokens, type PromptTokens } from './inputHooks'
import { DecodeSteps, HeadPositionView, OutputViews } from './OutputIntrospection'
import { ActivationGrid, WeightCharts } from './StageCharts'
import type { StripMarks } from './VectorStrip'

interface Props {
  config: GptOssConfig
  /** Hugging Face repo id: the Tokenize, Embed and Output cards fetch its tokenizer and embedding / lm_head rows. */
  repo: string
  selected: Target
  route?: LayerRoute
  /** The step clicked on the diagram or the timeline's lane (1-based), its card marked. */
  stage?: number
  /** The deployment's KV cache dtype, the type the cache tensors' heads give. */
  kvDtype: KvDtype
  /** The pointer entered (a step number, 1-based) or left (null) a card: its diagram part lights. */
  onHoverStage: (stage: number | null) => void
}

/** The tensors split into attention heads on the Grouping and Scoring cards: queries, keys, values, scores, gathered values, the appended K/V. */
const HEAD_TENSORS = new Set(['q', 'k', 'v', 's', 'Vs', 'kv_cache[-1]'])

/** Cards titled by their role keep the diagram op's name as a tag. */
const OP_TAGS: Record<string, string> = {
  Projection: 'Q_proj, K_proj, V_proj',
  'Positional encoding': 'RoPE',
  Grouping: 'GQA',
  Scoring: 'Q·Kᵀ',
  Prediction: 'Softmax',
}

interface BodyProps {
  io: StageIO
  /** Seed keys of the step's inputs and outputs (`tensorKeys`). */
  keys: StageKeys
  /** The scope's RoPE outputs and what they were turned from. */
  sources: ScopeTensors['sources']
  repo: string
  tokens: PromptTokens
  /** The prompt tokens the strips show. */
  shown: PromptToken[]
  /** m: the AttnRes block sums so far at this layer. */
  blockSums: number
  /** The layer's routed experts, whose rows the expert weights show. */
  routed?: readonly number[]
  kvDtype: KvDtype
  /** No note or weights, only the strips and the computation (the Normalization and Projection cards). */
  stripsOnly: boolean
  /** Head and group divisions for a tensor's strips (the Grouping and Attention steps), if it has any. */
  marks?: (cell: IoCell) => StripMarks | undefined
}

/** TeX typeset inline, as KaTeX HTML. */
const inlineTex = (tex: string) => katex.renderToString(tex, { throwOnError: false })

/**
 * A step's formula, typeset by KaTeX from its own TeX, then a row per symbol of it: the symbol, its domain, the code's
 * name for it, its element type (a cached tensor in `kvDtype`), the model's value of a scalar, and its meaning.
 */
function FormulaPanel({ id, math, vars, kvDtype }: Pick<StageIO, 'math' | 'vars'> & { id: string; kvDtype: KvDtype }) {
  const html = useMemo(() => katex.renderToString(math, { displayMode: true, throwOnError: false }), [math])
  const rows = useMemo(() => vars.map((v) => ({ ...v, sym: inlineTex(v.sym), domain: inlineTex(v.domain) })), [vars])
  return (
    <div id={id}>
      <div className="stage-math" dangerouslySetInnerHTML={{ __html: html }} />
      <table className="formula-vars">
        <thead>
          <tr>
            <th>Symbol</th>
            <th>Domain</th>
            <th>Code</th>
            <th>dtype</th>
            <th className="num">Value</th>
            <th>Meaning</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((v, i) => (
            <tr key={i}>
              <td dangerouslySetInnerHTML={{ __html: v.sym }} />
              <td dangerouslySetInnerHTML={{ __html: v.domain }} />
              <td className="mono">{v.code}</td>
              <td className="mono">{v.dtype === KV_CACHE_DTYPE ? kvDtype : v.dtype}</td>
              <td className="num mono">{v.value ?? '—'}</td>
              <td>{v.def}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/**
 * What a step computes: the code line by line, always shown. Its "Computation" caption is a toggle, closed at first,
 * that opens the formula and its symbols under the code.
 */
function Computation({ math, vars, code, kvDtype }: Pick<StageIO, 'math' | 'vars' | 'code'> & { kvDtype: KvDtype }) {
  const [open, setOpen] = useState(false)
  const panel = useId()
  return (
    <>
      <button type="button" className="inspector-label formula-toggle" aria-expanded={open} aria-controls={panel} onClick={() => setOpen((o) => !o)}>
        Computation
      </button>
      <div className="stage-code">
        {code.map((line, i) => <code key={i}>{line}</code>)}
      </div>
      {open && <FormulaPanel id={panel} math={math} vars={vars} kvDtype={kvDtype} />}
    </>
  )
}

/** A step: each token's tensors in → out as strips (illustrative), its weights as real rows from the checkpoint, then what it computes. */
function StageBody({ io, keys, sources, repo, tokens, shown, blockSums, routed, kvDtype, stripsOnly, marks }: BodyProps) {
  const inputs = useMemo(() => io.inputs.map((cell, i) => ({ cell, key: keys.inputs[i], marks: marks?.(cell) })), [io, keys, marks])
  const outputs = useMemo(() => io.outputs.map((cell, j) => ({ cell, key: keys.outputs[j], marks: marks?.(cell) })), [io, keys, marks])
  return (
    <>
      <LoadStatus status={tokens.status} error={tokens.error} loading={`Loading the tokenizer from ${repo}…`} />
      {tokens.status === 'ready' && (
        <ActivationGrid inputs={inputs} outputs={outputs} sources={sources} tokens={shown} blockSums={blockSums} kvDtype={kvDtype} />
      )}
      {!stripsOnly && tokens.status === 'ready' && <p className="io-note">Illustrative values, seeded per token: the app runs no layers.</p>}
      {!stripsOnly && io.weights.length > 0 && (
        <>
          <span className="inspector-label">Weights</span>
          <WeightCharts repo={repo} weights={io.weights} routed={routed} />
        </>
      )}
      <Computation math={io.math} vars={io.vars} code={io.code} kvDtype={kvDtype} />
    </>
  )
}

/** The token's routed experts, heaviest first, with their router weights. */
function RouteTable({ route, k, E }: { route?: LayerRoute; k: number; E: number }) {
  return (
    <div className="expert-grid-section">
      <span className="inspector-label">Routed experts ({k} of {E})</span>
      {route ? (
        <table className="expert-route-table">
          <thead>
            <tr>
              <th className="num">#</th>
              <th>Expert</th>
              <th className="num">Router weight</th>
            </tr>
          </thead>
          <tbody>
            {route.experts.map((exp, idx) => (
              <tr key={exp}>
                <td className="num mono">{idx + 1}</td>
                <td className="mono">E{exp}</td>
                <td className="num mono">{((route.weights[idx] ?? 0) * 100).toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        <span className="muted-text">None</span>
      )}
    </div>
  )
}

/** Memoized: it renders the deferred selection, so the diagram's frequent re-renders skip it. */
export const LayerInspector = memo(function LayerInspector({ config, repo, selected, route, stage, kvDtype, onHoverStage }: Props) {
  // The answer lives here, so it survives selection changes and model switches (re-tokenized for the new model); the prompt is fixed.
  const [answer, setAnswer] = useState(EXAMPLE_ANSWER)
  const input = selected === 'embed'
  const output = selected === 'head'
  const tokens = usePromptTokens(repo, config, PROMPT, answer)
  const ready = tokens.status === 'ready'
  const shown = useMemo(() => tokens.prompt.slice(0, TOKENS_SHOWN), [tokens.prompt])
  const embedRows = useMatrixRows(repo, 'embed', shown.map((t) => t.id), input && ready)
  const headRows = useMatrixRows(repo, 'head', tokens.answer.slice(0, TOKENS_SHOWN).map((t) => t.id), output && ready)
  const stages = useMemo(() => (typeof selected === 'number' ? layerStages(config, selected) : endStages(config, selected)), [config, selected])
  const keys = useMemo(() => tensorKeys(stages, typeof selected === 'number' ? `L${selected}` : selected), [stages, selected])
  /**
   * Head divisions of the query, key and value tensors the Grouping and Scoring steps pass, read off their shapes: nh query
   * heads with every other K/V group shaded, nKv groups (or K/V heads), or k and v stacked over nKv heads each.
   */
  const headMarks = useMemo(() => {
    if (typeof selected !== 'number') return undefined
    const { nh, nKv } = qkvHeads(config, selected)
    if (nh === nKv) return undefined
    return ({ name, value }: IoCell): StripMarks | undefined => {
      if (!HEAD_TENSORS.has(name)) return undefined
      if (value.startsWith(`[${nh} ×`)) return { ticks: nh, bands: nKv }
      if (value.startsWith(`[${nKv} ×`)) return { ticks: nKv, bands: nKv }
      if (value.startsWith(`2 × [${nKv} ×`)) return { ticks: 2 * nKv, bands: 2 * nKv }
      return undefined
    }
  }, [config, selected])
  const bs = config.attn_res_block_size
  // m: the embedding, then one closed block sum per bs/2 layers.
  const blockSums = bs && typeof selected === 'number' ? 1 + Math.floor(selected / (bs / 2)) : 1
  const isDense = typeof selected === 'number' && selected < (config.first_k_dense_replace ?? 0)
  const E = config.num_local_experts
  const k = config.num_experts_per_tok
  /** The first card of a kind carries the sublayer's tag. */
  const first = (kind: LayerStage['kind'], idx: number) => stages.findIndex((x) => x.kind === kind) === idx
  /** The card where the attention type shapes the computation: its mask (which keys each query sees) is drawn there. */
  const masked = (s: LayerStage) => s.kind === 'attention' && (s.title === 'Scoring' || s.title === 'Delta rule')

  const tag = (s: LayerStage, idx: number) => {
    const op = OP_TAGS[s.title]
    if (op) return <span className="attn-tag norm">{op}</span>
    if (s.kind === 'ffn' && first('ffn', idx)) return <span className="attn-tag moe">{isDense ? 'Dense FFN' : `MoE (${k} of ${E})`}</span>
    return s.kind === 'norm' ? <span className="attn-tag norm">RMSNorm</span> : null
  }

  return (
    <div className="layer-inspector">
      <ol className="layer-stages">
        {stages.map((s, idx) => (
          <li key={idx} className={`inspector-card layer-stage ${s.kind}${stage === idx + 1 ? ' linked' : ''}`} data-stage={idx + 1}
            aria-current={stage === idx + 1 ? 'step' : undefined} onPointerEnter={() => onHoverStage(idx + 1)} onPointerLeave={() => onHoverStage(null)}>
            <div className="card-title-row">
              <div className="stage-title">
                <span className="stage-num">{idx + 1}</span>
                <h4 className="card-heading">{s.title}</h4>
              </div>
              {tag(s, idx)}
            </div>
            {/* Input cards show their own views (the prompt's tokens, already the token ids, then each token's embedding row), then what they compute. */}
            {!input && (
              <StageBody
                io={s} keys={keys.steps[idx]} sources={keys.sources} repo={repo} tokens={tokens} shown={shown} blockSums={blockSums}
                routed={route?.experts} kvDtype={kvDtype} stripsOnly={s.kind === 'norm' || s.title === 'Projection'}
                marks={s.title === 'Grouping' || s.title === 'Scoring' ? headMarks : undefined}
              />
            )}
            {input && idx === 0 && <InputViews repo={repo} vocab={config.vocab_size} prompt={PROMPT} tokens={tokens} />}
            {input && idx === 1 && <RowViews repo={repo} tokens={tokens.prompt} rowsState={embedRows} noun="Embedding" />}
            {input && <Computation math={s.math} vars={s.vars} code={s.code} kvDtype={kvDtype} />}
            {output && idx === 0 && <HeadPositionView chat={tokens.chat} />}
            {output && idx === 1 && <OutputViews repo={repo} answer={answer} onAnswer={setAnswer} tokens={tokens} rowsState={headRows} />}
            {output && idx === 2 && <DecodeSteps c={config} tokens={tokens} />}
            {masked(s) && typeof selected === 'number' && <MaskFigure m={maskChart(config, selected)} />}
            {s.kind === 'ffn' && s.title === 'TopK' && !isDense && typeof selected === 'number' && (
              <ExpertFigure grid={expertGrid(config)} route={route} title={`L${selected} experts (simulated router): top-${k} of ${E}`} />
            )}
            {s.kind === 'ffn' && s.title === 'TopK' && !isDense && <RouteTable route={route} k={k} E={E} />}
          </li>
        ))}
      </ol>
    </div>
  )
})
