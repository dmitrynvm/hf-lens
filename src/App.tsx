import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { AddModelForm } from './components/AddModel'
import { CompareDialog } from './components/CompareDialog'
import { ConfigDialog } from './components/ConfigDialog'
import { KvFields } from './components/KvFields'
import { Icon } from './components/Icon'
import { HoverTip } from './components/HoverTip'
import { LayerDetail } from './components/LayerStack'
import { Logo } from './components/Logo'
import { NetworkView } from './components/NetworkView'
import { TokenFlowControls } from './components/TokenFlowControls'
import { TourPanel } from './components/TourPanel'
import { advanceFront, Front, FRONT_SPEED, frontOf, inspectFlow, nudgeFlow, placeFlow, playFlow, positionAt, type FlowState, type StepPath } from './flow'
import { BUILTIN_MODELS, DEFAULT_MODEL, findModel, type ModelEntry } from './model/config'
import { contextStops, defaultKvDtype, KV_DTYPES, SEQ_STOPS, type KvDtype, type KvSetup } from './model/kvcache'
import { loadCustomModels, saveCustomModels } from './model/hub'
import { headerFacts } from './model/facts'
import { flowSequence, headX, isEnd, networkLayout, stageSpans, TOKENS, type End, type Target } from './model/network'
import { paramBreakdown } from './model/params'
import { simulateRouting } from './model/routing'
import { chapterStart, type TourChapter } from './model/tour'
import { applyPalette, applyTheme, initialTheme, savePalette, saveTheme, storedPalette, type Theme } from './theme'
import { PALETTE_GROUPS, PALETTES } from './themes'

interface HashState {
  /** `ModelEntry.id` of a listed model. */
  model: string
  /** config.json dialog open (`view=config`). */
  config: boolean
  layer: number
  /** Selected end of the network; `layer` keeps the last decoder layer. */
  end: End | null
  /** Tokens of context the KV cache is sized for (`ctx=`); null for the model's max_position_embeddings. */
  ctx: number | null
  /** KV cache element format (`kv=`); null for the model's default (`defaultKvDtype`). */
  kvDtype: KvDtype | null
  /** Sequences whose KV cache is held at once (`seqs=`); 1 when missing or not a stop. */
  seqs: number
}

/**
 * `model` is a bundled id (`120b`) or the repo id of a model added from Hugging Face in this browser.
 * Invalid or missing values fall back silently.
 */
function parseHash(models: readonly ModelEntry[]): HashState {
  const p = new URLSearchParams(location.hash.slice(1))
  const entry = findModel(models, p.get('model')) ?? findModel(models, DEFAULT_MODEL)!
  const model = entry.id
  const layerParam = p.get('layer')
  const layer = layerParam !== null && /^\d+$/.test(layerParam) ? Number(layerParam) : NaN
  const ctxParam = p.get('ctx')
  const ctx = ctxParam !== null && /^\d+$/.test(ctxParam) ? Number(ctxParam) : NaN
  const kvParam = KV_DTYPES.find((d) => d === p.get('kv')) ?? null
  const seqsParam = Number(p.get('seqs'))
  return {
    model,
    config: p.get('view') === 'config',
    layer: layer < entry.config.num_hidden_layers ? layer : 0,
    end: isEnd(layerParam) ? layerParam : null,
    ctx: ctx < entry.config.max_position_embeddings && contextStops(entry.config.max_position_embeddings).includes(ctx) ? ctx : null,
    kvDtype: kvParam !== defaultKvDtype(entry.config) ? kvParam : null,
    seqs: SEQ_STOPS.includes(seqsParam) ? seqsParam : 1,
  }
}

const hashOf = (s: HashState) =>
  `#model=${s.model}${s.config ? '&view=config' : ''}&layer=${s.end ?? s.layer}${s.ctx !== null ? `&ctx=${s.ctx}` : ''}${s.kvDtype !== null ? `&kv=${s.kvDtype}` : ''}${s.seqs !== 1 ? `&seqs=${s.seqs}` : ''}`

/** Simulated routing is seeded so every load, link and screenshot shows the same experts. */
const ROUTING_SEED = 42

/** The Controls header's theme toggles, in display order; exactly one is pressed. */
const THEME_OPTIONS = [
  { theme: 'light', label: 'Light theme', icon: 'sun' },
  { theme: 'dark', label: 'Dark theme', icon: 'moon' },
] as const

export default function App() {
  const [models, setModels] = useState<readonly ModelEntry[]>(() => [...BUILTIN_MODELS, ...loadCustomModels()])
  const [initial] = useState(() => parseHash(models))
  const [model, setModel] = useState(initial.model)
  const [configOpen, setConfigOpen] = useState(initial.config)
  const [compareOpen, setCompareOpen] = useState(false)
  /** The guided tour replaces the sidebar's layer detail; Space continues it. */
  const [tour, setTour] = useState(false)
  const [selectedLayer, setSelectedLayer] = useState(initial.layer)
  const [selectedEnd, setSelectedEnd] = useState(initial.end)
  const selected: Target = selectedEnd ?? selectedLayer
  const [ctx, setCtx] = useState(initial.ctx)
  const [kvDtype, setKvDtype] = useState(initial.kvDtype)
  const [seqs, setSeqs] = useState(initial.seqs)
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false)
  const [theme, setTheme] = useState<Theme>(initialTheme)
  useEffect(() => applyTheme(theme), [theme])
  const pickTheme = (t: Theme) => {
    setTheme(t)
    saveTheme(t)
  }
  const [palette, setPalette] = useState(storedPalette)
  useEffect(() => applyPalette(palette), [palette])
  const pickPalette = (id: string) => {
    setPalette(id)
    savePalette(id)
  }
  const select = useCallback((t: Target) => {
    if (typeof t === 'number') {
      setSelectedLayer(t)
      setSelectedEnd(null)
    } else {
      setSelectedEnd(t)
    }
  }, [])
  const [flow, setFlow] = useState<FlowState>({ playing: false, step: null, beat: 1 })
  /** Playback repeats the token's group instead of moving on. */
  const [loop, setLoop] = useState(false)
  /** The sidebar, whose buttons HoverTip names on hover. */
  const [sidebarEl, setSidebarEl] = useState<HTMLElement | null>(null)
  const [addOpen, setAddOpen] = useState(false)
  const entry = findModel(models, model)!
  const config = entry.config
  const kv = useMemo<KvSetup>(
    () => ({ ctx: ctx ?? config.max_position_embeddings, dtype: kvDtype ?? defaultKvDtype(config), seqs }),
    [ctx, kvDtype, seqs, config],
  )
  const L = config.num_hidden_layers
  /** The flow step a layer or end stands for: the embedding -1, lm_head L. */
  const stepOf = useCallback((t: Target) => (t === 'embed' ? -1 : t === 'head' ? L : t), [L])
  /** A click on a group, or a Cmd/Ctrl-click on one of its steps (a link to its card): select it. The token stays where it is, paused if it was playing; with none on the diagram, Play then starts from it. */
  const inspect = useCallback((t: Target) => {
    select(t)
    setFlow((f) => inspectFlow(f, stepOf(t)))
  }, [select, stepOf])
  /** The timeline clicked or scrubbed: select its layer or end and put the token on that beat of its path, playing or paused. */
  const place = useCallback((t: Target, beat: number) => {
    select(t)
    setFlow((f) => placeFlow(f, stepOf(t), beat))
  }, [select, stepOf])
  /** A click on a step on the diagram: select its layer or end and play from that beat of its path. */
  const play = useCallback((t: Target, beat: number) => {
    select(t)
    setFlow((f) => playFlow(f, stepOf(t), beat))
  }, [select, stepOf])
  /** Pause / resume in place, around a timeline drag. */
  const setPlaying = useCallback((playing: boolean) => setFlow((f) => ({ ...f, playing })), [])
  const name = entry.name
  /** Picking another model in the sidebar starts over at its first block, its longest context and its default KV dtype; a hash link keeps what it names. */
  const switchModel = (id: string) => {
    setModel(id)
    setCtx(null)
    setKvDtype(null)
    select(0)
  }
  const addModel = (m: ModelEntry) => {
    if (!findModel(models, m.id)) {
      const next = [...models, m]
      setModels(next)
      saveCustomModels(next.filter((x) => !BUILTIN_MODELS.includes(x)))
    }
    switchModel(m.id)
  }
  const breakdown = useMemo(() => paramBreakdown(config), [config])
  const routes = useMemo(() => simulateRouting(config, ROUTING_SEED), [config])
  const layout = useMemo(() => networkLayout(config, TOKENS), [config])

  const pathLengths = useMemo(() => layout.groups.map((g) => flowSequence(g).length), [layout])
  /** Beats of a flow step's path; groups run embed, L0…, head, so a step's group is `step + 1`. */
  const beatsOf = useCallback((step: number) => pathLengths[step + 1], [pathLengths])
  /** Beats lighting each flow step's inspector steps (its stageSpans' ends), or its last beat when it has none. */
  const stageEndsByGroup = useMemo(() => layout.groups.map((g) => {
    const items = flowSequence(g)
    const spans = stageSpans(g, items)
    return spans.length ? spans.map((s) => s.end) : [items.length]
  }), [layout])
  const stageEnds = useCallback((step: number) => stageEndsByGroup[step + 1], [stageEndsByGroup])

  /** The token stands on lm_head's last step: the tour's Continue finishes it. */
  const lastEnds = stageEnds(L)
  const atEnd = flow.step === L && flow.beat >= lastEnds[lastEnds.length - 1]
  /** Start the tour idle, before the embedding: the first Continue lights the embedding's first step. */
  const startTour = () => {
    setFlow({ playing: false, step: null, beat: 1 })
    setTour(true)
  }
  const tourNext = () => (atEnd ? setTour(false) : setFlow((f) => nudgeFlow(f, 1, L, stageEnds)))
  const tourBack = () => setFlow((f) => nudgeFlow(f, -1, L, stageEnds))
  const tourJump = (ch: TourChapter) => {
    const { step, stageNo } = chapterStart(config, ch)
    setFlow({ playing: false, step, start: step, beat: stageEnds(step)[stageNo - 1] })
  }
  /** t starts or ends the tour: the key handler, registered once, reads the latest through this ref. */
  const tourKey = useRef(() => {})
  useLayoutEffect(() => void (tourKey.current = () => (tour ? setTour(false) : startTour())))
  /** ↑ / ↓ step to the previous / next theme in the Theme select's order, wrapping round: the key handler, registered once, reads the latest through this ref. */
  const paletteKey = useRef<(dir: 1 | -1) => void>(() => {})
  useLayoutEffect(() => void (paletteKey.current = (dir) => {
    const i = PALETTES.findIndex((p) => p.id === palette)
    pickPalette(PALETTES[(i + dir + PALETTES.length) % PALETTES.length].id)
  }))

  /** Each flow step's path on the diagram, for the front: its group's span and its beats' fronts. */
  const paths = useMemo<StepPath[]>(() => layout.groups.map((g) => ({ x0: g.x0, x1: g.x1, heads: flowSequence(g).map(headX) })), [layout])
  const [front] = useState(() => new Front())
  /** The flow position the front was last put at or swept to: a flow state that differs came from outside. */
  const frontAt = useRef<{ step: number | null; beat: number }>({ step: null, beat: 1 })
  // An outside move (Play, a pick, a scrub, a nudge) puts the front where the token now stands; Pause leaves it mid-way.
  useLayoutEffect(() => {
    front.setPlaying(flow.playing)
    const at = frontAt.current
    if (flow.step === at.step && flow.beat === at.beat) return
    frontAt.current = { step: flow.step, beat: flow.beat }
    if (flow.step !== null) front.set(frontOf(paths, flow.step, flow.beat, flow.playing && flow.beat === 1))
  }, [flow, paths, front])
  // While playing, the front sweeps on at FRONT_SPEED every frame; the flow state follows only when the front begins a
  // beat or a step, or wraps back (a loop), so React renders once per beat while the lit path, the camera and the
  // playhead move every frame.
  useEffect(() => {
    if (!flow.playing) return
    let last = performance.now()
    let raf = requestAnimationFrame(function sweep(t) {
      // A long gap (a hidden tab) resumes where it left off instead of jumping ahead.
      const dt = Math.min(Math.max(0, t - last), 100)
      last = t
      const at = frontAt.current
      const x = advanceFront(paths, front.x, FRONT_SPEED * dt, loop && at.step !== null ? at.step : undefined)
      const wrapped = x < front.x
      front.set(x)
      const pos = positionAt(paths, x)
      if (wrapped || pos.step !== at.step || pos.beat > at.beat) {
        frontAt.current = pos
        setFlow((f) => ({ ...f, step: pos.step, beat: pos.beat }))
      }
      raf = requestAnimationFrame(sweep)
    })
    return () => cancelAnimationFrame(raf)
  }, [flow.playing, paths, front, loop])

  useEffect(() => {
    history.replaceState(null, '', hashOf({ model, config: configOpen, layer: selectedLayer, end: selectedEnd, ctx, kvDtype, seqs }))
  }, [model, configOpen, selectedLayer, selectedEnd, ctx, kvDtype, seqs])

  useEffect(() => {
    document.title = `${name} · hf-lens`
  }, [name])

  // Hand-edited hash (address bar, pasted link on an open tab): adopt it, then normalize invalid values in place.
  useEffect(() => {
    const onHashChange = () => {
      const next = parseHash(models)
      setModel(next.model)
      setConfigOpen(next.config)
      setSelectedLayer(next.layer)
      setSelectedEnd(next.end)
      setCtx(next.ctx)
      setKvDtype(next.kvDtype)
      setSeqs(next.seqs)
      history.replaceState(null, '', hashOf(next))
    }
    window.addEventListener('hashchange', onHashChange)
    return () => window.removeEventListener('hashchange', onHashChange)
  }, [models])

  // [ toggles the sidebar, c the config.json dialog, m the model comparison and t the tour, and ↑ / ↓ (held, they repeat)
  // step through the themes, except while typing in a field. ↑ / ↓ leave alone the controls that take them themselves:
  // selects, sliders, and anything that already handled them (the timeline).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return
      const el = e.target as HTMLElement | null
      if (el?.closest('input, textarea, [contenteditable]')) return
      if ((e.key === 'ArrowUp' || e.key === 'ArrowDown') && !e.defaultPrevented && !el?.closest('select, [role="slider"]')) {
        e.preventDefault()
        paletteKey.current(e.key === 'ArrowUp' ? -1 : 1)
        return
      }
      if (e.repeat) return
      if (e.key === '[') {
        e.preventDefault()
        setSidebarCollapsed((c) => !c)
        return
      }
      if (e.key === 'c') {
        e.preventDefault()
        setConfigOpen((o) => !o)
        return
      }
      if (e.key === 'm') {
        e.preventDefault()
        setCompareOpen((o) => !o)
        return
      }
      if (e.key === 't') {
        e.preventDefault()
        tourKey.current()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  // A different model has a different layer count: keep the layer if it still exists, and stop any token flow.
  const [prevModel, setPrevModel] = useState(model)
  if (model !== prevModel) {
    setPrevModel(model)
    setSelectedLayer((l) => Math.min(l, L - 1))
    setFlow({ playing: false, step: null, beat: 1 })
  }

  // Selection follows every move of the token (a beat, a step, a nudge, a scrub): the embedding (step -1), each layer, lm_head (step L). A diagram click selects without moving it, and pausing is no move.
  const [prevAt, setPrevAt] = useState(flow)
  if (flow.step !== prevAt.step || flow.beat !== prevAt.beat) {
    setPrevAt(flow)
    if (flow.step !== null) select(flow.step < 0 ? 'embed' : flow.step >= L ? 'head' : flow.step)
  }

  const facts = headerFacts(config, breakdown)

  return (
    <div className={`app ${sidebarCollapsed ? 'sidebar-collapsed' : ''}`}>
      <header className="topbar">
        <Logo />
        <h1 className="brand">{entry.repo}</h1>
        <dl className="topbar-facts">
          {facts.map((f) => (
            <div key={f.label} title={f.title}><dt>{f.label}</dt><dd>{f.value}</dd></div>
          ))}
        </dl>
      </header>

      <aside className="sidebar" id="sidebar" aria-label="Model controls" ref={setSidebarEl}>
        <div className="sidebar-inner" id="sidebar-panel">
          <div className="sidebar-header">
            <span className="sidebar-title">Controls</span>
            <div className="sidebar-header-actions">
              <div className="theme-switch" role="group" aria-label="Light or dark">
                {THEME_OPTIONS.map((o) => (
                  <button
                    key={o.theme}
                    type="button"
                    className="theme-option"
                    aria-label={o.label}
                    data-tip={o.label}
                    aria-pressed={theme === o.theme}
                    onClick={() => pickTheme(o.theme)}
                  >
                    <Icon name={o.icon} />
                  </button>
                ))}
              </div>
            </div>
          </div>
          <section className="form" aria-label="Model, KV cache and theme">
            <div className="field">
              <label className="field-label" htmlFor="model">Model</label>
              {/* The model and what acts on it: its config.json, and adding another. */}
              <div className="model-row">
                <div className="field-input">
                  <select
                    id="model"
                    value={model}
                    onChange={(e) => {
                      switchModel(e.target.value)
                      e.currentTarget.blur()
                    }}
                    onKeyDown={(e) => {
                      if (e.code === 'Space') e.currentTarget.blur()
                    }}
                  >
                    {models.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
                  </select>
                </div>
                <button
                  type="button"
                  className="button-secondary button-icon-only model-button"
                  aria-label="config.json"
                  aria-haspopup="dialog"
                  aria-keyshortcuts="c"
                  data-tip="Show this model's config.json (c)"
                  onClick={() => setConfigOpen(true)}
                >
                  <Icon name="config" />
                </button>
                <button
                  type="button"
                  className="button-secondary button-icon-only model-button"
                  aria-label="Add model from Hugging Face"
                  data-tip="Add model from Hugging Face"
                  aria-expanded={addOpen}
                  aria-controls="add-model"
                  onClick={() => setAddOpen((o) => !o)}
                >
                  <Icon name="add" />
                </button>
                <button
                  type="button"
                  className="button-secondary button-icon-only model-button"
                  aria-label="Compare models"
                  aria-haspopup="dialog"
                  aria-keyshortcuts="m"
                  data-tip="Compare models on one scale (m)"
                  onClick={() => setCompareOpen(true)}
                >
                  <Icon name="compare" />
                </button>
              </div>
            </div>
            {addOpen && <AddModelForm models={models} onAdd={addModel} onClose={() => setAddOpen(false)} />}
            <KvFields
              kv={kv} max={config.max_position_embeddings}
              onCtx={setCtx} onSeqs={setSeqs}
              onDtype={(d) => setKvDtype(d === defaultKvDtype(config) ? null : d)}
            />
            <div className="field">
              <label className="field-label" htmlFor="palette">Theme (↑ ↓)</label>
              <div className="field-input">
                <select
                  id="palette"
                  aria-keyshortcuts="ArrowUp ArrowDown"
                  value={palette}
                  onChange={(e) => {
                    pickPalette(e.target.value)
                    e.currentTarget.blur()
                  }}
                  onKeyDown={(e) => {
                    if (e.code === 'Space') e.currentTarget.blur()
                  }}
                >
                  {PALETTE_GROUPS.map((g) => (
                    <optgroup key={g} label={g}>
                      {PALETTES.filter((p) => p.group === g).map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
                    </optgroup>
                  ))}
                </select>
              </div>
            </div>
          </section>
          {tour
            ? (
                <TourPanel
                  config={config} name={name} groups={layout.groups} flow={flow}
                  onNext={tourNext} onBack={tourBack} onJump={tourJump} atEnd={atEnd} onClose={() => setTour(false)}
                />
              )
            : (
                <>
                  <button type="button" className="button-secondary tour-button" aria-keyshortcuts="t" onClick={startTour}>Take the tour (t)</button>
                  <LayerDetail config={config} selected={selected} flowStep={flow.step} routes={routes} />
                </>
              )}
        </div>
        {/* One control that never unmounts, so focus and position survive the toggle; it rides the sidebar's top-right edge and stays in the 44 px rail when collapsed. */}
        <button
          type="button"
          className="sidebar-toggle"
          onClick={() => setSidebarCollapsed((c) => !c)}
          data-tip={`${sidebarCollapsed ? 'Show' : 'Hide'} controls ([)`}
          aria-label="Controls"
          aria-expanded={!sidebarCollapsed}
          aria-controls="sidebar-panel"
          aria-keyshortcuts="["
        >
          <Icon name="collapse" />
        </button>
      </aside>
      <HoverTip root={sidebarEl} />

      <main className="main">
        <div className="view">
          <NetworkView
            config={config} layout={layout} modelName={name} repo={entry.repo} routes={routes} selected={selected} flow={flow} front={front}
            onSelect={inspect} onPlay={play} onPlace={place} onPlaying={setPlaying}
            transport={
              <TokenFlowControls
                flow={flow} setFlow={setFlow} config={config} beatsOf={beatsOf} stageEnds={stageEnds} loop={loop} setLoop={setLoop}
                onSpace={tour ? tourNext : undefined}
              />
            }
            kv={kv}
          />
        </div>
      </main>
      {configOpen && <ConfigDialog model={entry} onClose={() => setConfigOpen(false)} />}
      {compareOpen && <CompareDialog models={models} current={model} onPick={switchModel} onClose={() => setCompareOpen(false)} />}
    </div>
  )
}
