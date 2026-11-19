import { useCallback, useEffect, useMemo, useState } from 'react'
import { AddModelForm } from './components/AddModel'
import { ConfigDialog } from './components/ConfigDialog'
import { KvFields } from './components/KvFields'
import { Icon } from './components/Icon'
import { HoverTip } from './components/HoverTip'
import { LayerDetail } from './components/LayerStack'
import { Logo } from './components/Logo'
import { NetworkView, type DiagramMode } from './components/NetworkView'
import { TokenFlowControls } from './components/TokenFlowControls'
import { advanceFlow, seekFlow, stepMs, type FlowState } from './flow'
import { BUILTIN_MODELS, DEFAULT_MODEL, findModel, type ModelEntry } from './model/config'
import { contextStops, defaultKvDtype, KV_DTYPES, SEQ_STOPS, type KvDtype, type KvSetup } from './model/kvcache'
import { loadCustomModels, saveCustomModels } from './model/hub'
import { headerFacts } from './model/facts'
import { flowSequence, groupForStep, isEnd, networkLayout, TOKENS, type End, type Target } from './model/network'
import { paramBreakdown } from './model/params'
import { simulateRouting } from './model/routing'
import { applyTheme, initialTheme, saveTheme, type Theme } from './theme'

interface HashState {
  /** `ModelEntry.id` of a listed model. */
  model: string
  /** config.json dialog open (`view=config`). */
  config: boolean
  layer: number
  /** Selected end of the network; `layer` keeps the last decoder layer. */
  end: End | null
  /** Architecture diagram mode (`mode=layer`); Network when missing or invalid. */
  mode: DiagramMode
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
    mode: p.get('mode') === 'layer' ? 'layer' : 'network',
    ctx: ctx < entry.config.max_position_embeddings && contextStops(entry.config.max_position_embeddings).includes(ctx) ? ctx : null,
    kvDtype: kvParam !== defaultKvDtype(entry.config) ? kvParam : null,
    seqs: SEQ_STOPS.includes(seqsParam) ? seqsParam : 1,
  }
}

const hashOf = (s: HashState) =>
  `#model=${s.model}${s.config ? '&view=config' : ''}&layer=${s.end ?? s.layer}${s.mode === 'layer' ? '&mode=layer' : ''}${s.ctx !== null ? `&ctx=${s.ctx}` : ''}${s.kvDtype !== null ? `&kv=${s.kvDtype}` : ''}${s.seqs !== 1 ? `&seqs=${s.seqs}` : ''}`

/** Simulated routing is seeded so every load, link and screenshot shows the same experts. */
const ROUTING_SEED = 42

/** The Controls header's theme toggles, in display order; exactly one is pressed. */
const THEME_OPTIONS = [
  { theme: 'light', label: 'Light theme', icon: 'sun' },
  { theme: 'dark', label: 'Dark theme', icon: 'moon' },
] as const

/** The Controls header's diagram-mode toggles, in display order. */
const MODE_OPTIONS = [
  { mode: 'network', label: 'Network view', icon: 'network' },
  { mode: 'layer', label: 'Layer view', icon: 'layer' },
] as const

export default function App() {
  const [models, setModels] = useState<readonly ModelEntry[]>(() => [...BUILTIN_MODELS, ...loadCustomModels()])
  const [initial] = useState(() => parseHash(models))
  const [model, setModel] = useState(initial.model)
  const [configOpen, setConfigOpen] = useState(initial.config)
  const [selectedLayer, setSelectedLayer] = useState(initial.layer)
  const [selectedEnd, setSelectedEnd] = useState(initial.end)
  const selected: Target = selectedEnd ?? selectedLayer
  const [mode, setMode] = useState(initial.mode)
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
  const select = useCallback((t: Target) => {
    if (typeof t === 'number') {
      setSelectedLayer(t)
      setSelectedEnd(null)
    } else {
      setSelectedEnd(t)
    }
  }, [])
  const [flow, setFlow] = useState<FlowState>({ playing: false, step: null })
  /** The sidebar element under the play controls that NetworkView portals its timeline into. */
  const [timelineSlot, setTimelineSlot] = useState<HTMLDivElement | null>(null)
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
  /** A click on a layer or end (diagram or timeline): select it, and make it where the token starts (or, playing, jump there). */
  const pick = useCallback((t: Target) => {
    select(t)
    setFlow((f) => seekFlow(f, t === 'embed' ? -1 : t === 'head' ? L : t))
  }, [select, L])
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

  // Each step lasts as long as its group's path takes to light, beat by beat, plus the hold before the next group.
  const nowGroup = flow.step === null ? undefined : groupForStep(layout.groups, flow.step, L)
  const nowMs = stepMs(nowGroup ? flowSequence(nowGroup).length : 0)
  useEffect(() => {
    if (!flow.playing) return
    const id = setTimeout(() => setFlow((f) => advanceFlow(f, L)), nowMs)
    return () => clearTimeout(id)
  }, [flow.playing, flow.step, nowMs, L])

  useEffect(() => {
    history.replaceState(null, '', hashOf({ model, config: configOpen, layer: selectedLayer, end: selectedEnd, mode, ctx, kvDtype, seqs }))
  }, [model, configOpen, selectedLayer, selectedEnd, mode, ctx, kvDtype, seqs])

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
      setMode(next.mode)
      setCtx(next.ctx)
      setKvDtype(next.kvDtype)
      setSeqs(next.seqs)
      history.replaceState(null, '', hashOf(next))
    }
    window.addEventListener('hashchange', onHashChange)
    return () => window.removeEventListener('hashchange', onHashChange)
  }, [models])

  // [ toggles the sidebar and c the config.json dialog, except while typing in a field.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.repeat || e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return
      if ((e.target as HTMLElement | null)?.closest('input, textarea, [contenteditable]')) return
      if (e.key === '[') {
        e.preventDefault()
        setSidebarCollapsed((c) => !c)
        return
      }
      if (e.key === 'c') {
        e.preventDefault()
        setConfigOpen((o) => !o)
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
    setFlow({ playing: false, step: null })
  }

  // Selection follows the token everywhere it goes: the embedding (step -1), each layer, lm_head (step L).
  const [prevStep, setPrevStep] = useState(flow.step)
  if (flow.step !== prevStep) {
    setPrevStep(flow.step)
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
              <div className="mode-switch" role="group" aria-label="Diagram mode">
                {MODE_OPTIONS.map((o) => (
                  <button key={o.mode} type="button" className="mode-option" aria-label={o.label} data-tip={o.label}
                    aria-pressed={mode === o.mode} onClick={() => setMode(o.mode)}>
                    <Icon name={o.icon} />
                  </button>
                ))}
              </div>
              <div className="theme-switch" role="group" aria-label="Theme">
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
          <section className="form" aria-label="Model and token flow">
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
                      if (e.code === 'Space' || e.key === 'Enter') e.currentTarget.blur()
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
              </div>
            </div>
            {addOpen && <AddModelForm models={models} onAdd={addModel} onClose={() => setAddOpen(false)} />}
            <KvFields
              kv={kv} max={config.max_position_embeddings}
              onCtx={setCtx} onSeqs={setSeqs}
              onDtype={(d) => setKvDtype(d === defaultKvDtype(config) ? null : d)}
            />
            <div className="form-actions">
              <TokenFlowControls flow={flow} setFlow={setFlow} config={config} />
            </div>
            <div ref={setTimelineSlot} />
          </section>
          <LayerDetail config={config} selected={selected} flowStep={flow.step} routes={routes} />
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
            config={config} layout={layout} modelName={name} repo={entry.repo} routes={routes} selected={selected} flowStep={flow.step} onSelect={pick} timelineSlot={timelineSlot}
            mode={mode} kv={kv}
          />
        </div>
      </main>
      {configOpen && <ConfigDialog model={entry} onClose={() => setConfigOpen(false)} />}
    </div>
  )
}
