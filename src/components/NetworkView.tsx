import { memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { createPortal, flushSync } from 'react-dom'
import type { GptOssConfig } from '../model/config'
import type { KvSetup } from '../model/kvcache'
import { groupKvCache, groupMemory, modelKvCache, modelMemory } from '../model/memory'
import { DTYPES, formatGiB, toggleHighlight, type DtypeHighlight } from '../model/params'
import {
  BRACKET_Y, CAP_FONT, CAP_PITCH, CY, flowSequence, GROUP_BG_BOTTOM, groupForStep, JUNCTION_R, LABEL_Y, memoryTape,
  OP_BADGE_GAP, SECTION_RULE_Y, SECTION_TITLE_Y, STEP_BADGE, stepBadgeW, SUBLABEL_Y, TAPE_TOP, targetOf, textWidth, TOKEN_GAP,
  type Branch, type BranchSection, type FlowItem, type Group, type MemoryTape, type NetworkLayout, type Part, type Slab, type Target, type Wire,
} from '../model/network'
import { BEAT_MS } from '../flow'
import type { LayerRoute } from '../model/routing'
import { dtypeTotals } from '../model/tensors'
import { exportPng, standaloneSvg } from '../exportImage'
import { Timeline } from './Timeline'
import { Icon } from './Icon'
import { LayerInspector } from './LayerInspector'
import { MemoryRect } from './MemoryLens'
import { MemoryRow } from './MemoryMap'
import { memoryColumns } from './memoryColumns'

/** Room on either side of the drawn group inside the cropped view. */
const VIEW_PAD = 8
/** The export's memory tape row label, left of its first bar, as the Network memory row heads its bar. */
const TAPE_HEAD = 'Layer'
/** Gap between the tape head and the bar, the memory rows' 12 px column gap. */
const TAPE_HEAD_GAP = 12
/** Room the export's tape head takes left of the first bar: the memory row head's column (7 ch of IBM Plex Mono 600
 * 15px, 0.6 em advance) plus the gap. */
const TAPE_HEAD_W = textWidth('Network', 15, 0.6) + TAPE_HEAD_GAP
/** Network mode's scroll to a newly selected group, however far it moves. */
const SCROLL_MS = 250

/** A group's bracket over [x0, x1] (its left tick up toward the label, its right tick down into the group) and the ▼ pointer at its middle, shared by every group. */
const bracketPath = (x0: number, x1: number) => `M${x0},${BRACKET_Y - 6} v6 H${x1} v6`
const pointerPoints = (mid: number) => `${mid - 6},${BRACKET_Y} ${mid + 6},${BRACKET_Y} ${mid},${BRACKET_Y + 7}`
/** Half the ⊕'s plus: its arms stop short of the ring, so the sign sits inside with a clear gap. */
const JUNCTION_PLUS = JUNCTION_R - 4

/** Architecture diagram mode: the whole network in a scrolling strip, or only the current layer. */
export type DiagramMode = 'network' | 'layer'

interface Props {
  config: GptOssConfig
  /** The diagram, laid out once in App, whose flow timing reads the same groups. */
  layout: NetworkLayout
  modelName: string
  /** Hugging Face repo id, for the Layer Inspector's tokenizer and embedding fetches. */
  repo: string
  routes: LayerRoute[]
  /** The selected layer or end; the diagram scrolls to it. */
  selected: Target
  flowStep: number | null
  onSelect: (target: Target) => void
  /** Where the timeline renders (under the play controls in the sidebar); none until that element mounts. */
  timelineSlot: HTMLElement | null
  mode: DiagramMode
  /** How the KV cache is sized (context, dtype, sequences), on the memory map and tape. */
  kv: KvSetup
}

/**
 * One tensor, every axis an edge: T across, the last axis up. Token ids are a run of separate cells, a sequence; a [T, n, m]
 * tensor is its deck of flat [T, m] slices receding right and up, drawn back to front, with three dots where elided
 * slices would be. Filled in the colour of `dtype`, its part's type as the dtype chips show it.
 */
function SlabBox({ s, dtype }: { s: Slab; dtype: Part['dtype'] }) {
  const { x, w, h } = s
  const fy = s.y - h / 2
  const n = s.tokens ?? 0
  const cw = n ? (w - (n - 1) * TOKEN_GAP) / n : 0
  if (cw >= 1) {
    return (
      <g className={`slab ${dtype}`}>
        {Array.from({ length: n }, (_, t) => (
          <rect key={t} className="face" x={x + t * (cw + TOKEN_GAP)} y={fy} width={cw} height={h} />
        ))}
      </g>
    )
  }
  const at = s.deck?.at ?? [0]
  // Elision dots on the top-right corners' diagonal, through the empty depth between the slice before the gap and the one after.
  const g = s.deck?.gap
  const dots = g === undefined ? [] : [0.25, 0.5, 0.75].map((f) => (at[g - 1] + f * (at[g] - at[g - 1])) / 2)
  return (
    <g className={`slab ${dtype}`}>
      {at.map((_, i) => {
        const o = at[at.length - 1 - i] / 2
        return <rect key={i} className="face" x={x + o} y={fy - o} width={w} height={h} />
      })}
      {dots.map((o, i) => <circle key={i} className="slab-elide" cx={x + w + o} cy={fy - o} r={0.6} />)}
    </g>
  )
}

/** A part faded under `highlight`: it stores weights in a struck-out dtype. Weightless ops (SwiGLU, sum, softmax, token ids) never are. */
const struck = (p: Part, highlight: DtypeHighlight) => p.dtype !== 'int64' && !highlight.has(p.dtype) && (p.weights?.[p.dtype] ?? 0) > 0

function PartView({ p, highlight }: { p: Part; highlight: DtypeHighlight }) {
  const capX = (p.x0 + p.x1) / 2
  return (
    <g className={`net-part${struck(p, highlight) ? ' out' : ''}`} data-stage={p.stage}>
      {p.slabs.map((s, i) => <SlabBox key={i} s={s} dtype={p.dtype} />)}
      {p.op && <>
        <StepBadge {...partBadge(p)} />
        <text className="net-op" x={p.opX - p.opW / 2 + stepBadgeW(p.stage) + OP_BADGE_GAP} y={p.opY}>{p.op}</text>
      </>}
      {p.slabs.map((s, i) => s.name && (
        <text key={`n${i}`} className="net-tensor" x={s.x + (s.w + s.d / 2) / 2} y={p.nameY} textAnchor="middle">{s.name}</text>
      ))}
      {p.captions.map((line, i) => (
        <text key={i} className="net-cap" x={capX} y={p.captionY + i * CAP_PITCH} textAnchor="middle">
          {line.split(' ').map((word, j) => (
            <tspan key={j} className={(DTYPES as readonly string[]).includes(word) ? `dtype ${word}` : undefined}>{j > 0 ? ` ${word}` : word}</tspan>
          ))}
        </text>
      ))}
    </g>
  )
}

/** Where a step number sits: before a part's op label, or under a branch's ⊕. */
type BadgeAt = { x: number; y: number; n: number }
const partBadge = (p: Part): BadgeAt => ({ x: p.opX - p.opW / 2, y: p.opY - 10.5, n: p.stage })
const joinBadge = (b: Branch): BadgeAt => ({ x: b.joinX - stepBadgeW(b.joinStage) / 2, y: CY + JUNCTION_R + 4, n: b.joinStage })

/** An inspector step number in a 2 px-cornered box, square for one digit. */
function StepBadge({ x, y, n }: BadgeAt) {
  const w = stepBadgeW(n)
  return (
    <g className="net-step">
      <rect x={x} y={y} width={w} height={STEP_BADGE} rx={2} />
      <text x={x + w / 2} y={y + STEP_BADGE / 2}>{n}</text>
    </g>
  )
}

/** The step number of the latest lit beat that has one: a part with an op label, or a ⊕. Arrows and taps keep the one before. */
function nowBadge(g: Group, lit: FlowItem[]): BadgeAt | undefined {
  for (let i = lit.length - 1; i >= 0; i--) {
    const it = lit[i]
    if (it.kind === 'part') {
      if (it.part.op) return partBadge(it.part)
      continue
    }
    const j = it.wires.find((w) => w.kind === 'junction')
    const b = j && g.branches.find((x) => x.joinX === j.x)
    if (b) return joinBadge(b)
  }
  return undefined
}

/** A branch's main run: a hairline spanning its ops and, where it fits, its title above. */
function SectionView({ s }: { s: BranchSection }) {
  return (
    <g className="net-section">
      <line className="net-section-rule" x1={s.x0} x2={s.x1} y1={SECTION_RULE_Y} y2={SECTION_RULE_Y} />
      {s.title && <text className="net-section-title" x={s.x0} y={SECTION_TITLE_Y}>{s.title}</text>}
    </g>
  )
}

/** One wire of a group, drawn by kind. */
function WireView({ w }: { w: Wire }) {
  switch (w.kind) {
    case 'stream':
      return <line className="net-group-stream" x1={w.x1} y1={CY} x2={w.x2} y2={CY} />
    case 'tap':
      return <circle className="net-tap" cx={w.x} cy={CY} r={3} />
    case 'arrow':
      return <polyline className="net-wire" fill="none" markerEnd="url(#net-arrow)" points={w.points.map((p) => p.join(',')).join(' ')} />
    case 'junction':
      return (
        <g className="junction">
          <circle cx={w.x} cy={CY} r={JUNCTION_R} />
          <path d={`M${w.x - JUNCTION_PLUS},${CY} h${2 * JUNCTION_PLUS} M${w.x},${CY - JUNCTION_PLUS} v${2 * JUNCTION_PLUS}`} />
        </g>
      )
  }
}

/** Every wire of a group: its stretch of the residual stream, the arrows between parts, and each branch's tap, arrows and ⊕. The stream goes underneath, so the taps and ⊕ sit on it whatever order they light in. */
function GroupWires({ wires }: { wires: Wire[] }) {
  return [...wires.filter((w) => w.kind === 'stream'), ...wires.filter((w) => w.kind !== 'stream')].map((w, i) => <WireView key={i} w={w} />)
}

const wiresOf = (items: FlowItem[]) => items.flatMap((it) => (it.kind === 'wires' ? it.wires : []))

/**
 * The token's path through the current block, one beat every `BEAT_MS`: a part outlined in --now, then the arrow on
 * from it, then the next part, each arrow and ⊕ whole; lit beats stay lit. The step number of the op the token is at
 * turns --now and moves on with it. `filled` shows every beat and no current step (image export).
 */
function FlowWires({ g, items, filled }: { g: Group; items: FlowItem[]; filled: boolean }) {
  const beats = useBeats(items.length)
  const lit = items.slice(0, filled ? items.length : beats)
  const badge = filled ? undefined : nowBadge(g, lit)
  return (
    <g className="net-flow">
      <GroupWires wires={wiresOf(lit)} />
      {lit.map((it, i) => it.kind === 'part' && it.part.slabs.map((s, j) => <SlabBox key={`${i}-${j}`} s={s} dtype={it.part.dtype} />))}
      {badge && <StepBadge {...badge} />}
    </g>
  )
}

/** How many of `n` beats have lit since mount: the first at once, one more every `BEAT_MS`, up to `n`. */
function useBeats(n: number): number {
  const [lit, setLit] = useState(1)
  useEffect(() => {
    if (lit >= n) return
    const id = setTimeout(() => setLit(lit + 1), BEAT_MS)
    return () => clearTimeout(id)
  }, [lit, n])
  return lit
}

/** Memoized: a flow step or selection change re-renders only the groups whose flags flip. */
const GroupView = memo(function GroupView({ g, current, selected, filled, onSelect, onStage, highlight }: {
  g: Group
  current: boolean
  selected: boolean
  /** Draw the token's path finished regardless of the flow step (image export). */
  filled: boolean
  onSelect: (target: Target) => void
  /** A click on the diagram names the inspector step it hit (an op or a section badge), or null elsewhere in the group. */
  onStage: (target: Target, stage: number | null) => void
  highlight: DtypeHighlight
}) {
  const target = targetOf(g)
  const items = useMemo(() => flowSequence(g), [g])
  // Enter selects; Space is the play/pause key everywhere in the main window (TokenFlowControls).
  const onKeyDown = (e: KeyboardEvent<SVGGElement>) => {
    if (e.key !== 'Enter') return
    e.preventDefault()
    onSelect(target)
    onStage(target, null)
  }
  const mid = (g.x0 + g.x1) / 2
  return (
    <g
      className={`net-group ${g.kind}${current ? ' now' : ''}${selected ? ' selected' : ''} clickable`}
      role="button"
      tabIndex={0}
      aria-label={`${g.label}${g.sublabel ? ` (${g.sublabel})` : ''}: select ${typeof target === 'number' ? `layer ${target}` : g.label}`}
      aria-pressed={selected}
      onClick={(e) => {
        const s = (e.target as Element).closest('[data-stage]')
        onSelect(target)
        onStage(target, s ? Number(s.getAttribute('data-stage')) : null)
      }}
      onKeyDown={onKeyDown}
    >
      <rect className="net-bg" x={g.x0 - 4} y={2} width={g.x1 - g.x0 + 8} height={GROUP_BG_BOTTOM - 2} rx={2} />
      <GroupWires wires={wiresOf(items)} />
      {[...g.parts, ...g.branches.flatMap((b) => b.parts)].map((p, i) => <PartView key={i} p={p} highlight={highlight} />)}
      {g.branches.map((b, i) => (
        <g key={i}>
          <SectionView s={b.section} />
          <g data-stage={b.joinStage}>
            <StepBadge {...joinBadge(b)} />
          </g>
        </g>
      ))}
      {/* Over the parts, so the token's outlines sit on their faces; its wires never cross a part. */}
      {current && <FlowWires g={g} items={items} filled={filled} />}
      <path className="net-bracket" fill="none" d={bracketPath(g.x0, g.x1)} />
      <polygon className="net-pointer" points={pointerPoints(mid)} />
      <text className="net-label" x={mid} y={LABEL_Y} textAnchor="middle">{g.label}</text>
      {g.sublabel && (
        <text className={`net-sublabel${g.attention === 'sliding' ? ' sliding' : ''}`} x={mid} y={SUBLABEL_Y} textAnchor="middle">{g.sublabel}</text>
      )}
    </g>
  )
})

/** Horizontal room a tape size label keeps clear of its bar's ends. */
const TAPE_TEXT_PAD = 8

/**
 * The PNG export's memory tape: one bar per group under it, its weights by purpose and its kept size on it where the
 * text fits; a block's KV cache after its weights as its own segment (runtime state, never struck out by a dtype). The
 * live view shows the selected group's memory in the fixed Layer row instead.
 */
function MemoryTapeView({ tape, highlight }: { tape: MemoryTape; highlight: DtypeHighlight }) {
  const { barY0, barY1, bars } = tape
  return (
    <g className="net-tape" aria-label="Layer memory per group: weights by purpose, then each block's KV cache">
      {bars.map((bar) => {
        // The group's weights in the kept types, where the figure fits.
        const kept = bar.segments.reduce((s, x) => (highlight.has(x.dtype) ? s + x.bytes : s), 0)
        const size = formatGiB(kept)
        const text = textWidth(size, ...CAP_FONT) <= bar.x1 - bar.x0 - 2 * TAPE_TEXT_PAD ? size : undefined
        const mid = (bar.x0 + bar.x1) / 2
        // The segment under the text's centre sets its colour: light on dark segments, dark on light ones, ink over an empty outline.
        const under = bar.segments.find((s) => s.x1 >= mid) ?? bar.segments[bar.segments.length - 1]
        const kv = bar.kv
        const kvText = kv && [`KV ${formatGiB(kv.bytes)}`, 'KV'].find((t) => textWidth(t, ...CAP_FONT) <= kv.x1 - kv.x0 - 2 * TAPE_TEXT_PAD)
        return (
          <g key={bar.groupId}>
            {bar.segments.map((s, i) => (
              <MemoryRect key={s.part} seg={s} x0={s.x0} x1={s.x1} y={barY0} h={barY1 - barY0} gapL={i > 0} gapR={i < bar.segments.length - 1} out={!highlight.has(s.dtype)} />
            ))}
            {text && (
              <text className={`net-tape-size ${under.kind}${under.alt ? ' alt' : ''}${under.idle ? ' idle' : ''}${highlight.has(under.dtype) ? '' : ' out'}`} x={mid} y={(barY0 + barY1) / 2}>{text}</text>
            )}
            {kv && (
              <g>
                <rect className={`net-mem ${kv.kind}`} x={kv.x0} y={barY0} width={kv.x1 - kv.x0} height={barY1 - barY0} />
                {kvText && <text className={`net-tape-size ${kv.kind}`} x={(kv.x0 + kv.x1) / 2} y={(barY0 + barY1) / 2}>{kvText}</text>}
              </g>
            )}
          </g>
        )
      })}
      <text className="net-tape-head" x={bars[0].x0 - TAPE_HEAD_W} y={(barY0 + barY1) / 2}>{TAPE_HEAD}</text>
    </g>
  )
}

export function NetworkView({ config: c, layout, modelName, repo, routes, selected, flowStep, onSelect, timelineSlot, mode, kv }: Props) {
  const L = c.num_hidden_layers
  const tape = useMemo(() => memoryTape(c, layout.groups, kv), [c, layout, kv])
  const totals = useMemo(() => dtypeTotals(c), [c])
  const modelSegs = useMemo(() => modelMemory(c), [c])
  const modelCache = useMemo(() => modelKvCache(c, kv), [c, kv])
  const modelBytes = modelSegs.reduce((s, x) => s + x.bytes, 0)
  // Highlighted dtypes, every one to start; read through the model's own types, since the state survives a model switch.
  const [highlight, setHighlight] = useState<DtypeHighlight>(() => new Set(DTYPES))
  const all = useMemo(() => totals.map((t) => t.dtype), [totals])
  const marked = useMemo<DtypeHighlight>(() => new Set(all.filter((d) => highlight.has(d))), [highlight, all])
  const now = flowStep === null ? undefined : groupForStep(layout.groups, flowStep, L)
  const scroller = useRef<HTMLDivElement>(null)
  const diagram = useRef<SVGSVGElement>(null)
  const [filled, setFilled] = useState(false)
  /** The inspector step last clicked on the diagram, for the block it was clicked in: its card is scrolled into view. */
  const [linked, setLinked] = useState<{ target: Target; stage: number } | null>(null)
  const linkStage = useCallback((target: Target, stage: number | null) => setLinked(stage === null ? null : { target, stage }), [])
  useEffect(() => {
    if (!linked || linked.target !== selected) return
    document.getElementById(`stage-${linked.stage}`)?.scrollIntoView({ block: 'nearest', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' })
  }, [linked, selected])
  const [exportAll, setExportAll] = useState(false)
  // The export shows the whole model with every block finished (mask filled, routed experts lit), whatever the token is
  // doing: render that synchronously, snapshot the DOM, then go back to the live state.
  const downloadPng = () => {
    flushSync(() => {
      setFilled(true)
      setExportAll(true)
    })
    const image = standaloneSvg(diagram.current!)
    setFilled(false)
    setExportAll(false)
    void exportPng(image, `${modelName}-architecture`)
  }

  // Network mode and the PNG export draw every group; Layer mode only the selected one (it also follows the token),
  // cropped to it. Always 1:1. The live view stops above the tape, whose place the fixed Layer row under it takes; the
  // export draws every group's tape bar, its head TAPE_HEAD_W before the first bar.
  const focus = layout.groups.find((g) => (typeof selected === 'number' ? g.layers.includes(selected) : g.kind === selected))!
  const whole = exportAll || mode === 'network'
  const shown = whole ? layout.groups : [focus]
  const exportX0 = tape.bars[0].x0 - TAPE_HEAD_W
  const liveX0 = layout.groups[0].x0 - VIEW_PAD
  const view = exportAll ? { x: exportX0, w: layout.width - exportX0, h: layout.height }
    : mode === 'network' ? { x: liveX0, w: layout.width - liveX0, h: TAPE_TOP }
      : { x: focus.x0 - VIEW_PAD, w: focus.x1 - focus.x0 + 2 * VIEW_PAD, h: TAPE_TOP }
  // The Layer row: the selected group's weights by purpose, kept as the export's tape bar counts them, and a block's KV cache.
  const block = focus.kind === 'block' ? focus.layers[0] : undefined
  const focusSegs = useMemo(() => groupMemory(c, block ?? (focus.kind as 'embed' | 'head')), [c, block, focus.kind])
  const focusCache = useMemo(() => (block === undefined ? undefined : groupKvCache(c, block, kv)), [c, block, kv])

  const prevView = useRef<{ layout: typeof layout; mode: DiagramMode } | null>(null)
  const scrollAnim = useRef(0)
  // Layer mode: a new group starts at its left edge. Network mode: centre the selected group (which also follows the
  // token); a new model, a mode switch or reduced motion jumps there, otherwise a fixed-duration ease (native smooth
  // scroll stretches with distance, so the wrap from lm_head back to the embedding crawled).
  useLayoutEffect(() => {
    const el = scroller.current
    if (!el) return
    const prev = prevView.current
    prevView.current = { layout, mode }
    if (mode === 'layer') {
      el.scrollLeft = 0
      return
    }
    const g = layout.groups.find((x) => x.id === focus.id)!
    const maxScroll = Math.max(0, el.scrollWidth - el.clientWidth)
    const target = Math.max(0, Math.min(maxScroll, (g.x0 + g.x1) / 2 - liveX0 - el.clientWidth / 2))
    if (!prev || prev.layout !== layout || prev.mode !== mode || matchMedia('(prefers-reduced-motion: reduce)').matches) {
      el.scrollLeft = target
      return
    }
    const from = el.scrollLeft
    const t0 = performance.now()
    const tick = (t: number) => {
      const k = Math.min(1, (t - t0) / SCROLL_MS)
      el.scrollLeft = from + (target - from) * (1 - (1 - k) ** 3)
      if (k < 1) scrollAnim.current = requestAnimationFrame(tick)
    }
    scrollAnim.current = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(scrollAnim.current)
  }, [focus.id, layout, mode, liveX0])

  return (
    <section className="panel network" aria-label="Architecture" style={memoryColumns(modelBytes, modelCache.bytes)}>
      <div className="table-head">
        <h2 className="section-title">Architecture <span className="section-count">{L} blocks</span></h2>
        <div className="table-head-actions">
          <div className="dtype-legend" role="group" aria-label="Weights by storage type: click a type to strike it out of the diagram and memory, again to bring it back">
            {totals.map((t) => (
              <button
                key={t.dtype}
                type="button"
                className={`button-secondary dtype-chip ${t.dtype}`}
                aria-pressed={marked.has(t.dtype)}
                onClick={() => setHighlight(toggleHighlight(marked, t.dtype))}
              >
                <span className={`dtype-swatch ${t.dtype}`} aria-hidden="true" />
                {t.dtype}
              </button>
            ))}
          </div>
          <button type="button" className="button-secondary export-button" title="Download the diagram as PNG" onClick={downloadPng}>
            <Icon name="download" />Export
          </button>
        </div>
      </div>
      <MemoryRow
        head="Network" label="Network" segs={modelSegs} cache={modelCache} checkpoint={modelBytes} highlight={marked}
        kept={totals.reduce((s, t) => (marked.has(t.dtype) ? s + t.bytes : s), 0)}
      />
      <div className="diagram-scroll" ref={scroller}>
        <svg ref={diagram} viewBox={`${view.x} 0 ${view.w} ${view.h}`} className="net-svg" role="group" style={{ width: view.w, height: view.h }}
          aria-label={`${modelName}: input embedding, ${L} decoder blocks (attention + MoE each), final norm, output and softmax`}>
          <defs>
            <marker id="net-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" markerUnits="userSpaceOnUse" orient="auto-start-reverse">
              <path d="M0,0 L10,5 L0,10 z" className="net-arrowhead" />
            </marker>
            <marker id="net-arrow-stream" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="9" markerHeight="9" markerUnits="userSpaceOnUse" orient="auto-start-reverse">
              <path d="M0,0 L10,5 L0,10 z" className="net-arrowhead-stream" />
            </marker>
          </defs>
          <line className="net-stream" x1={layout.stream[0]} y1={CY} x2={layout.stream[1]} y2={CY} markerEnd="url(#net-arrow-stream)" />
          {shown.map((g) => {
            const isSelected = typeof selected === 'number' ? g.layers.includes(selected) : g.kind === selected
            return (
              <GroupView
                key={g.id}
                g={g}
                current={now === g}
                selected={isSelected}
                filled={filled}
                onSelect={onSelect}
                onStage={linkStage}
                highlight={marked}
              />
            )
          })}
          {exportAll && <MemoryTapeView tape={tape} highlight={marked} />}
        </svg>
      </div>
      <MemoryRow
        head="Layer" label={focus.label} segs={focusSegs} cache={focusCache} checkpoint={modelBytes} highlight={marked}
        kept={focusSegs.reduce((s, x) => (marked.has(x.dtype) ? s + x.bytes : s), 0)}
      />
      {timelineSlot && createPortal(
        <Timeline groups={layout.groups} selected={selected} flowStep={flowStep} onSelect={onSelect} />,
        timelineSlot,
      )}
      <div className="network-layer-inspector">
        <LayerInspector
          config={c}
          repo={repo}
          selected={selected}
          route={routes[typeof selected === 'number' ? selected : 0]}
          kvDtype={kv.dtype}
        />
      </div>
    </section>
  )
}
