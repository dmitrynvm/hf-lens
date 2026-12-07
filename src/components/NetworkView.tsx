import { memo, useCallback, useDeferredValue, useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from 'react'
import { flushSync } from 'react-dom'
import type { GptOssConfig } from '../model/config'
import type { KvSetup } from '../model/kvcache'
import { groupKvCache, groupMemory, modelKvCache, modelMemory } from '../model/memory'
import { DTYPES, formatGiB, toggleHighlight, type DtypeHighlight } from '../model/params'
import {
  BAND_H, BAND_Y, beatOfStage, CAP_FONT, CAP_PITCH, CY, flowSequence, GROUP_BG_BOTTOM, groupForStep, JUNCTION_R, LABEL_Y, memoryTape,
  OP_BADGE_GAP, SECTION_RULE_Y, SECTION_TITLE_Y, STEP_BADGE, stepBadgeW, stepMarkOf, SUBLABEL_Y, TAPE_TOP, targetOf, textWidth, TOKEN_GAP,
  type Branch, type BranchSection, type FlowItem, type Group, type MemoryTape, type NetworkLayout, type Part, type Slab, type StepMark, type Target, type Wire,
} from '../model/network'
import type { LayerRoute } from '../model/routing'
import { endStages, layerStages, type LayerStage } from '../model/stages'
import { dtypeTotals } from '../model/tensors'
import { stageMs } from '../model/timing'
import { exportPng, standaloneSvg } from '../exportImage'
import { commandAria, commandTip, isCommand } from '../keys'
import type { FlowState, Front } from '../flow'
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
/** Room the export's tape head takes left of the first bar: `Network` in IBM Plex Mono 600 15px (0.6 em advance), plus the gap. */
const TAPE_HEAD_W = textWidth('Network', 15, 0.6) + TAPE_HEAD_GAP
/** The diagram's scroll eases toward its target, the gap shrinking by e every CAMERA_TAU ms however far it is: a long
 * jump (lm_head back to the embedding) is as quick as a short one, and a target moved mid-way bends the motion
 * without stopping it. */
const CAMERA_TAU = 120
/** While the token moves, its front is kept between these fractions of the visible width: the diagram scrolls only
 * when it leaves them, and playing, past the right one the canvas runs with the front. */
const FOLLOW_BAND = [0.2, 0.6] as const

/** Half the ⊕'s plus: its arms stop short of the ring, so the sign sits inside with a clear gap. */
const JUNCTION_PLUS = JUNCTION_R - 4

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
  /** The token's playback position; the diagram draws its beat, the timeline its playhead and step lane. */
  flow: FlowState
  /** The token's front, moving every frame while playing: the lit path, the camera and the timeline's playhead follow it. */
  front: Front
  /** A click on a group, or a Cmd/Ctrl-click on one of its steps (a link to its card): select it, the token left where it is (paused). */
  onSelect: (target: Target) => void
  /** A plain click on a step: select its layer or end and play from that beat. */
  onPlay: (target: Target, beat: number) => void
  /** The timeline clicked or scrubbed: select its layer or end and put the token on that beat. */
  onPlace: (target: Target, beat: number) => void
  /** Pause / resume in place, around a timeline drag. */
  onPlaying: (playing: boolean) => void
  /** Playback buttons, after the panel's title. */
  transport: ReactNode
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
    <g className="net-step" data-step={n}>
      <rect x={x} y={y} width={w} height={STEP_BADGE} rx={2} />
      <text x={x + w / 2} y={y + STEP_BADGE / 2}>{n}</text>
    </g>
  )
}

/** Where a step mark's number sits. */
const badgeOf = (s: StepMark): BadgeAt => (s.kind === 'part' ? partBadge(s.part) : joinBadge(s.branch))

/** A branch's main run: a hairline spanning its ops and, where it fits, its title above. */
function SectionView({ s }: { s: BranchSection }) {
  return (
    <g className="net-section">
      <line className="net-section-rule" x1={s.x0} x2={s.x1} y1={SECTION_RULE_Y} y2={SECTION_RULE_Y} />
      {s.title && <text className="net-section-title" x={s.x0} y={SECTION_TITLE_Y}>{s.title}</text>}
    </g>
  )
}

/**
 * Scenes, as clips on a video timeline: each group's span, cut to cut, in its attention kind's colour, as the timeline's
 * block cells (Input and Output in bf16's), and a full-height hairline cut midway in the gap between every two
 * neighbouring groups. The selected group's in and out points are in --line. A group with no neighbour on a side
 * (Input, Output) ends there 4 px outside its edge, where its hit area ends.
 */
function Scenes({ groups, selected }: { groups: Group[]; selected: Group }) {
  const cuts = groups.slice(1).map((g, i) => (groups[i].x1 + g.x0) / 2)
  // bounds[i] and bounds[i + 1] are groups[i]'s in and out points.
  const bounds = [groups[0].x0 - 4, ...cuts, groups[groups.length - 1].x1 + 4]
  const s = groups.indexOf(selected)
  const line = (x: number, key: string, cls: string) => <line key={key} className={cls} x1={x} x2={x} y1={2} y2={GROUP_BG_BOTTOM} />
  return (
    <g aria-hidden="true">
      {groups.map((g, i) => (
        <rect key={g.id} className={`net-scene ${g.attention ?? 'end'}`} x={bounds[i]} y={2} width={bounds[i + 1] - bounds[i]} height={GROUP_BG_BOTTOM - 2} />
      ))}
      {cuts.map((x, i) => line(x, `c${i}`, 'net-cut'))}
      {[bounds[s], bounds[s + 1]].map((x, i) => line(x, `s${i}`, 'net-cut selected'))}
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
        <g className="junction" data-stage={w.stage}>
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

/** The lit path's clip reaches this far left of its group (the first tap) and right of the front (half a --now stroke). */
const FLOW_CLIP_PAD = 4

/**
 * The token's path through the current block, lit up to its front in --now: the whole path drawn once and clipped at
 * the front's x, which `front` moves every frame without a render, so wires, parts and the stream's stretch under a
 * branch all light at the front's one speed. Every step number it has reached, the one it is at included, is checked
 * (filled --now) the beat it reaches it. `filled` shows the whole path and no steps checked (image export).
 */
function FlowWires({ g, items, beat, filled, front }: {
  g: Group
  items: FlowItem[]
  beat: number
  filled: boolean
  front: Front
}) {
  const edge = useRef<SVGRectElement>(null)
  useLayoutEffect(() => {
    if (filled) return
    const rect = edge.current!
    const reach = (x: number) => rect.setAttribute('width', String(Math.max(0, x - g.x0 + 2 * FLOW_CLIP_PAD)))
    reach(front.x)
    return front.subscribe(reach)
  }, [filled, front, g])
  /** The steps the begun beats complete, the token's own included. */
  const marks = filled ? [] : items.slice(0, Math.min(beat, items.length)).flatMap((it) => stepMarkOf(g, it) ?? [])
  // The path is drawn once per group; a beat changes only the step badges.
  const path = useMemo(() => (
    <>
      {/* One token, one current group: the clip's id is unique in the diagram. */}
      {!filled && (
        <clipPath id="net-flow-clip">
          <rect ref={edge} x={g.x0 - FLOW_CLIP_PAD} y={0} width={0} height={GROUP_BG_BOTTOM} />
        </clipPath>
      )}
      <g clipPath={filled ? undefined : 'url(#net-flow-clip)'}>
        <GroupWires wires={wiresOf(items)} />
        {items.map((it, i) => it.kind === 'part' && it.part.slabs.map((s, j) => <SlabBox key={`${i}-${j}`} s={s} dtype={it.part.dtype} />))}
      </g>
    </>
  ), [g, items, filled])
  return (
    <g className="net-flow">
      {path}
      {marks.map((s, i) => <StepBadge key={i} {...badgeOf(s)} />)}
    </g>
  )
}

/** An inspector step clicked on the diagram or released on in the timeline's lane. */
type Linked = { target: Target; stage: number }
/** A diagram click's scroll request: its step's card, or the inspector's start for a click on the group itself. Each click makes a new one, so clicking the same step again scrolls again. */
type Reveal = { target: Target; stage: number | null }
/** Input that hands the page's scroll back to the user from a reveal still settling. */
const HAND_BACK = ['wheel', 'touchstart', 'keydown'] as const
/** The inspector step the pointer rests on, on the diagram or its card. */
type Hover = { target: Target; stage: number }
/** A group's id (`Group.id`) for a target: `embed`, `L3`, `head`. */
const groupIdOf = (t: Target) => (typeof t === 'number' ? `L${t}` : t)

/**
 * The hover highlight as one generated rule set, so hovering re-renders neither the groups nor the inspector: a
 * spotlight, the hovered step's part, or its ⊕ and step badge, at full strength and every other part, ⊕, wire and token
 * outline of the diagram faded, its group shown at full strength even when not the selected one; and, when its group is
 * the inspected one, its card outlined.
 */
function HoverStyle({ hover, inspected }: { hover: Hover | null; inspected: Target }) {
  if (!hover) return null
  const g = JSON.stringify(groupIdOf(hover.target))
  const s = `.net-group[data-group=${g}] [data-stage="${hover.stage}"]`
  let css = '.net-svg .net-part, .net-svg .net-join, .net-svg .junction, .net-svg .net-wire, .net-svg .net-tap, .net-svg .net-section, .net-svg .net-flow { opacity: 0.3; }'
  css += ` ${s} { opacity: 1; } .net-svg.focus .net-group.clickable[data-group=${g}] { opacity: 1; }`
  if (hover.target === inspected) css += ` .layer-stage[data-stage="${hover.stage}"] { border-color: var(--line); }`
  return <style>{css}</style>
}

/**
 * The linked step's square edged in --line, 2 px, and its number in --line, as its card's; on the token's checked copy
 * the edge only (its number stays --now-ink on --now). Generated, so marking re-renders no group.
 */
function MarkStyle({ linked }: { linked: Linked | null }) {
  if (!linked) return null
  const g = `.net-group[data-group=${JSON.stringify(groupIdOf(linked.target))}]`
  const s = `.net-step[data-step="${linked.stage}"]`
  return <style>{`${g} ${s} rect { stroke: var(--line); stroke-width: 2; } ${g} :not(.net-flow) > ${s} text { fill: var(--line); }`}</style>
}

/** Memoized: a flow step or selection change re-renders only the groups whose flags flip. */
const GroupView = memo(function GroupView({ g, current, selected, filled, beat, front, onPick, onHover, highlight }: {
  g: Group
  current: boolean
  selected: boolean
  /** Draw the token's path finished regardless of the flow step (image export). */
  filled: boolean
  /** Beats of the token's path lit here; 0 when the token is elsewhere. */
  beat: number
  /** The token's front, lighting its path here. */
  front: Front
  /** A click on the group names the inspector step it hit (an op, a part or a section badge), or null elsewhere in the group; `link` when Cmd/Ctrl was held. */
  onPick: (g: Group, stage: number | null, link: boolean) => void
  /** The pointer reached an inspector step's part, badge or ⊕ (kept while it stays in the group), or left the group (null). */
  onHover: (h: Hover | null) => void
  highlight: DtypeHighlight
}) {
  const items = useMemo(() => flowSequence(g), [g])
  const target = targetOf(g)
  // Enter selects; Space is the play/pause key everywhere in the main window (TokenFlowControls).
  const onKeyDown = (e: KeyboardEvent<SVGGElement>) => {
    if (e.key !== 'Enter') return
    e.preventDefault()
    onPick(g, null, false)
  }
  const mid = (g.x0 + g.x1) / 2
  // The group's own drawing changes only with the group and the dtype highlight: kept as one element, a beat's
  // re-render (the token's step badges) skips diffing it.
  const drawing = useMemo(() => (
    <>
      <rect className="net-bg" x={g.x0 - 4} y={2} width={g.x1 - g.x0 + 8} height={GROUP_BG_BOTTOM - 2} rx={2} />
      <GroupWires wires={wiresOf(items)} />
      {[...g.parts, ...g.branches.flatMap((b) => b.parts)].map((p, i) => <PartView key={i} p={p} highlight={highlight} />)}
      {g.branches.map((b, i) => (
        <g key={i}>
          <SectionView s={b.section} />
          <g className="net-join" data-stage={b.joinStage}>
            <StepBadge {...joinBadge(b)} />
          </g>
        </g>
      ))}
    </>
  ), [g, items, highlight])
  return (
    <g
      className={`net-group ${g.kind}${current ? ' now' : ''}${selected ? ' selected' : ''} clickable`}
      data-group={g.id}
      role="button"
      tabIndex={0}
      aria-label={`${g.label}${g.sublabel ? ` (${g.sublabel})` : ''}: select ${typeof target === 'number' ? `layer ${target}` : g.label}`}
      aria-pressed={selected}
      onClick={(e) => {
        const s = (e.target as Element).closest('[data-stage]')
        onPick(g, s ? Number(s.getAttribute('data-stage')) : null, e.metaKey || e.ctrlKey)
      }}
      onPointerOver={(e) => {
        const s = (e.target as Element).closest('[data-stage]')
        if (s) onHover({ target, stage: Number(s.getAttribute('data-stage')) })
      }}
      onPointerLeave={() => onHover(null)}
      onKeyDown={onKeyDown}
    >
      {drawing}
      {/* Over the parts, so the token's outlines sit on their faces; its wires never cross a part. */}
      {current && <FlowWires g={g} items={items} beat={beat} filled={filled} front={front} />}
      <rect className={`net-band ${g.attention ?? 'end'}`} x={g.x0} y={BAND_Y} width={g.x1 - g.x0} height={BAND_H} rx={2} />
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

export function NetworkView({ config: c, layout, modelName, repo, routes, selected, flow, front, onSelect, onPlay, onPlace, onPlaying, transport, kv }: Props) {
  const { step: flowStep, beat } = flow
  const L = c.num_hidden_layers
  const tape = useMemo(() => memoryTape(c, layout.groups, kv), [c, layout, kv])
  const totals = useMemo(() => dtypeTotals(c), [c])
  /** A group's inspector steps, as its Layer Inspector cards show them. */
  const stagesOf = useCallback((t: Target) => (typeof t === 'number' ? layerStages(c, t) : endStages(c, t)), [c])
  /** A step's time in one decode step of the deployment's batch, as the lane's tip gives it. */
  const msOf = useCallback((t: Target, s: LayerStage) => stageMs(c, t, s, kv), [c, kv])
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
  /** The inspector step last clicked on the diagram or released on in the lane: its card and its diagram square are marked; cleared by a click on the group itself or once the selection moves. */
  const [linked, setLinked] = useState<Linked | null>(null)
  const [reveal, setReveal] = useState<Reveal | null>(null)
  const [hover, setHover] = useState<Hover | null>(null)
  /** Set the hover, keeping the same object when nothing changed, so moving within one part does not re-render. */
  const hoverOn = useCallback((h: Hover | null) => setHover((cur) => (JSON.stringify(cur) === JSON.stringify(h) ? cur : h)), [])
  /** The group a step click selected: the diagram stays where it is instead of scrolling to it. */
  const stay = useRef<string | null>(null)
  const pick = useCallback((g: Group, stage: number | null, link: boolean) => {
    const target = targetOf(g)
    if (stage !== null) stay.current = g.id
    if (stage !== null && !link) {
      // Play from the step: the token goes back to the beat before the one that lights it, so it lights as play passes.
      setLinked(null)
      onPlay(target, Math.max(1, beatOfStage(g, flowSequence(g), stage) - 1))
      return
    }
    setLinked(stage === null ? null : { target, stage })
    setReveal({ target, stage })
    onSelect(target)
  }, [onSelect, onPlay])
  /** A lane step released on: mark its card, as a click on the diagram's step does. */
  const onStep = useCallback((target: Target, stage: number) => setLinked({ target, stage }), [])
  const [prevSelected, setPrevSelected] = useState(selected)
  if (selected !== prevSelected) {
    setPrevSelected(selected)
    if (linked && linked.target !== selected) setLinked(null)
  }
  const [exportAll, setExportAll] = useState(false)
  // The export shows the whole model with every block finished (mask filled, routed experts lit), whatever the token is
  // doing: render that synchronously, snapshot the DOM, then go back to the live state.
  const downloadPng = () => {
    flushSync(() => {
      setFilled(true)
      setExportAll(true)
      setHover(null)
    })
    const image = standaloneSvg(diagram.current!)
    setFilled(false)
    setExportAll(false)
    void exportPng(image, `${modelName}-architecture`)
  }
  // Cmd/Ctrl+E exports from anywhere, in place of the browser's own use of it (search bar, find selection).
  const exportLatest = useRef(downloadPng)
  useLayoutEffect(() => void (exportLatest.current = downloadPng))
  useEffect(() => {
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (!isCommand(e, 'KeyE')) return
      e.preventDefault()
      if (!e.repeat) exportLatest.current()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  // Every group, 1:1. The live view stops above the tape, whose place the fixed Layer row under it takes; the export draws
  // every group's tape bar, its head TAPE_HEAD_W before the first bar.
  const focus = layout.groups.find((g) => (typeof selected === 'number' ? g.layers.includes(selected) : g.kind === selected))!
  const exportX0 = tape.bars[0].x0 - TAPE_HEAD_W
  const liveX0 = layout.groups[0].x0 - VIEW_PAD
  const view = exportAll ? { x: exportX0, w: layout.width - exportX0, h: layout.height } : { x: liveX0, w: layout.width - liveX0, h: TAPE_TOP }
  // The Layer row: the selected group's weights by purpose, kept as the export's tape bar counts them, and a block's KV cache.
  const block = focus.kind === 'block' ? focus.layers[0] : undefined
  const focusSegs = useMemo(() => groupMemory(c, block ?? (focus.kind as 'embed' | 'head')), [c, block, focus.kind])
  const focusCache = useMemo(() => (block === undefined ? undefined : groupKvCache(c, block, kv)), [c, block, kv])
  // The inspector's cards take far longer to render than a frame: they follow the selection in a background render, so
  // the diagram, the token and the scroll keep moving meanwhile.
  const inspected = useDeferredValue(selected)
  const hoverCard = useCallback((stage: number | null) => hoverOn(stage === null ? null : { target: inspected, stage }), [hoverOn, inspected])
  const inspector = useRef<HTMLDivElement>(null)
  /** The request last scrolled to: each is handled once, when the inspector shows its group. */
  const revealed = useRef<Reveal | null>(null)
  /** Stops the last reveal's settling. */
  const settling = useRef(() => {})
  useEffect(() => () => settling.current(), [])
  useEffect(() => {
    const box = inspector.current
    if (!box || !reveal || reveal === revealed.current || reveal.target !== inspected) return
    revealed.current = reveal
    settling.current()
    const el = reveal.stage === null ? box : box.querySelector(`.layer-stage[data-stage="${reveal.stage}"]`)
    if (!el) return
    el.scrollIntoView({ block: 'start', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' })
    // Cards the scroll passes lay out at their own height (content-visibility), moving the target, and not every browser
    // anchors the scroll: once it rests, put the target at the top again, until it stays. The user's own wheel, touch
    // or key takes the scroll back.
    let raf = 0
    let top = NaN
    let still = 0
    let fixes = 0
    const stop = () => {
      cancelAnimationFrame(raf)
      for (const t of HAND_BACK) removeEventListener(t, stop)
    }
    const settle = () => {
      const t = el.getBoundingClientRect().top
      still = t === top ? still + 1 : 0
      top = t
      if (still === 3) {
        el.scrollIntoView({ block: 'start', behavior: 'instant' })
        if (el.getBoundingClientRect().top === top || ++fixes === 5) return stop()
        still = 0
      }
      raf = requestAnimationFrame(settle)
    }
    for (const t of HAND_BACK) addEventListener(t, stop, { passive: true })
    raf = requestAnimationFrame(settle)
    settling.current = stop
  }, [reveal, inspected])

  /** The camera: where it is on the way (unrounded), where it eases to, the fraction of a pixel the svg is slid by, and the animation frame it runs on. */
  const cam = useRef({ at: 0, to: 0, raf: 0, frac: 0 })
  const halt = useCallback(() => {
    cancelAnimationFrame(cam.current.raf)
    cam.current.raf = 0
  }, [])
  /** Put the diagram at scroll position `pos` (clamped): the browser scrolls whole pixels only, so the svg slides the rest, and the canvas moves at any speed without stepping. */
  const place = useCallback((pos: number) => {
    const el = scroller.current
    const svg = diagram.current
    if (!el || !svg) return
    const p = Math.max(0, Math.min(el.scrollWidth - el.clientWidth, pos))
    const whole = Math.floor(p)
    el.scrollLeft = whole
    const frac = el.scrollLeft === whole ? p - whole : 0
    cam.current.frac = frac
    svg.style.transform = frac ? `translateX(${-frac}px)` : ''
  }, [])
  /** Ease the diagram's scroll to `to` (clamped, rounded), or jump there (`jump`, reduced motion). A glide under way turns to the new target. */
  const glide = useCallback((to: number, jump = false) => {
    const el = scroller.current
    if (!el) return
    const k = cam.current
    k.to = Math.round(Math.max(0, Math.min(el.scrollWidth - el.clientWidth, to)))
    if (jump || matchMedia('(prefers-reduced-motion: reduce)').matches) {
      halt()
      place(k.to)
      return
    }
    if (k.raf) return
    k.at = el.scrollLeft + k.frac
    let last = performance.now()
    const tick = (t: number) => {
      k.at += (k.to - k.at) * (1 - Math.exp(-Math.max(0, t - last) / CAMERA_TAU))
      last = t
      const done = Math.abs(k.to - k.at) < 0.5
      place(done ? k.to : k.at)
      k.raf = done ? 0 : requestAnimationFrame(tick)
    }
    k.raf = requestAnimationFrame(tick)
  }, [halt, place])
  // The user's own wheel or drag takes the scroll back from the camera, and the fraction with it (a jump under 1 px).
  useEffect(() => {
    const el = scroller.current
    if (!el) return
    const release = () => {
      halt()
      place(el.scrollLeft)
    }
    el.addEventListener('wheel', release, { passive: true })
    el.addEventListener('pointerdown', release)
    return () => {
      halt()
      el.removeEventListener('wheel', release)
      el.removeEventListener('pointerdown', release)
    }
  }, [halt, place])
  // Paused, the canvas settles on a whole pixel, so text is not left blurred by a fractional slide.
  useEffect(() => {
    if (flow.playing || cam.current.raf) return
    const el = scroller.current
    if (el) place(Math.round(el.scrollLeft + cam.current.frac))
  }, [flow.playing, place])
  // The camera follows the token's front wherever it moves.
  // Playing, once the front reaches the band's right edge the camera rides it there frame by frame, so the whole canvas
  // runs at the front's one speed; a move back (the lm_head → embedding wrap) eases instead.
  const following = now !== undefined && !exportAll
  const viewX = view.x
  const follow = useCallback((x: number) => {
    if (!following) return
    const el = scroller.current
    if (!el) return
    const left = cam.current.raf ? cam.current.to : el.scrollLeft + cam.current.frac
    const [lo, hi] = FOLLOW_BAND.map((f) => f * el.clientWidth)
    const at = x - viewX - left
    if (at < lo) glide(x - viewX - lo)
    else if (at > hi) {
      // Playing, the camera rides the front frame by frame, fraction and all; otherwise it eases there.
      if (front.playing) {
        halt()
        place(x - viewX - hi)
      } else glide(x - viewX - hi)
    }
  }, [following, viewX, glide, front, halt, place])
  /** The selection is the token's group and the camera is on it: a selection change leaves the framing to `follow`. */
  const tracking = useRef(false)
  const followLatest = useRef(follow)
  useLayoutEffect(() => {
    tracking.current = following && now === focus
    followLatest.current = follow
  })
  useLayoutEffect(() => front.subscribe((x) => followLatest.current(x)), [front])

  const prevLayout = useRef<typeof layout | null>(null)
  // A newly selected group: centred, or its start shown when it is wider than the view. A new model jumps there; a stage
  // click keeps the view, and the token's own group is framed by `follow`.
  useLayoutEffect(() => {
    const el = scroller.current
    if (!el) return
    const fresh = prevLayout.current !== layout
    prevLayout.current = layout
    const kept = stay.current === focus.id
    stay.current = null
    if (!fresh && (kept || tracking.current)) return
    const g = layout.groups.find((x) => x.id === focus.id)!
    const cw = el.clientWidth
    glide((g.x1 - g.x0 + 2 * VIEW_PAD <= cw ? (g.x0 + g.x1 - cw) / 2 : g.x0 - VIEW_PAD) - liveX0, fresh)
  }, [focus.id, layout, liveX0, glide])

  return (
    <section className="panel network" aria-label="Architecture" style={memoryColumns(modelBytes, modelCache.bytes)}>
      <HoverStyle hover={hover} inspected={inspected} />
      {!exportAll && <MarkStyle linked={linked} />}
      <div className="table-head">
        <h2 className="section-title">Architecture</h2>
        {transport}
        <div className="table-head-actions">
          <div className="dtype-legend" role="group" aria-label="Weight dtypes: click a dtype to strike it out of the diagram and memory, again to bring it back">
            <span className="dtype-legend-label" aria-hidden="true">dtype</span>
            <div className="dtype-well">
              {totals.map((t) => (
                <button
                  key={t.dtype}
                  type="button"
                  className={`dtype-chip ${t.dtype}`}
                  aria-pressed={marked.has(t.dtype)}
                  onClick={() => setHighlight(toggleHighlight(marked, t.dtype))}
                >
                  <span className={`dtype-swatch ${t.dtype}`} aria-hidden="true" />
                  {t.dtype}
                </button>
              ))}
            </div>
          </div>
          <button
            type="button"
            className="button-secondary export-button"
            title={`Download the diagram as PNG (${commandTip('E')})`}
            aria-keyshortcuts={commandAria('E')}
            onClick={downloadPng}
          >
            <Icon name="download" />Export
          </button>
        </div>
      </div>
      <MemoryRow
        head="Network" label="Network" segs={modelSegs} cache={modelCache} checkpoint={modelBytes} highlight={marked}
        kept={totals.reduce((s, t) => (marked.has(t.dtype) ? s + t.bytes : s), 0)}
      />
      <Timeline groups={layout.groups} selected={selected} flow={flow} front={front} onPlace={onPlace} onPlaying={onPlaying} stagesOf={stagesOf} onStep={onStep} msOf={msOf}>
        <div className="diagram-scroll" ref={scroller}>
          <svg ref={diagram} viewBox={`${view.x} 0 ${view.w} ${view.h}`} className={`net-svg${exportAll ? '' : ' focus'}`} role="group" style={{ width: view.w, height: view.h }}
            aria-label={`${modelName}: input embedding, ${L} decoder blocks (attention + MoE each), final norm, output and softmax`}>
            <defs>
              <marker id="net-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" markerUnits="userSpaceOnUse" orient="auto-start-reverse">
                <path d="M0,0 L10,5 L0,10 z" className="net-arrowhead" />
              </marker>
              <marker id="net-arrow-stream" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="9" markerHeight="9" markerUnits="userSpaceOnUse" orient="auto-start-reverse">
                <path d="M0,0 L10,5 L0,10 z" className="net-arrowhead-stream" />
              </marker>
            </defs>
            <Scenes groups={layout.groups} selected={focus} />
            <line className="net-stream" x1={layout.stream[0]} y1={CY} x2={layout.stream[1]} y2={CY} markerEnd="url(#net-arrow-stream)" />
            {layout.groups.map((g) => (
              <GroupView
                key={g.id}
                g={g}
                current={now === g}
                beat={now === g ? beat : 0}
                front={front}
                selected={g === focus}
                filled={filled}
                onPick={pick}
                onHover={hoverOn}
                highlight={marked}
              />
            ))}
            {exportAll && <MemoryTapeView tape={tape} highlight={marked} />}
          </svg>
        </div>
      </Timeline>
      <MemoryRow
        head="Layer" label={focus.label} segs={focusSegs} cache={focusCache} checkpoint={modelBytes} highlight={marked}
        kept={focusSegs.reduce((s, x) => (marked.has(x.dtype) ? s + x.bytes : s), 0)}
        columns={memoryColumns(focusSegs.reduce((s, x) => s + x.bytes, 0), focusCache?.bytes ?? 0)}
      />
      <div className="network-layer-inspector" ref={inspector}>
        <LayerInspector
          config={c}
          repo={repo}
          selected={inspected}
          route={routes[typeof inspected === 'number' ? inspected : 0]}
          stage={linked?.target === inspected ? linked.stage : undefined}
          kvDtype={kv.dtype}
          onHoverStage={hoverCard}
        />
      </div>
    </section>
  )
}
