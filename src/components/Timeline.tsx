import { useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent, type MouseEvent, type PointerEvent, type ReactNode } from 'react'
import type { FlowState, Front } from '../flow'
import { beatAtX, flowSequence, groupForStep, lastStep, stageSpans, targetOf, textWidth, type Group, type Target } from '../model/network'
import type { LayerStage } from '../model/stages'
import { formatShare } from '../model/timing'

interface Props {
  groups: Group[]
  selected: Target
  flow: FlowState
  /** The token's front, which the playhead rides every frame. */
  front: Front
  /** Put the token at a group's beat (scrub, end-mark click, keys); its group gets selected. */
  onPlace: (target: Target, beat: number) => void
  /** Pause / resume in place around a drag. */
  onPlaying: (playing: boolean) => void
  /** What sits between the track and the lane: the diagram. */
  children: ReactNode
  /** The inspector steps of a group (a layer or an end), in step order. */
  stagesOf: (target: Target) => LayerStage[]
  /** A press on the lane released on a step: its group and the step's number (1-based), so its inspector card gets marked. */
  onStep: (target: Target, stage: number) => void
  /** A step's time in ms in one decode step of the deployment (`stageMs`); the lane names its share of its group's. */
  msOf: (target: Target, stage: LayerStage) => number
}

/** Keys that move along the cells, by how many; Home / End jump to the ends. */
const KEY_STEP: Record<string, number> = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1, PageDown: -6, PageUp: 6 }

/** Group under layout x, or the one whose middle is nearest when x falls in a gap. */
function groupAt(groups: Group[], x: number): Group {
  const hit = groups.find((g) => g.x0 <= x && x <= g.x1)
  if (hit) return hit
  const dist = (g: Group) => Math.abs((g.x0 + g.x1) / 2 - x)
  return groups.reduce((a, b) => (dist(b) < dist(a) ? b : a))
}

const clamp01 = (v: number) => Math.min(1, Math.max(0, v))

/** A position mark's ▼, 12 × 9: each corner rounded over 1.8 px of its edges, so the point ends at y 8.25. */
const PIN_HEAD = 'M1.8 0H10.2Q12 0 11 1.5L7 7.5Q6 9 5 7.5L1 1.5Q0 0 1.8 0Z'

/**
 * A position mark in its span's colour, its top 12 px over the 8 px track: the ▼ and, unless `bare`, a 2 px round-capped
 * line from inside its point through the track to 3 px past it, over a 1 px --paper halo that parts it from the cells.
 */
function Pin({ bare = false }: { bare?: boolean }) {
  const h = bare ? 9 : 23
  return (
    <svg className="timeline-pin" width="12" height={h} viewBox={`0 0 12 ${h}`} aria-hidden="true">
      {!bare && <path className="timeline-pin-halo" d="M6 7V22" />}
      {!bare && <path className="timeline-pin-line" d="M6 7V22" />}
      <path d={PIN_HEAD} />
    </svg>
  )
}

/**
 * The timeline as a video scrubber, in two bands around the diagram, each on the memory rows' grid. Both speak one
 * grammar: the cells and steps keep their colours, a --now mark shows where the token is, and a 2 px --now line under
 * the band, following the token's front, the path it covered.
 * - Track band (over the diagram), headed "Timeline": a flat cell per decoder block at its true x, coloured by
 *   attention type, framed by a ⟨ mark for the embedding (Input) and a ⟩ mark for the head (Output), with a line
 *   through the selected cell that the playhead (--now) replaces in the token's block.
 * - Lane band (under the diagram), headed "Step": the token's group (the selected one when idle) zoomed to a segment
 *   per inspector step, the token's step filled --now.
 *
 * Pressing or dragging on either puts the token on the block and stage, or the step, under the pointer (a drag pauses
 * playback and resumes it on release). Over the track a muted ▼ previews the pointer's x and a tip names the block and
 * step there (`L6 · 5 Scoring`); over the lane a tip names the step and its time. A mark puts the token at the start of
 * its end; the arrow keys walk Input → blocks → Output.
 */
export function Timeline({ groups, selected, flow, front, onPlace, onPlaying, children, stagesOf, onStep, msOf }: Props) {
  const track = useRef<HTMLDivElement>(null)
  const lane = useRef<HTMLDivElement>(null)
  const tipEl = useRef<HTMLDivElement>(null)
  /** The drag under way: whether it paused playback, and the group and beat it last put the token on; null when not dragging. */
  const dragging = useRef<{ wasPlaying: boolean; g: Group; beat: number } | null>(null)
  /** The tip under the pointer: its client x, its top (under the surface scrubbed) and the block and stage it names. */
  const [tip, setTip] = useState<{ x: number; top: number; text: string } | null>(null)
  /** The lane's width in px, so a step shows its number only where it fits (a narrow lane would clip it to fragments). */
  const [laneW, setLaneW] = useState(0)
  useLayoutEffect(() => {
    const ro = new ResizeObserver(([e]) => setLaneW(e.contentRect.width))
    ro.observe(lane.current!)
    return () => ro.disconnect()
  }, [])
  const paths = useMemo(() => new Map(groups.map((g) => [g, flowSequence(g)])), [groups])
  const blocks = groups.filter((g) => g.kind === 'block')
  const embed = groups.find((g) => g.kind === 'embed')!
  const head = groups.find((g) => g.kind === 'head')!
  const x0 = blocks[0].x0
  const span = blocks[blocks.length - 1].x1 - x0
  const pct = (x: number) => `${((x - x0) / span) * 100}%`
  const sel = groups.findIndex((g) => targetOf(g) === selected)
  const token = flow.step === null ? undefined : groupForStep(groups, flow.step, groups.length - 2)
  /** The selected group when it is a block, marked through its middle unless the playhead stands in for the mark. */
  const selBlock = groups[sel]?.kind === 'block' ? groups[sel] : undefined

  // The playhead: a line at the token's front while it is in a block, moved every frame as the front moves; in an end,
  // its mark's colour shows it.
  const headEl = useRef<HTMLSpanElement>(null)
  const playhead = token && token.kind === 'block' ? `${clamp01((front.x - x0) / span) * 100}%` : null
  useLayoutEffect(() => front.subscribe((x) => {
    if (headEl.current) headEl.current.style.left = `${clamp01((x - x0) / span) * 100}%`
  }), [front, x0, span])
  const spans = useMemo(() => new Map(groups.map((g) => [g, stageSpans(g, paths.get(g)!)])), [groups, paths])
  /** The lane's group: the token's, else the selected one's, unlit. */
  const laneGroup = token ?? groups[sel]
  const laneItems = laneGroup ? paths.get(laneGroup)! : []
  const laneSpans = laneGroup ? spans.get(laneGroup)! : []
  /** Beats of the lane's group lit: none until the token is in it. */
  const lit = token ? Math.min(flow.beat, laneItems.length) : 0
  /** The step the token is at, as `lastStep` finds it: the last span fully lit. */
  const nowSpan = laneSpans.findLastIndex((s) => s.end <= lit)
  /** Every group's inspector steps, as its cards show them. */
  const stepsOf = useMemo(() => new Map(groups.map((g) => [g, stagesOf(targetOf(g))])), [groups, stagesOf])
  const steps = laneGroup ? stepsOf.get(laneGroup)! : []
  /** The lane group's time in a decode step, its steps' summed: what each step's share is of. */
  const laneMs = useMemo(() => (laneGroup ? stepsOf.get(laneGroup)!.reduce((sum, st) => sum + msOf(targetOf(laneGroup), st), 0) : 0), [laneGroup, stepsOf, msOf])

  /** The group and beat under client x; past the ends, the first or last block. */
  const at = (clientX: number) => {
    const r = track.current!.getBoundingClientRect()
    const x = x0 + clamp01((clientX - r.left) / r.width) * span
    const g = groupAt(blocks, x)
    return { g, beat: beatAtX(paths.get(g)!, x) }
  }
  /** The lane's group and the beat that lights the step under client x: the steps share the lane equally. */
  const laneAt = (clientX: number) => {
    const r = lane.current!.getBoundingClientRect()
    const i = Math.min(laneSpans.length - 1, Math.floor(clamp01((clientX - r.left) / r.width) * laneSpans.length))
    return { g: laneGroup!, beat: laneSpans[i].end }
  }
  /** A group and how far along its path, named by its block and the latest stage lit, e.g. `L6 · 2 Q_proj, K_proj, V_proj`. */
  const label = (g: Group, beat: number) => {
    const s = lastStep(g, paths.get(g)!.slice(0, beat))
    if (!s) return g.label
    return s.kind === 'part' ? `${g.label} · ${s.part.stage} ${s.part.op}` : `${g.label} · ${s.branch.joinStage} ⊕`
  }
  /** The block and inspector step under a point of the track, the step its beat lights, e.g. `L6 · 5 Scoring`. */
  const trackLabel = (g: Group, beat: number) => {
    const s = spans.get(g)!.find((x) => x.end >= beat)
    const st = s && stepsOf.get(g)![s.stage - 1]
    return st ? `${g.label} · ${s.stage} ${st.title.split(',')[0]}` : g.label
  }
  /** A lane step named for its tip: its card's title (no `, to L4` tail) and its share of its group's time in a decode step, e.g. `Scoring · 4.2%`. */
  const laneLabel = (g: Group, beat: number) => {
    const span = laneSpans.find((s) => s.end === beat)
    const st = span && steps[span.stage - 1]
    if (!st) return label(g, beat)
    return `${st.title.split(',')[0]} · ${formatShare(msOf(targetOf(g), st), laneMs)}`
  }
  const base = token ? groups.indexOf(token) : sel
  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const last = groups.length - 1
    const next = e.key === 'Home' ? 0 : e.key === 'End' ? last : e.key in KEY_STEP ? base + KEY_STEP[e.key] : null
    if (next === null) return
    e.preventDefault()
    onPlace(targetOf(groups[Math.min(last, Math.max(0, next))]), 1)
  }
  const endDrag = () => {
    if (dragging.current?.wasPlaying) onPlaying(true)
    dragging.current = null
  }
  /** The surface pressed: what names the group and beat under client x, how far under it the tip sits (the track's
   *  24 px hit area reaches 8 px under it, so 14 px there; 6 px under the lane), and what the tip says. */
  const surface = (el: HTMLDivElement) => (el === lane.current ? { hit: laneAt, gap: 6, text: laneLabel } : { hit: at, gap: 14, text: trackLabel })
  /** The track's hover preview: a muted ▼ at the pointer's x, wherever it is; null hides it. */
  const previewEl = useRef<HTMLSpanElement>(null)
  const preview = (clientX: number | null) => {
    const el = previewEl.current
    if (!el) return
    el.hidden = clientX === null
    if (clientX === null) return
    const r = track.current!.getBoundingClientRect()
    el.style.left = `${clamp01((clientX - r.left) / r.width) * 100}%`
  }
  /** Under the pointer: a tip naming the block and step, or the lane's step and its time; over the track, the preview ▼ too. */
  const show = (e: PointerEvent<HTMLDivElement>, g: Group, beat: number) => {
    const { gap, text } = surface(e.currentTarget)
    setTip({ x: e.clientX, top: e.currentTarget.getBoundingClientRect().bottom + gap, text: text(g, beat) })
    if (e.currentTarget === track.current) preview(e.clientX)
  }
  const hide = () => {
    setTip(null)
    preview(null)
  }
  /** Pointer handlers that scrub along the track or the lane. A press pauses playback, which resumes on release. */
  const scrub = {
    // A click scrubs without taking focus, so only keyboard focus (Tab) draws the ring.
    onMouseDown: (e: MouseEvent<HTMLDivElement>) => e.preventDefault(),
    onPointerDown: (e: PointerEvent<HTMLDivElement>) => {
      e.currentTarget.setPointerCapture(e.pointerId)
      if (flow.playing) onPlaying(false)
      const p = surface(e.currentTarget).hit(e.clientX)
      dragging.current = { wasPlaying: flow.playing, ...p }
      onPlace(targetOf(p.g), p.beat)
      show(e, p.g, p.beat)
    },
    onPointerMove: (e: PointerEvent<HTMLDivElement>) => {
      const p = surface(e.currentTarget).hit(e.clientX)
      show(e, p.g, p.beat)
      const d = dragging.current
      if (!d || (d.g === p.g && d.beat === p.beat)) return
      d.g = p.g
      d.beat = p.beat
      onPlace(targetOf(p.g), p.beat)
    },
    onPointerUp: (e: PointerEvent<HTMLDivElement>) => {
      const d = dragging.current
      if (d && e.currentTarget === lane.current) {
        const s = laneSpans.find((x) => x.end === d.beat)
        if (s) onStep(targetOf(d.g), s.stage)
      }
      endDrag()
    },
    onPointerCancel: () => {
      endDrag()
      hide()
    },
    onPointerLeave: () => {
      if (!dragging.current) hide()
    },
  }

  // Centred under the pointer below the surface scrubbed, kept inside the viewport, as HoverTip places its tips.
  useLayoutEffect(() => {
    const el = tipEl.current
    if (!el || !tip) return
    const w = el.offsetWidth
    el.style.left = `${Math.max(6, Math.min(innerWidth - w - 6, tip.x - w / 2))}px`
    el.style.top = `${tip.top}px`
  }, [tip])

  /** An end mark: ⟨ before the track, ⟩ after it, the open side facing the blocks. */
  const endMark = (g: Group, points: string) => (
    <button
      type="button"
      className={`timeline-end${targetOf(g) === selected ? ' selected' : ''}${g === token ? ' now' : ''}`}
      aria-pressed={targetOf(g) === selected}
      aria-label={g.label}
      title={g.label}
      // Like the track, a click selects without taking focus.
      onMouseDown={(e) => e.preventDefault()}
      onClick={() => onPlace(targetOf(g), 1)}
    >
      <svg viewBox="0 0 6 14" aria-hidden="true"><polyline points={points} /></svg>
      <span className="timeline-end-pin"><Pin bare /></span>
    </button>
  )

  return (
    <>
      <div className="timeline-band">
        <span className="timeline-band-head">Timeline</span>
        <div className="timeline-row">
          {endMark(embed, '5,1 1,7 5,13')}
          <div
            className="timeline"
            ref={track}
            role="slider"
            tabIndex={0}
            aria-label="Timeline"
            aria-orientation="horizontal"
            aria-valuemin={0}
            aria-valuemax={groups.length - 1}
            aria-valuenow={base}
            aria-valuetext={token ? label(token, flow.beat) : groups[sel]?.label}
            {...scrub}
            onKeyDown={onKeyDown}
          >
            {/* Before the cells, so the last cell stays :last-child; the playhead last of the marks, so it draws over them. */}
            {selBlock && selBlock !== token && <span className="timeline-mark" style={{ left: pct((selBlock.x0 + selBlock.x1) / 2) }}><Pin /></span>}
            <span ref={previewEl} className="timeline-preview" hidden><Pin bare /></span>
            {playhead !== null && <span ref={headEl} className="timeline-head" style={{ left: playhead }}><Pin /></span>}
            {blocks.map((g) => (
              <span
                key={g.id}
                className={`timeline-cell ${g.attention ?? 'end'}`}
                style={{ left: pct(g.x0), width: `${((g.x1 - g.x0) / span) * 100}%` }}
              />
            ))}
          </div>
          {endMark(head, '1,1 5,7 1,13')}
        </div>
      </div>
      {children}
      <div className="timeline-band">
        <span className="timeline-band-head">Step</span>
        {/* The lane's group zoomed to the track's width: a segment per inspector step, all of one width and numbered as the
            diagram's step badges. Hidden from assistive tech: the slider's value text already names the stage, and
            keyboard users step with the slider and `h` / `l`. */}
        <div className="timeline-lane" ref={lane} aria-hidden="true" {...(laneGroup ? scrub : {})}>
          {laneSpans.map((s, i) => {
            const w = 1 / laneSpans.length
            // The number in the step's font (600 10px mono), 1 px clear of each side and of the seam.
            const fits = w * laneW >= textWidth(String(s.stage), 10, 0.6) + 3
            return (
              <span
                key={s.stage}
                className={`timeline-stage${i <= nowSpan ? ' done' : ''}`}
                style={{ left: `${i * w * 100}%`, width: `${w * 100}%` }}
              >
                {fits && s.stage}
              </span>
            )
          })}
        </div>
      </div>
      {tip && <div ref={tipEl} className="hover-tip" aria-hidden="true">{tip.text}</div>}
    </>
  )
}
