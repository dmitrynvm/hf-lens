import { useRef, type KeyboardEvent } from 'react'
import { groupForStep, targetOf, type Group, type Target } from '../model/network'

interface Props {
  groups: Group[]
  selected: Target
  flowStep: number | null
  onSelect: (target: Target) => void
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

/**
 * The timeline, as in a video editor: a flat cell per decoder block at its true x, coloured by attention type, framed
 * by a ⟨ mark for the embedding (Input) and a ⟩ mark for the head (Output), with a ▼ over the
 * selected one. A click picks a group, the same as clicking it in the diagram: it is selected and Play starts from it,
 * even when it was selected already. A drag along the strip moves the pick across the blocks; the arrow keys walk
 * Input → blocks → Output.
 */
export function Timeline({ groups, selected, flowStep, onSelect }: Props) {
  const track = useRef<HTMLDivElement>(null)
  /** The group a drag last picked, so moving within one cell does not pick it again; null when not dragging. */
  const dragged = useRef<Group | null>(null)
  const blocks = groups.filter((g) => g.kind === 'block')
  const embed = groups.find((g) => g.kind === 'embed')!
  const head = groups.find((g) => g.kind === 'head')!
  const x0 = blocks[0].x0
  const span = blocks[blocks.length - 1].x1 - x0
  const pct = (x: number) => `${((x - x0) / span) * 100}%`
  const sel = groups.findIndex((g) => targetOf(g) === selected)
  const nowGroup = flowStep === null ? undefined : groupForStep(groups, flowStep, groups.length - 2)

  const at = (clientX: number) => {
    const r = track.current!.getBoundingClientRect()
    return groupAt(blocks, x0 + ((clientX - r.left) / r.width) * span)
  }
  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const last = groups.length - 1
    const next = e.key === 'Home' ? 0 : e.key === 'End' ? last : e.key in KEY_STEP ? sel + KEY_STEP[e.key] : null
    if (next === null) return
    e.preventDefault()
    onSelect(targetOf(groups[Math.min(last, Math.max(0, next))]))
  }
  /** An end mark: ⟨ before the track, ⟩ after it, the open side facing the blocks. */
  const endMark = (g: Group, points: string) => (
    <button
      type="button"
      className={`timeline-end${targetOf(g) === selected ? ' selected' : ''}${g === nowGroup ? ' now' : ''}`}
      aria-pressed={targetOf(g) === selected}
      aria-label={g.label}
      data-tip={g.label}
      // Like the strip, a click selects without taking focus.
      onMouseDown={(e) => e.preventDefault()}
      onClick={() => onSelect(targetOf(g))}
    >
      <svg viewBox="0 0 6 14" aria-hidden="true"><polyline points={points} /></svg>
    </button>
  )

  return (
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
        aria-valuenow={sel}
        aria-valuetext={groups[sel]?.label}
        // A click selects without taking focus, so only keyboard focus (Tab) draws the ring.
        onMouseDown={(e) => e.preventDefault()}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId)
          const g = at(e.clientX)
          dragged.current = g
          onSelect(targetOf(g))
        }}
        onPointerMove={(e) => {
          if (!dragged.current) return
          const g = at(e.clientX)
          if (g === dragged.current) return
          dragged.current = g
          onSelect(targetOf(g))
        }}
        onPointerUp={() => void (dragged.current = null)}
        onPointerCancel={() => void (dragged.current = null)}
        onKeyDown={onKeyDown}
      >
        {blocks.map((g) => (
          <span
            key={g.id}
            className={`timeline-cell ${g.attention ?? 'end'}${targetOf(g) === selected ? ' selected' : ''}${g === nowGroup ? ' now' : ''}`}
            style={{ left: pct(g.x0), width: pct(g.x1 - g.x0) }}
          />
        ))}
      </div>
      {endMark(head, '1,1 5,7 1,13')}
    </div>
  )
}
