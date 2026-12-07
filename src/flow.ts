/**
 * Token-flow playback: the token's front sweeps the diagram left to right at this one speed (diagram units per ms),
 * through every group and the gaps between them, and lights whatever it has passed.
 */
export const FRONT_SPEED = 0.2

/**
 * Where the token is: a flow step (a group) and how far along that group's path it got. Paused, the token stays where
 * it is, mid-path included; Play goes on from there.
 */
export interface FlowState {
  playing: boolean
  /** null = idle, -1 = embedding, 0..L-1 = layers, L = final norm + lm_head. */
  step: number | null
  /** Beats of the step's path lit, 1..its length; meaningful only when step is non-null. */
  beat: number
  /** Where Play or a step from idle begins: the step the user last picked; the embedding when unset. */
  start?: number
}

/** The length of the path (its beat count) at a flow step. */
export type BeatCount = (step: number) => number
/** The beats that light a flow step's inspector steps, ascending and never empty (a path with no step: its last beat). */
export type StageEnds = (step: number) => number[]

/** Where a flow step's path lies on the diagram: its group's span and each beat's front (`headX`), in order. */
export interface StepPath {
  x0: number
  x1: number
  heads: number[]
}

/**
 * The front where the token stands: from a start (playing at a step's first beat: Play, a restart, a pick) its group's
 * left edge, so the sweep draws the whole path; otherwise the front of its beat.
 */
export function frontOf(paths: StepPath[], step: number, beat: number, start: boolean): number {
  const p = paths[step + 1]
  return start ? p.x0 : p.heads[beat - 1]
}

/**
 * The flow position of front x: the last step whose group starts at or before x (a gap belongs to the group before
 * it), and the beats begun there. A beat begins where the one before it ends, the first at the group's left edge.
 */
export function positionAt(paths: StepPath[], x: number): { step: number; beat: number } {
  const i = Math.max(0, paths.findLastIndex((p) => p.x0 <= x))
  const h = paths[i].heads
  let beat = 1
  while (beat < h.length && h[beat - 1] < x) beat++
  return { step: i - 1, beat }
}

/**
 * The front `dx` further on; past lm_head's right edge it wraps to the embedding's left edge. Looping `loop` (a flow
 * step), it wraps instead where that step's span ends (the next group's left edge, so the pause in the gap after it
 * stays) back to its own left edge.
 */
export function advanceFront(paths: StepPath[], x: number, dx: number, loop?: number): number {
  const next = x + dx
  if (loop !== undefined) {
    const i = loop + 1
    const end = i + 1 < paths.length ? paths[i + 1].x0 : paths[i].x1
    return next >= end ? paths[i].x0 : next
  }
  return next >= paths[paths.length - 1].x1 ? paths[0].x0 : next
}

/**
 * The front's live position, published to subscribers every animation frame without a React render: the token's
 * lit path, the camera and the timeline's playhead follow it.
 */
export class Front {
  x = 0
  playing = false
  setPlaying(playing: boolean) {
    this.playing = playing
  }
  private readonly subscribers = new Set<(x: number) => void>()
  set(x: number) {
    this.x = x
    for (const fn of this.subscribers) fn(x)
  }
  subscribe(fn: (x: number) => void): () => void {
    this.subscribers.add(fn)
    return () => {
      this.subscribers.delete(fn)
    }
  }
}

/**
 * One inspector step forward (dir 1) or back (-1), paused: to the beat lighting the next (previous) step on the path,
 * crossing at a path's end into the next flow step's first step (the previous flow step's last). It stops at
 * lm_head's last step and before the embedding's first. From idle, forward lights the picked step's first step; back
 * only pauses.
 */
export function nudgeFlow(f: FlowState, dir: 1 | -1, numLayers: number, ends: StageEnds): FlowState {
  const paused = { ...f, playing: false }
  if (f.step === null) {
    if (dir < 0) return paused
    const step = f.start ?? -1
    return { ...paused, step, beat: ends(step)[0] }
  }
  const e = ends(f.step)
  const beat = dir > 0 ? e.find((b) => b > f.beat) : e.findLast((b) => b < f.beat)
  if (beat !== undefined) return { ...paused, beat }
  const step = f.step + dir
  if (step < -1 || step > numLayers) return paused
  return { ...paused, step, beat: dir > 0 ? ends(step)[0] : ends(step)[ends(step).length - 1] }
}

/**
 * Play/pause. Pausing freezes the token where it is. Playing goes on from it: from idle at the picked step (the
 * embedding when none), after a finished lm_head at the embedding, from a fully lit path at the next step at once (the
 * same step again when `loop`), and mid-path from the beat it stands on.
 */
export function togglePlay(f: FlowState, numLayers: number, beats: BeatCount, loop = false): FlowState {
  if (f.playing) return { ...f, playing: false }
  if (f.step === null) return { ...f, playing: true, step: f.start ?? -1, beat: 1 }
  if (f.beat < beats(f.step)) return { ...f, playing: true }
  return { ...f, playing: true, step: loop ? f.step : f.step >= numLayers ? -1 : f.step + 1, beat: 1 }
}

/** The user clicked a group or one of its steps on the diagram to inspect it: the token stays where it is, paused if it was playing (selection follows the token, so playing on would take the selection back); with no token on the diagram, Play then starts from the clicked step. */
export function inspectFlow(f: FlowState, step: number): FlowState {
  if (f.step === null) return { ...f, start: step }
  return f.playing ? { ...f, playing: false } : f
}

/** The user put the token on a step's beat (the timeline clicked or scrubbed): the token stands at step/beat, playing or paused; Play goes on from it. */
export function placeFlow(f: FlowState, step: number, beat: number): FlowState {
  return { ...f, step, start: step, beat }
}

/** The user clicked a step on the diagram: the token goes to where that step begins (after beat `beat`) and plays on from it. */
export function playFlow(f: FlowState, step: number, beat: number): FlowState {
  return { ...f, step, start: step, beat, playing: true }
}

/** Reset to the beginning (embedding) and start playing immediately. */
export function restartFlow(): FlowState {
  return { playing: true, step: -1, beat: 1 }
}
