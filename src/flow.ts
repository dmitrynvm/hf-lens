/** Token-flow playback: each beat of a group's path (a part, or the arrow on from it) lights this long after the last. */
export const BEAT_MS = 400
/** Once a group's path is fully lit, it holds this long before the token moves on to the next group. */
export const HOLD_MS = 1500
/** One flow step: every beat of the group's path, then the hold. */
export const stepMs = (beats: number) => beats * BEAT_MS + HOLD_MS

export interface FlowState {
  playing: boolean
  /** null = idle, -1 = embedding, 0..L-1 = layers, L = final norm + lm_head. */
  step: number | null
  /** Where Play or a step from idle begins: the step the user last picked; the embedding when unset. */
  start?: number
}

/** Advance one step. From idle it begins at the picked step; playing wraps from lm_head (= numLayers) back to the embedding and keeps going; a single step stops at lm_head. */
export function advanceFlow(f: FlowState, numLayers: number): FlowState {
  if (f.step === null) return { ...f, step: f.start ?? -1 }
  if (f.step >= numLayers) return f.playing ? { ...f, step: -1 } : f
  return { ...f, step: f.step + 1 }
}

/** Step back one position and pause; the embedding step (-1) is the earliest, idle is only reachable via reset. */
export function retreatFlow(f: FlowState): FlowState {
  return { ...f, playing: false, step: f.step === null ? null : Math.max(f.step - 1, -1) }
}

/** Play/pause. Playing reacts at once: from idle it starts at the picked step (the embedding when none), after lm_head at the embedding, from a paused step it moves to the next one, with no wait for the first interval. */
export function togglePlay(f: FlowState, numLayers: number): FlowState {
  if (f.playing) return { ...f, playing: false }
  return { ...f, playing: true, step: f.step === null ? (f.start ?? -1) : f.step >= numLayers ? -1 : f.step + 1 }
}

/** The user picked a step (a layer, the embedding or lm_head). Playing, the token jumps there and carries on; otherwise the token leaves the diagram and Play starts from the pick. */
export function seekFlow(f: FlowState, step: number): FlowState {
  return f.playing ? { ...f, step, start: step } : { playing: false, step: null, start: step }
}

/** Reset to the beginning (embedding) and start playing immediately. */
export function restartFlow(): FlowState {
  return { playing: true, step: -1 }
}

