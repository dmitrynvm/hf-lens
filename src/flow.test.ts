import { describe, expect, it } from 'vitest'
import { advanceFront, frontOf, inspectFlow, nudgeFlow, placeFlow, positionAt, restartFlow, togglePlay, type FlowState, type StepPath } from './flow'

const L = 36
/** Every step's path is 5 beats long. */
const beats = () => 5
const base: FlowState = { playing: true, step: null, beat: 1 }

/** The embedding, two layers and lm_head, 10 apart; each path's beats end at the heads listed. */
const paths: StepPath[] = [
  { x0: 0, x1: 20, heads: [8, 20] },
  { x0: 30, x1: 70, heads: [40, 40, 55, 70] },
  { x0: 80, x1: 100, heads: [90, 100] },
  { x0: 110, x1: 130, heads: [130] },
]

describe('positionAt', () => {
  it('counts the beats begun: each begins where the one before ends, the first at the left edge', () => {
    expect(positionAt(paths, 30)).toEqual({ step: 0, beat: 1 })
    expect(positionAt(paths, 40)).toEqual({ step: 0, beat: 1 })
    // An empty beat (the stretch under a branch, 40 → 40) begins with the one after it.
    expect(positionAt(paths, 41)).toEqual({ step: 0, beat: 3 })
    expect(positionAt(paths, 69)).toEqual({ step: 0, beat: 4 })
  })

  it('keeps the gap after a group in that group, fully lit', () => {
    expect(positionAt(paths, 75)).toEqual({ step: 0, beat: 4 })
    expect(positionAt(paths, 80)).toEqual({ step: 1, beat: 1 })
  })

  it('lands on the beat a placed front stands on', () => {
    for (const beat of [1, 3, 4]) expect(positionAt(paths, frontOf(paths, 0, beat, false))).toEqual({ step: 0, beat })
  })
})

describe('advanceFront', () => {
  it('moves on, and wraps from past lm_head to the embedding', () => {
    expect(advanceFront(paths, 50, 3)).toBe(53)
    expect(advanceFront(paths, 128, 3)).toBe(0)
  })

  it('looping a step, wraps where its gap ends back to its own left edge', () => {
    // Layer 0 (30–70) keeps the gap to 80: the pause after its path stays.
    expect(advanceFront(paths, 75, 3, 0)).toBe(78)
    expect(advanceFront(paths, 78, 3, 0)).toBe(30)
    // lm_head has no gap after it: it wraps at its right edge.
    expect(advanceFront(paths, 128, 3, 2)).toBe(110)
  })
})

describe('nudgeFlow', () => {
  /** The embedding lights its one step at beat 2, lm_head at 1 and 3, each layer at 2, 4 and 5. */
  const ends = (step: number) => (step === -1 ? [2] : step === L ? [1, 3] : [2, 4, 5])
  const paused: FlowState = { ...base, playing: false }

  it('steps forward to the next step on the path and pauses', () => {
    expect(nudgeFlow({ playing: true, step: 3, beat: 2 }, 1, L, ends)).toMatchObject({ step: 3, beat: 4, playing: false })
  })

  it('steps forward from before the first step to the first', () => {
    expect(nudgeFlow({ ...paused, step: 3, beat: 1 }, 1, L, ends)).toMatchObject({ step: 3, beat: 2 })
  })

  it("crosses at the path's end into the next flow step's first step", () => {
    expect(nudgeFlow({ ...paused, step: 3, beat: 5 }, 1, L, ends)).toMatchObject({ step: 4, beat: 2 })
  })

  it('steps back to the previous step on the path', () => {
    expect(nudgeFlow({ ...paused, step: 3, beat: 4 }, -1, L, ends)).toMatchObject({ step: 3, beat: 2 })
  })

  it("crosses back from the first step into the previous flow step's last", () => {
    expect(nudgeFlow({ ...paused, step: 3, beat: 2 }, -1, L, ends)).toMatchObject({ step: 2, beat: 5 })
  })

  it("stops at lm_head's last step and at the embedding's first", () => {
    expect(nudgeFlow({ ...paused, step: L, beat: 3 }, 1, L, ends)).toMatchObject({ step: L, beat: 3, playing: false })
    expect(nudgeFlow({ ...paused, step: -1, beat: 2 }, -1, L, ends)).toMatchObject({ step: -1, beat: 2 })
  })

  it("lights the picked step's first step from idle going forward, and only pauses going back", () => {
    const idle: FlowState = { playing: false, step: null, beat: 1, start: 7 }
    expect(nudgeFlow(idle, 1, L, ends)).toMatchObject({ step: 7, beat: 2 })
    expect(nudgeFlow(idle, -1, L, ends)).toMatchObject({ step: null, playing: false })
  })
})

describe('togglePlay', () => {
  it('pauses in place and resumes from the same beat', () => {
    const paused = togglePlay({ playing: true, step: 3, beat: 2 }, L, beats)
    expect(paused).toEqual({ playing: false, step: 3, beat: 2 })
    expect(togglePlay(paused, L, beats)).toEqual({ playing: true, step: 3, beat: 2 })
  })

  it('moves on to the next step at once from a fully lit path', () => {
    expect(togglePlay({ playing: false, step: 3, beat: 5 }, L, beats)).toMatchObject({ playing: true, step: 4, beat: 1 })
  })

  it('looping, replays the same step from a fully lit path', () => {
    expect(togglePlay({ playing: false, step: 3, beat: 5 }, L, beats, true)).toMatchObject({ playing: true, step: 3, beat: 1 })
  })

  it('starts from the embedding from idle', () => {
    expect(togglePlay({ ...base, playing: false }, L, beats)).toMatchObject({ playing: true, step: -1, beat: 1 })
  })

  it('replays from the embedding once lm_head is finished', () => {
    expect(togglePlay({ playing: false, step: L, beat: 5 }, L, beats)).toMatchObject({ playing: true, step: -1, beat: 1 })
  })
})

describe('inspectFlow', () => {
  it('leaves a token on the diagram where it is, paused', () => {
    expect(inspectFlow({ playing: true, step: 3, beat: 4 }, 30)).toEqual({ playing: false, step: 3, beat: 4 })
    const f: FlowState = { playing: false, step: 3, beat: 4 }
    expect(inspectFlow(f, 30)).toBe(f)
  })

  it('with no token on the diagram, makes the click where Play and a step from idle begin', () => {
    const picked = inspectFlow({ playing: false, step: null, beat: 1 }, 20)
    expect(picked).toMatchObject({ step: null, playing: false, start: 20 })
    expect(togglePlay(picked, L, beats)).toMatchObject({ step: 20, beat: 1, playing: true })
    expect(nudgeFlow(picked, 1, L, () => [5])).toMatchObject({ step: 20, playing: false })
  })
})

describe('placeFlow', () => {
  it('puts the token on a beat, keeps playing as it was, and makes it where Play starts', () => {
    expect(placeFlow({ playing: true, step: 3, beat: 1 }, 10, 4)).toEqual({ playing: true, step: 10, beat: 4, start: 10 })
    expect(placeFlow({ playing: false, step: null, beat: 1 }, 10, 4)).toEqual({ playing: false, step: 10, beat: 4, start: 10 })
  })
})

describe('restartFlow', () => {
  it('resets to the embedding step and starts playing', () => {
    expect(restartFlow()).toEqual({ playing: true, step: -1, beat: 1 })
  })
})
