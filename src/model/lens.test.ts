import { describe, expect, it } from 'vitest'
import { GPT_OSS_120B } from './config'
import { lensView, type LensSegment } from './lens'
import { groupMemory } from './memory'

/** L32's first three memory segments at the given extents. */
function segments(extents: [number, number][]): LensSegment[] {
  return groupMemory(GPT_OSS_120B, 32).slice(0, extents.length).map((s, i) => ({ ...s, x0: extents[i][0], x1: extents[i][1] }))
}

describe('lensView', () => {
  const wide = segments([[0, 100], [100, 104], [104, 300]])

  it('magnifies the window around the pointer and finds the segment under it', () => {
    const v = lensView(wide, 300, 102)
    expect(v.zoom).toBe(8)
    expect(v.hit).toBe(1)
    expect(v.cursorX).toBeCloseTo(180)
    const router = v.items.find((it) => it.index === 1)!
    expect(router.x0).toBeCloseTo(164)
    expect(router.x1).toBeCloseTo(196)
  })

  it('keeps the window inside the bar, moving the cursor off-centre at the ends', () => {
    expect(lensView(wide, 300, 0).cursorX).toBe(0)
    expect(lensView(wide, 300, 300).cursorX).toBeCloseTo(360)
    expect(lensView(wide, 300, -50).cursorX).toBe(0)
  })

  it('zooms a narrow bar to fill the strip', () => {
    const v = lensView(segments([[0, 10], [10, 20], [20, 30]]), 30, 15)
    expect(v.zoom).toBe(12)
    expect(v.items.map((it) => [it.x0, it.x1])).toEqual([[0, 120], [120, 240], [240, 360]])
  })

  it('picks the nearest segment when the pointer falls in a gap', () => {
    expect(lensView(segments([[0, 10], [11, 20], [20, 30]]), 30, 10.4).hit).toBe(0)
    expect(lensView(segments([[0, 10], [11, 20], [20, 30]]), 30, 10.6).hit).toBe(1)
  })
})
