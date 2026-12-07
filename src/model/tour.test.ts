import { describe, expect, it } from 'vitest'
import { GPT_OSS_120B } from './config'
import { endStages, layerStages } from './stages'
import { chapterOf, chapterStart, tourText } from './tour'

describe('tour', () => {
  const c = GPT_OSS_120B

  it('explains every step of a gpt-oss pass', () => {
    const groups = [['embed', endStages(c, 'embed')], [0, layerStages(c, 0)], ['head', endStages(c, 'head')]] as const
    for (const [target, stages] of groups) {
      stages.forEach((s, i) => expect(tourText(s, chapterOf(target, stages, i + 1)).explain, `${target} ${s.title}`).not.toBeNull())
    }
  })

  it('splits a block into attention, up to its first residual add, and feed-forward after it', () => {
    const stages = layerStages(c, 0)
    expect(chapterOf(0, stages, 9)).toBe('attention')
    expect(chapterOf(0, stages, 10)).toBe('ffn')
    expect(tourText(stages[8], 'attention').explain).not.toBe(tourText(stages[17], 'ffn').explain)
  })

  it('starts the feed-forward chapter at L0\'s second norm and the output chapter at the head', () => {
    expect(chapterStart(c, 'ffn')).toEqual({ step: 0, stageNo: 10 })
    expect(chapterStart(c, 'output')).toEqual({ step: 36, stageNo: 1 })
  })
})
