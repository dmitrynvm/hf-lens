import type { FlowState } from '../flow'
import type { GptOssConfig } from '../model/config'
import { flowSequence, groupForStep, stageSpans, targetOf, type Group } from '../model/network'
import { endStages, layerStages } from '../model/stages'
import { CHAPTERS, chapterOf, tourText, type Chapter, type TourChapter } from '../model/tour'
import { Icon } from './Icon'

/** Where the tour stands: its chapter, the step's title, and what it says. */
interface Stop { chapter: Chapter; title: string; explain: string | null; io: string | null }

/** The tour's stop at the token's position: the intro while it is idle, else the inspector step its beat lights. */
function stopAt(config: GptOssConfig, name: string, groups: Group[], flow: FlowState): Stop {
  const L = config.num_hidden_layers
  if (flow.step === null) {
    return {
      chapter: 'intro',
      title: 'Start',
      explain: `This tour follows one token through ${name}: an input, ${L} decoder blocks and an output. Continue (Space) moves it one step; the diagram, the timeline and the inspector card below follow it.`,
      io: null,
    }
  }
  const g = groupForStep(groups, flow.step, L)!
  const target = targetOf(g)
  const stages = typeof target === 'number' ? layerStages(config, target) : endStages(config, target)
  const spans = stageSpans(g, flowSequence(g))
  const stageNo = spans[Math.max(0, spans.findLastIndex((s) => s.end <= flow.beat))].stage
  const s = stages[stageNo - 1]
  const chapter = chapterOf(target, stages, stageNo)
  return { chapter, title: `${g.label} · ${stageNo} ${s.title}`, ...tourText(s, chapter) }
}

/** The tour in the sidebar: the contents with the current chapter marked, the current step's title and text, Back and Continue. */
export function TourPanel({ config, name, groups, flow, onNext, onBack, onJump, atEnd, onClose }: {
  config: GptOssConfig
  name: string
  groups: Group[]
  flow: FlowState
  onNext: () => void
  onBack: () => void
  onJump: (ch: TourChapter) => void
  /** The token stands on lm_head's last step: Continue finishes the tour. */
  atEnd: boolean
  onClose: () => void
}) {
  const stop = stopAt(config, name, groups, flow)
  return (
    <section className="tour" aria-label="Tour">
      <div className="tour-head">
        <h2 className="section-title">Tour</h2>
        <button type="button" className="button-secondary button-icon-only" aria-label="End the tour" data-tip="End the tour (t)" onClick={onClose}>
          <Icon name="close" />
        </button>
      </div>
      <ol className="tour-toc">
        {CHAPTERS.map(({ id, title }) => (
          <li key={id}>
            <button type="button" aria-current={id === stop.chapter ? 'step' : undefined} onClick={() => onJump(id)}>{title}</button>
          </li>
        ))}
      </ol>
      <h3 className="tour-title">{stop.title}</h3>
      {stop.explain && <p>{stop.explain}</p>}
      {stop.io && <p className="tour-io">{stop.io}</p>}
      <div className="tour-controls">
        <button type="button" className="button-secondary" onClick={onBack} disabled={flow.step === null}>Back</button>
        <button type="button" className="button-primary" aria-keyshortcuts="Space" onClick={onNext}>{atEnd ? 'Finish' : 'Continue'} (Space)</button>
      </div>
    </section>
  )
}
