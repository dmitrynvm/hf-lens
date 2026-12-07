import { useEffect, useLayoutEffect, useRef, useState, type Dispatch, type SetStateAction } from 'react'
import { nudgeFlow, restartFlow, togglePlay, type BeatCount, type FlowState, type StageEnds } from '../flow'
import { commandAria, commandTip, isCommand } from '../keys'
import type { GptOssConfig } from '../model/config'
import { HoverTip } from './HoverTip'
import { Icon } from './Icon'

interface Props {
  flow: FlowState
  setFlow: Dispatch<SetStateAction<FlowState>>
  config: GptOssConfig
  /** Beats of a flow step's path. */
  beatsOf: BeatCount
  /** Beats lighting each flow step's inspector steps. */
  stageEnds: StageEnds
  /** Playback repeats the token's group instead of moving on. */
  loop: boolean
  setLoop: Dispatch<SetStateAction<boolean>>
  /** In the tour, Space continues it instead of playing. */
  onSpace?: () => void
}

export function TokenFlowControls({ flow, setFlow, config: c, beatsOf, stageEnds, loop, setLoop, onSpace }: Props) {
  const numLayers = c.num_hidden_layers
  const step = flow.step
  const atEnd = step !== null && step >= numLayers
  const done = atEnd && flow.beat >= beatsOf(numLayers)
  // Vim-style keys: h and l step one inspector step back or forward (held, they keep stepping), Space plays/pauses.
  // Space anywhere, as in capalo; inside the main window it always does, whatever has focus there. Ignored in text
  // fields (a range slider is not one), and outside the main window on a button or link reached by keyboard (Space
  // activates it); after a mouse click the focused button does not count. A handled Space's keyup is cancelled too: some
  // browsers click the focused button on keyup, which would toggle a second time and undo the press. The letter keys
  // work anywhere except in a text field, select or dialog. Cmd/Ctrl+R resets and Cmd/Ctrl+L toggles Loop (repeat)
  // everywhere, in place of the browser's reload and address bar, held keys included.
  const pointerFocus = useRef(false)
  useEffect(() => {
    const onPointer = () => void (pointerFocus.current = true)
    const onTab = (e: KeyboardEvent) => void (e.key === 'Tab' && (pointerFocus.current = false))
    window.addEventListener('pointerdown', onPointer, true)
    window.addEventListener('keydown', onTab, true)
    return () => {
      window.removeEventListener('pointerdown', onPointer, true)
      window.removeEventListener('keydown', onTab, true)
    }
  }, [])
  // Read through a ref, so a new callback each render does not re-register the key handlers between a Space's keydown
  // and its keyup (the keyup would then go uncancelled).
  const space = useRef(onSpace)
  useLayoutEffect(() => void (space.current = onSpace))
  useEffect(() => {
    let handled = false
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null
      if (isCommand(e, 'KeyR') || isCommand(e, 'KeyL')) {
        e.preventDefault()
        if (e.repeat) return
        if (e.code === 'KeyR') setFlow(restartFlow)
        else setLoop((l) => !l)
        return
      }
      if (e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return
      const nudge = e.code === 'KeyH' ? -1 : e.code === 'KeyL' ? 1 : 0
      if (nudge) {
        if (t?.closest('input:not([type="range"]), textarea, select, [contenteditable], dialog')) return
        e.preventDefault()
        setFlow((f) => nudgeFlow(f, nudge, numLayers, stageEnds))
        return
      }
      if (e.code !== 'Space' || e.repeat) return
      if (t?.closest('input:not([type="range"]), textarea, [contenteditable]')) return
      if (t?.closest('dialog')) return
      if (!t?.closest('main') && t?.closest('button, a[href], summary, label, [role="button"]') && !pointerFocus.current) return
      e.preventDefault() // no page scroll, no click on the mouse-focused button or select
      handled = true
      if (space.current) space.current()
      else setFlow((f) => togglePlay(f, numLayers, beatsOf, loop))
    }
    const onKeyUp = (e: KeyboardEvent) => {
      if (!handled || e.code !== 'Space') return
      handled = false
      e.preventDefault()
    }
    window.addEventListener('keydown', onKey)
    window.addEventListener('keyup', onKeyUp)
    return () => {
      window.removeEventListener('keydown', onKey)
      window.removeEventListener('keyup', onKeyUp)
    }
  }, [setFlow, setLoop, numLayers, beatsOf, stageEnds, loop])

  const [root, setRoot] = useState<HTMLDivElement | null>(null)
  return (
    <div className="timeline-transport" role="group" aria-label="Token flow" ref={setRoot}>
      <button
        type="button"
        className="button-secondary button-icon-only"
        aria-keyshortcuts={commandAria('R')}
        aria-label="Reset"
        data-tip={`Reset (${commandTip('R')})`}
        onClick={() => setFlow(restartFlow)}
      >
        <Icon name="reset" />
      </button>
      <div className="transport-steps">
        <button
          type="button"
          className="button-secondary button-icon-only"
          aria-label="Previous op"
          aria-keyshortcuts="h"
          data-tip="Previous op (h)"
          onClick={() => setFlow((f) => nudgeFlow(f, -1, numLayers, stageEnds))}
          disabled={step === null || (step === -1 && flow.beat <= stageEnds(-1)[0])}
        >
          <Icon name="back" />
        </button>
        <button
          type="button"
          className="button-secondary button-icon-only play-button"
          aria-keyshortcuts="Space"
          aria-label={flow.playing ? 'Pause' : done ? 'Replay' : 'Play'}
          data-tip={`${flow.playing ? 'Pause' : done ? 'Replay' : 'Play'} (Space)`}
          onClick={() => setFlow((f) => togglePlay(f, numLayers, beatsOf, loop))}
        >
          <Icon name={flow.playing ? 'pause' : 'play'} />
        </button>
        <button
          type="button"
          className="button-secondary button-icon-only"
          aria-label="Next op"
          aria-keyshortcuts="l"
          data-tip="Next op (l)"
          onClick={() => setFlow((f) => nudgeFlow(f, 1, numLayers, stageEnds))}
          disabled={done}
        >
          <Icon name="forward" />
        </button>
      </div>
      <button
        type="button"
        className="button-secondary button-icon-only loop-toggle"
        aria-keyshortcuts={commandAria('L')}
        aria-label="Loop"
        aria-pressed={loop}
        data-tip={`Loop (${commandTip('L')})`}
        onClick={() => setLoop((l) => !l)}
      >
        <Icon name="loop" />
      </button>
      <HoverTip root={root} />
    </div>
  )
}
