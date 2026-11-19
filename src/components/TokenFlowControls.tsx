import { useEffect, useRef, type Dispatch, type SetStateAction } from 'react'
import { advanceFlow, restartFlow, retreatFlow, togglePlay, type FlowState } from '../flow'
import type { GptOssConfig } from '../model/config'
import { Icon } from './Icon'

interface Props {
  flow: FlowState
  setFlow: Dispatch<SetStateAction<FlowState>>
  config: GptOssConfig
}

export function TokenFlowControls({ flow, setFlow, config: c }: Props) {
  const numLayers = c.num_hidden_layers
  const step = flow.step
  const done = step !== null && step >= numLayers
  // Space anywhere plays/pauses, as in capalo; inside the main window it always does, whatever has focus there. Ignored in
  // text fields (a range slider is not one), and outside the main window on a button or link reached by keyboard (Space
  // activates it); after a mouse click the focused button does not count. Enter (reset) follows the same rule as Space
  // outside the main window. A handled key's keyup is cancelled too: some browsers click the focused button on keyup,
  // which would toggle a second time and undo the press.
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
  useEffect(() => {
    let handled = false
    const onKey = (e: KeyboardEvent) => {
      if ((e.code !== 'Space' && e.key !== 'Enter') || e.repeat || e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return
      const t = e.target as HTMLElement | null
      if (t?.closest('input:not([type="range"]), textarea, [contenteditable]')) return
      if (t?.closest('dialog')) return
      const mainSpace = e.code === 'Space' && !!t?.closest('main')
      if (!mainSpace && t?.closest('button, a[href], summary, label, [role="button"]') && !pointerFocus.current) return
      e.preventDefault() // no page scroll, no click on the mouse-focused button or select
      handled = true
      if (e.key === 'Enter') {
        setFlow(restartFlow)
      } else {
        setFlow((f) => togglePlay(f, numLayers))
      }
    }
    const onKeyUp = (e: KeyboardEvent) => {
      if (!handled || (e.code !== 'Space' && e.key !== 'Enter')) return
      handled = false
      e.preventDefault()
    }
    window.addEventListener('keydown', onKey)
    window.addEventListener('keyup', onKeyUp)
    return () => {
      window.removeEventListener('keydown', onKey)
      window.removeEventListener('keyup', onKeyUp)
    }
  }, [setFlow, numLayers])

  return (
    <div className="form-actions-group" role="group" aria-label="Token flow">
      <button
        type="button"
        className="button-secondary button-icon-only"
        aria-label="Step back"
        data-tip="Step back"
        onClick={() => setFlow(retreatFlow)}
        disabled={step === null || step <= -1}
      >
        <Icon name="back" />
      </button>
      <button
        type="button"
        className="button-primary button-icon-only"
        aria-keyshortcuts="Space"
        aria-label={flow.playing ? 'Pause' : done ? 'Replay' : 'Play'}
        data-tip={`${flow.playing ? 'Pause' : done ? 'Replay' : 'Play'} (Space)`}
        onClick={() => setFlow((f) => togglePlay(f, numLayers))}
      >
        <Icon name={flow.playing ? 'pause' : 'play'} />
      </button>
      <button
        type="button"
        className="button-secondary button-icon-only"
        aria-label="Step forward"
        data-tip="Step forward"
        onClick={() => setFlow((f) => ({ ...advanceFlow(f, numLayers), playing: false }))}
        disabled={done}
      >
        <Icon name="forward" />
      </button>
      <button
        type="button"
        className="button-secondary button-icon-only"
        aria-keyshortcuts="Enter"
        aria-label="Reset"
        data-tip="Reset (Enter)"
        onClick={() => setFlow(restartFlow)}
      >
        <Icon name="reset" />
      </button>
    </div>
  )
}
