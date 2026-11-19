import { useEffect, useRef } from 'react'
import type { ModelEntry } from '../model/config'
import { ConfigView } from './ConfigView'
import { Icon } from './Icon'

/** The model's config.json in a native modal dialog; mounted only while open. Esc, the × button or a click on the backdrop closes it. */
export function ConfigDialog({ model, onClose }: { model: ModelEntry; onClose: () => void }) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const d = ref.current
    if (d && !d.open) d.showModal()
  }, [])
  return (
    <dialog
      ref={ref}
      className="config-dialog"
      aria-label="config.json"
      onClose={onClose}
      onClick={(e) => {
        if (e.target === e.currentTarget) e.currentTarget.close()
      }}
    >
      <button
        type="button"
        className="button-secondary button-icon-only config-dialog-close"
        aria-label="Close config.json"
        title="Close (Esc)"
        onClick={() => ref.current?.close()}
      >
        <Icon name="close" />
      </button>
      <ConfigView model={model} />
    </dialog>
  )
}
