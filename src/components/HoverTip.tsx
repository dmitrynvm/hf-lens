import { useEffect, useLayoutEffect, useRef, useState } from 'react'

/** Gap between a button and its tip, and the tip's least clearance from the viewport's sides. */
const GAP = 6

/**
 * Names the button under the mouse (or under keyboard focus) inside `root`, from its `data-tip`, in a label just
 * under it. Stands in for the native `title` tooltip, which is slow to appear and missing in some embedded browsers;
 * fixed positioning lets it leave the sidebar's scroll box. The text follows the attribute while shown, so Play turns
 * into Pause under the pointer.
 */
export function HoverTip({ root }: { root: HTMLElement | null }) {
  const [target, setTarget] = useState<HTMLElement | null>(null)
  const [text, setText] = useState('')
  const tip = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!root) return
    const tipped = (e: Event) => (e.target instanceof Element ? e.target.closest<HTMLElement>('[data-tip]') : null)
    const over = (e: PointerEvent) => void (e.pointerType === 'mouse' && setTarget(tipped(e)))
    const focus = (e: FocusEvent) => {
      const el = tipped(e)
      if (el?.matches(':focus-visible')) setTarget(el)
    }
    const hide = () => setTarget(null)
    // A click moves focus too: losing it hides only a tip shown for focus, not one still under the mouse.
    const blur = (e: FocusEvent) => setTarget((t) => (t && t === e.target && !t.matches(':hover') ? null : t))
    root.addEventListener('pointerover', over)
    root.addEventListener('pointerleave', hide)
    root.addEventListener('focusin', focus)
    root.addEventListener('focusout', blur)
    return () => {
      root.removeEventListener('pointerover', over)
      root.removeEventListener('pointerleave', hide)
      root.removeEventListener('focusin', focus)
      root.removeEventListener('focusout', blur)
    }
  }, [root])

  useLayoutEffect(() => {
    if (!target) return
    const read = () => setText(target.dataset.tip ?? '')
    read()
    const watch = new MutationObserver(read)
    watch.observe(target, { attributes: true, attributeFilter: ['data-tip'] })
    return () => watch.disconnect()
  }, [target])

  // Centred under the button, kept inside the viewport.
  useLayoutEffect(() => {
    const el = tip.current
    if (!el || !target) return
    const r = target.getBoundingClientRect()
    const w = el.offsetWidth
    el.style.left = `${Math.max(GAP, Math.min(innerWidth - w - GAP, r.left + r.width / 2 - w / 2))}px`
    el.style.top = `${r.bottom + GAP}px`
  }, [target, text])

  if (!target || !text) return null
  return <div ref={tip} className="hover-tip" aria-hidden="true">{text}</div>
}
