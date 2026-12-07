/** 16 px control glyphs drawn in the button's text color. */
const ICONS = {
  /** Step one frame back (◀|) and forward (|▶), not skip to an end. */
  back: <><path d="M11 3h2v10h-2z" /><path d="M10 3v10L3 8z" /></>,
  play: <path d="M4 2.5v11L13.5 8z" />,
  pause: <><path d="M4 3h3v10H4z" /><path d="M9 3h3v10H9z" /></>,
  forward: <><path d="M3 3h2v10H3z" /><path d="M6 3v10l7-5z" /></>,
  reset: <><path d="M12.5 9A4.5 4.5 0 1 1 8 3.5" fill="none" stroke="currentColor" strokeWidth="2" /><path d="M8 0.5v6L11.5 3.5z" /></>,
  add: <><path d="M7 2h2v12H7z" /><path d="M2 7h12v2H2z" /></>,
  /** Arrow pointing left into a vertical bar (|←): collapses the sidebar; the toggle turns it 180° to expand. */
  collapse: <path d="M2.75 2.5v11M13.25 8H5.5M9 4.5 5.5 8 9 11.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />,
  download: <><path d="M7 1.5h2v7h2.5L8 12 4.5 8.5H7z" /><path d="M2 13h12v2H2z" /></>,
  /** Theme toggles: light (sun), dark (moon). */
  sun: <><circle cx="8" cy="8" r="3" /><path d="M8 1v2M8 13v2M1 8h2M13 8h2M3.05 3.05l1.41 1.41M11.54 11.54l1.41 1.41M3.05 12.95l1.41-1.41M11.54 4.46l1.41-1.41" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" /></>,
  moon: <path d="M13.5 10.2A6 6 0 0 1 5.8 2.5a6 6 0 1 0 7.7 7.7z" />,
  /** Loop the token's group: two clockwise arrows circling a dot, the group they keep coming back to; `.loop-dot` lets the button show its state there. */
  loop: <><path d="M2.5 8A5.5 5.5 0 0 1 12.76 5.25M13.5 8A5.5 5.5 0 0 1 3.24 10.75" fill="none" stroke="currentColor" strokeWidth="1.6" /><path d="M14.32 4.35 11.2 6.15l2.76 1.18zM1.68 11.65l3.12-1.8-2.76-1.18z" /><circle className="loop-dot" cx="8" cy="8" r="1.75" /></>,
  /** config.json (braces); close (×). */
  config: <path d="M6 2.5h-.75A1.75 1.75 0 0 0 3.5 4.25V6.5L2 8l1.5 1.5v2.25a1.75 1.75 0 0 0 1.75 1.75H6M10 2.5h.75a1.75 1.75 0 0 1 1.75 1.75V6.5L14 8l-1.5 1.5v2.25a1.75 1.75 0 0 1-1.75 1.75H10" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />,
  close: <path d="M3.5 3.5l9 9M12.5 3.5l-9 9" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />,
  /** Compare models: three bars of growing height. */
  compare: <><path d="M2 10h3v4H2z" /><path d="M6.5 6h3v8h-3z" /><path d="M11 2h3v12h-3z" /></>,
}

export function Icon({ name }: { name: keyof typeof ICONS }) {
  return <svg className="button-icon" viewBox="0 0 16 16" width="16" height="16" fill="currentColor" aria-hidden="true">{ICONS[name]}</svg>
}
