/** 16 px control glyphs drawn in the button's text color. */
const ICONS = {
  back: <><path d="M3 3h2v10H3z" /><path d="M13 3v10L6 8z" /></>,
  play: <path d="M4 2.5v11L13.5 8z" />,
  pause: <><path d="M4 3h3v10H4z" /><path d="M9 3h3v10H9z" /></>,
  forward: <><path d="M11 3h2v10h-2z" /><path d="M3 3v10l7-5z" /></>,
  reset: <><path d="M12.5 9A4.5 4.5 0 1 1 8 3.5" fill="none" stroke="currentColor" strokeWidth="2" /><path d="M8 0.5v6L11.5 3.5z" /></>,
  add: <><path d="M7 2h2v12H7z" /><path d="M2 7h12v2H2z" /></>,
  /** Arrow pointing left into a vertical bar (|←): collapses the sidebar; the toggle turns it 180° to expand. */
  collapse: <path d="M2.75 2.5v11M13.25 8H5.5M9 4.5 5.5 8 9 11.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />,
  download: <><path d="M7 1.5h2v7h2.5L8 12 4.5 8.5H7z" /><path d="M2 13h12v2H2z" /></>,
  /** Theme toggles: light (sun), dark (moon). */
  sun: <><circle cx="8" cy="8" r="3" /><path d="M8 1v2M8 13v2M1 8h2M13 8h2M3.05 3.05l1.41 1.41M11.54 11.54l1.41 1.41M3.05 12.95l1.41-1.41M11.54 4.46l1.41-1.41" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" /></>,
  moon: <path d="M13.5 10.2A6 6 0 0 1 5.8 2.5a6 6 0 1 0 7.7 7.7z" />,
  /** Diagram mode toggles: network (every block along the stream), layer (one block, magnified). */
  network: <><path d="M0.5 7.25h15v1.5H0.5z" /><path d="M1.25 4.5h2.5v7h-2.5zM6.75 4.5h2.5v7h-2.5zM12.25 4.5h2.5v7h-2.5z" /></>,
  layer: <><path d="M0.5 7.25h15v1.5H0.5z" /><path d="M4.5 2.5h7v11h-7z" /></>,
  /** config.json (braces); close (×). */
  config: <path d="M6 2.5h-.75A1.75 1.75 0 0 0 3.5 4.25V6.5L2 8l1.5 1.5v2.25a1.75 1.75 0 0 0 1.75 1.75H6M10 2.5h.75a1.75 1.75 0 0 1 1.75 1.75V6.5L14 8l-1.5 1.5v2.25a1.75 1.75 0 0 1-1.75 1.75H10" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />,
  close: <path d="M3.5 3.5l9 9M12.5 3.5l-9 9" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />,
}

export function Icon({ name }: { name: keyof typeof ICONS }) {
  return <svg className="button-icon" viewBox="0 0 16 16" width="16" height="16" fill="currentColor" aria-hidden="true">{ICONS[name]}</svg>
}
