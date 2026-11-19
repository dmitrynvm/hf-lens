/** A cloud in `currentColor` with "LLM" cut through it, so the band shows through the letters. */
export function Logo() {
  return (
    <svg className="logo" viewBox="3 3 42 27" width="40" height="26" role="img" aria-label="hf-lens">
      <mask id="logo-cut">
        <rect width="48" height="32" fill="#fff" />
        <text className="logo-text" x="24" y="27" textAnchor="middle" fill="#000">LLM</text>
      </mask>
      <g fill="currentColor" mask="url(#logo-cut)">
        <circle cx="12" cy="21" r="9" />
        <circle cx="24" cy="14" r="11" />
        <circle cx="36" cy="21" r="9" />
        <rect x="12" y="21" width="24" height="9" />
      </g>
    </svg>
  )
}
