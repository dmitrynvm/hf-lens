/** Apple platforms name the command modifier ⌘ (Meta), the rest Ctrl. */
const APPLE = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform)

/**
 * The app's command chords, Cmd/Ctrl + a key (`code`, e.g. 'KeyR'), with no Shift or Alt. Either modifier counts on every
 * platform; the labels name the platform's own.
 */
export const isCommand = (e: KeyboardEvent, code: string) => e.code === code && (e.metaKey || e.ctrlKey) && !e.altKey && !e.shiftKey

/** A command chord as a tooltip names it: ⌘R, Ctrl+R. */
export const commandTip = (key: string) => (APPLE ? `⌘${key}` : `Ctrl+${key}`)

/** A command chord for aria-keyshortcuts: Meta+R, Control+R. */
export const commandAria = (key: string) => `${APPLE ? 'Meta' : 'Control'}+${key}`
