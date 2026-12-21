/* Shared Design Studio labels. */
import type { Proposer, StudioChange } from './types'
import { SLOT_LABEL } from './format'

export const PROPOSER_LABEL: Record<Proposer, string> = { repair: 'Repair', surrogate: 'Surrogate', generative: 'Generative' }

export const changeText = (c: StudioChange | null): string => {
  if (!c) return 'Starting design'
  if (c.kind === 'part') return `${SLOT_LABEL[c.slot] ?? c.slot}: ${c.old_name} → ${c.new_name}`
  const n = c.name === 'drive_speed_frac' ? 'Drive speed' : 'Array tilt'
  return `${n}: ${c.old} → ${c.new}`
}

export const driveWord: Record<string, string> = { pass: 'drove the window', stall: 'stalled', tip: 'tipped', high_centre: 'high-centred' }

