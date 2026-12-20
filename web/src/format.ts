import type { Mode } from './types'

export const MODE_LABEL: Record<Mode, string> = {
  SUCCESS: 'Completed',
  ENERGY_DEATH: 'Energy death',
  SLOPE_STALL: 'Slope stall',
  ROCK_BLOCK: 'Rock block',
  TIP_OVER: 'Tip-over',
  COLD_SOAK: 'Cold soak',
  TIMEOUT: 'Timeout',
}

export const MODE_CODE: Record<Mode, string> = {
  SUCCESS: 'OK',
  ENERGY_DEATH: 'ED',
  SLOPE_STALL: 'SS',
  ROCK_BLOCK: 'RB',
  TIP_OVER: 'TO',
  COLD_SOAK: 'CS',
  TIMEOUT: 'TM',
}

export const MODES: Mode[] = ['SUCCESS', 'SLOPE_STALL', 'ROCK_BLOCK', 'ENERGY_DEATH', 'COLD_SOAK', 'TIP_OVER', 'TIMEOUT']

export const fmt = (v: number, d = 2) => v.toFixed(d)
export const kg = (v: number) => (v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2))
export const short = (h: string) => h.slice(0, 8)

export const SLOT_LABEL: Record<string, string> = {
  chassis: 'Chassis',
  suspension: 'Suspension',
  wheel: 'Wheels',
  motor: 'Drive motors',
  battery: 'Battery',
  power: 'Power source',
  mast: 'Mast',
  arm: 'Arm',
  heater: 'Heater',
  comms: 'Comms',
}
