import type { Mode } from './types'

export const MODE_LABEL: Record<Mode, string> = {
  SUCCESS: 'Completed',
  ENERGY_DEATH: 'Energy death',
  SLOPE_STALL: 'Slope stall',
  ROCK_BLOCK: 'Rock block',
  TIP_OVER: 'Tip-over',
  COLD_SOAK: 'Cold soak',
  TIMEOUT: 'Timeout',
  WHEEL_FAILURE: 'Wheel failure',
  OVERHEAT: 'Overheat',
  RADIATION_DOSE: 'Radiation dose',
  COMMS_LOSS: 'Comms loss',
  MOTOR_FAILURE: 'Motor failure',
}

export const MODE_CODE: Record<Mode, string> = {
  SUCCESS: 'OK',
  ENERGY_DEATH: 'ED',
  SLOPE_STALL: 'SS',
  ROCK_BLOCK: 'RB',
  TIP_OVER: 'TO',
  COLD_SOAK: 'CS',
  TIMEOUT: 'TM',
  WHEEL_FAILURE: 'WF',
  OVERHEAT: 'OH',
  RADIATION_DOSE: 'RD',
  COMMS_LOSS: 'CL',
  MOTOR_FAILURE: 'MF',
}

export const MODES: Mode[] = ['SUCCESS', 'SLOPE_STALL', 'ROCK_BLOCK', 'ENERGY_DEATH', 'COLD_SOAK', 'TIP_OVER', 'WHEEL_FAILURE', 'MOTOR_FAILURE', 'OVERHEAT', 'RADIATION_DOSE', 'COMMS_LOSS', 'TIMEOUT']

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
  avionics: 'Avionics',
  navigation: 'Navigation',
  steering: 'Steering',
}

export const SOIL_LABEL: Record<string, string> = {
  mars_regolith_nominal: 'Nominal regolith',
  mars_drift_sand: 'Drift sand',
  mars_duricrust: 'Duricrust',
  lunar_regolith: 'Lunar regolith',
}
export const humanize = (s: string) => SOIL_LABEL[s] ?? s.replace(/_/g, ' ').replace(/^\w/, (c) => c.toUpperCase())
export const shortName = (name: string) => name.split(':')[0].replace(/\s*\(.*\)$/, '').replace(/ v\d+$/, '')
/** Synthetic parts carry their recipe in parentheses ("Synthetic motor 8 (motor_a x motor_b, t=0.92)"):
 * show the short name, keep the full one for title=. Real parts keep their notes ("Sojourner body (WEB)"). */
export const partName = (name: string) => name.replace(/\s*\([^()]*\bt=[\d.]+\)\s*$/, '')
