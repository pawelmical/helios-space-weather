import { DEGREE } from './field.ts'

// The HELIOS concept: three observers that do not fly yet. Longitudes are heliographic,
// measured from the Sun-Earth line, west positive.
export const OBSERVERS = [
  { id: 'l1', name: 'L1', west: 0 },
  { id: 'l4', name: 'L4', west: 60 },
  { id: 'l5', name: 'L5', west: -60 },
] as const
export type ObserverId = typeof OBSERVERS[number]['id']

// Angle between a flare site and the direction to an observer. Beyond 90° the site is hidden.
// Every observer is placed in the plane of the Sun's equator. The real tilt, up to 7.25°,
// is left out, so the angles are approximate.
export function viewingAngle(flare: { latitude: number, west: number }, observerWest: number) {
  return Math.acos(Math.cos(flare.latitude * DEGREE) * Math.cos((flare.west - observerWest) * DEGREE)) / DEGREE
}
export const canSee = (angle: number) => angle < 90

const AU_KM = 149597870.7
const SUN_TURN = 2 * Math.PI / (25.38 * 86400) // radians per second, sidereal (Carrington)

// Heliographic longitude, west of Earth, of the Parker spiral that ends at Earth, at a distance
// from the Sun in au. Assumes a steady solar wind.
export function spiralWest(au: number, windKmS: number) {
  return SUN_TURN * (1 - au) * AU_KM / windKmS / DEGREE
}
