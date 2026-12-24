import { geomagneticPole, invariantLatitude } from './field.ts'
import type { Orbit } from './orbit.ts'

// Invariant latitude of a satellite at even steps from a start date.
export function latitudeTrack(orbit: Orbit, start: Date, steps: number, stepSeconds: number) {
  const pole = geomagneticPole(start)
  return Float64Array.from({ length: steps }, (_, i) =>
    invariantLatitude(orbit.position(new Date(start.getTime() + i * stepSeconds * 1000)), pole))
}

// Time spent beyond the shelter edge while a condition holds, and the number of separate passes.
export function measureExposure(
  track: Float64Array, stepSeconds: number, edge: number, during: (seconds: number) => boolean = () => true,
) {
  let considered = 0, exposed = 0, passes = 0, before = false
  track.forEach((latitude, i) => {
    const counts = during(i * stepSeconds), open = counts && latitude > edge
    if (counts) considered++
    if (open) exposed++
    if (open && !before) passes++
    before = open
  })
  const hours = (count: number) => count * stepSeconds / 3600
  return { hours: hours(considered), exposedHours: hours(exposed), passes, share: considered ? exposed / considered : 0 }
}
