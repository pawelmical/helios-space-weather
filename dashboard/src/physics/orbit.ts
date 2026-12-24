import { eciToEcf, gstime, json2satrec, propagate, type OMMJsonObject } from 'satellite.js'
import type { Vector } from './field.ts'

// Orbital elements in the OMM form published by CelesTrak. Catalogue number 100902 has six
// digits and does not fit the older two-line format.
export type Elements = OMMJsonObject

export function createOrbit(elements: Elements) {
  const satellite = json2satrec(elements)
  if (satellite.error) throw new Error(`${elements.OBJECT_NAME}: unusable orbital elements (SGP4 error ${satellite.error})`)
  return {
    name: elements.OBJECT_NAME,
    id: Number(satellite.satnum),
    // Earth-fixed position in km.
    position(date: Date): Vector {
      const state = propagate(satellite, date)
      if (!state?.position) throw new Error(`${elements.OBJECT_NAME}: no position for ${date.toISOString()}`)
      return eciToEcf(state.position, gstime(date))
    },
  }
}
export type Orbit = ReturnType<typeof createOrbit>

const DAY_MS = 86400e3

// A past storm is replayed on today's orbits. It starts on the day of the orbit snapshot at its
// own time of day, so the turn of the Earth agrees with the clock on screen.
export function replayStart(stormStart: Date, snapshot: Date) {
  return new Date(Math.floor(snapshot.getTime() / DAY_MS) * DAY_MS + stormStart.getTime() % DAY_MS)
}
