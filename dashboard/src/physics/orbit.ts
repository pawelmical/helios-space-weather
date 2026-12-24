import { eciToEcf, gstime, json2satrec, propagate, type OMMJsonObject } from 'satellite.js'
import { DEGREE, type Vector } from './field.ts'

const DAY_MS = 86400e3

// Orbital elements in the OMM form published by CelesTrak. Catalogue number 100902 has six
// digits and does not fit the older two-line format.
export type Elements = OMMJsonObject

export function createOrbit(elements: Elements) {
  const satellite = json2satrec(elements)
  if (satellite.error) throw new Error(`${elements.OBJECT_NAME}: unusable orbital elements (SGP4 error ${satellite.error})`)
  return {
    name: elements.OBJECT_NAME,
    id: Number(satellite.satnum),
    minutesPerTurn: 2 * Math.PI / satellite.no,
    // Earth-fixed position in km.
    position(date: Date): Vector {
      const state = propagate(satellite, date)
      if (!state?.position) throw new Error(`${elements.OBJECT_NAME}: no position for ${date.toISOString()}`)
      return eciToEcf(state.position, gstime(date))
    },
  }
}
export type Orbit = ReturnType<typeof createOrbit>

// Turn between the Earth-fixed and the inertial frame, in radians.
export const earthAngle = (date: Date) => gstime(date)

export function toInertial({ x, y, z }: Vector, angle: number): Vector {
  const cosine = Math.cos(angle), sine = Math.sin(angle)
  return { x: x * cosine - y * sine, y: x * sine + y * cosine, z }
}

// Unit vector to the Sun in the inertial frame. Low-precision formula of the Astronomical Almanac,
// good to 0.01° until 2050. sunPos() of satellite.js 6.0.2 is up to 1° off: it mixes degrees and radians.
export function sunDirection(date: Date): Vector {
  const days = (date.getTime() - Date.UTC(2000, 0, 1, 12)) / DAY_MS
  const anomaly = (357.528 + .9856003 * days) * DEGREE
  const longitude = (280.460 + .9856474 * days + 1.915 * Math.sin(anomaly) + .020 * Math.sin(2 * anomaly)) * DEGREE
  const tilt = (23.439 - 4e-7 * days) * DEGREE
  return { x: Math.cos(longitude), y: Math.cos(tilt) * Math.sin(longitude), z: Math.sin(tilt) * Math.sin(longitude) }
}

// A past storm is replayed on today's orbits. It starts on the day of the orbit snapshot at its
// own time of day, so the turn of the Earth agrees with the clock on screen.
export function replayStart(stormStart: Date, snapshot: Date) {
  return new Date(Math.floor(snapshot.getTime() / DAY_MS) * DAY_MS + stormStart.getTime() % DAY_MS)
}
