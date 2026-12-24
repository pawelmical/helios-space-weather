import { latitudeTrack, measureExposure } from './physics/exposure.ts'
import { aboveAlertLevel, minutesIn, type Series } from './physics/flux.ts'
import type { Orbit } from './physics/orbit.ts'

const STEP = 20 // seconds between positions
const LOOKAHEAD = 240 // minutes past the end, so the next change is known until the last moment

export type Flight = { orbit: Orbit, track: Float64Array }
// Proton data on its own clock, flown by satellites on theirs. For live data the two are the same.
export type Replay = { series: Series, start: Date, orbitStart: Date, minutes: number, flights: Flight[] }

export function createReplay(series: Series, orbits: Orbit[], orbitStart: Date): Replay {
  const minutes = minutesIn(series)
  return {
    series, start: new Date(series.start), orbitStart, minutes,
    flights: orbits.map(orbit => ({ orbit, track: latitudeTrack(orbit, orbitStart, (minutes + LOOKAHEAD) * 60 / STEP, STEP) })),
  }
}

const within = (replay: Replay, flight: Flight) => flight.track.subarray(0, replay.minutes * 60 / STEP)

export function summarize(replay: Replay, flight: Flight, edge: number) {
  const track = within(replay, flight)
  return {
    ...measureExposure(track, STEP, edge, seconds => aboveAlertLevel(replay.series, seconds / 60)),
    highest: track.reduce((top, latitude) => Math.max(top, latitude), 0),
  }
}
export type Summary = ReturnType<typeof summarize>

// Stretches of time beyond the shelter edge, in minutes from the start.
export function openings(replay: Replay, flight: Flight, edge: number) {
  const found: { from: number, to: number }[] = []
  let open = false
  within(replay, flight).forEach((latitude, i) => {
    const minute = i * STEP / 60
    if (latitude > edge) {
      if (open) found.at(-1)!.to = minute + STEP / 60
      else found.push({ from: minute, to: minute + STEP / 60 })
    }
    open = latitude > edge
  })
  return found
}

// Whether a satellite is beyond the edge at a moment, and minutes until that changes.
// Null when nothing changes in the calculated time.
export function shelterAt(flight: Flight, minute: number, edge: number) {
  const { track } = flight, now = Math.min(track.length - 1, Math.max(0, Math.floor(minute * 60 / STEP)))
  const open = track[now]! > edge
  let next = now + 1
  while (next < track.length && track[next]! > edge === open) next++
  return { open, change: next < track.length ? (next - now) * STEP / 60 : null }
}
