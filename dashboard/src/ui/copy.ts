import type { Storm } from '../physics/flux.ts'
import { stormLevel } from '../physics/flux.ts'
import { canSee } from '../physics/observers.ts'
import type { Summary } from '../replay.ts'
import type { View } from '../scene/camera.ts'

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
const two = (value: number) => String(value).padStart(2, '0')

// All times on the page are UTC.
export const day = (date: Date) => `${date.getUTCDate()} ${MONTHS[date.getUTCMonth()]}`
export const longDay = (date: Date) => `${day(date)} ${date.getUTCFullYear()}`
export const time = (date: Date) => `${two(date.getUTCHours())}:${two(date.getUTCMinutes())}`
export const moment = (date: Date) => `${longDay(date)}, ${time(date)} UTC`

export function duration(minutes: number) {
  const whole = Math.round(minutes)
  if (whole < 60) return `${whole} min`
  if (whole < 48 * 60) return whole % 60 ? `${Math.floor(whole / 60)} h ${whole % 60} min` : `${whole / 60} h`
  return `${Math.floor(whole / 1440)} days`
}

export function pfu(value: number) {
  const rounded = value >= 1000 ? Math.round(value / 100) * 100 : value >= 10 ? Math.round(value) : +value.toFixed(value < 1 ? 2 : 1)
  return `${rounded.toLocaleString('en-US')} pfu`
}

const LEVELS = ['below storm level', 'S1 minor radiation storm', 'S2 moderate radiation storm',
  'S3 strong radiation storm', 'S4 severe radiation storm', 'S5 extreme radiation storm']
export const level = (value: number) => LEVELS[stormLevel(value)]!

// ---- headline ----
export const title = (view: View, live: boolean) =>
  view === 'helios' ? 'Three observers for one solar storm.' : live ? 'Two computers in orbit. The Sun right now.' : 'Two computers in orbit. One solar storm.'

// How fast the replay runs.
export const speed = (minutesPerSecond: number, following: boolean) => following ? 'real time' : `1 s = ${minutesPerSecond} min`

export const CONCEPT = 'Mission concept, not flying yet. Three observers on different sides of the Sun would show where a storm starts and whether its magnetic path is likely to lead to Earth.'
export const TYPICAL_PATH = 'The path drawn here is typical. It does not start at this flare.'

// What happens at a moment of a past storm.
export function story(storm: Storm, now: Date, value: number | null, starcloud: Summary) {
  if (value === null) return 'The archive has no measurement for this moment.'
  const sinceStart = (now.getTime() - Date.parse(storm.onset)) / 60e3
  if (sinceStart < 0) return 'The proton flux is still low. Both satellites fly at about 500 km, one over the poles and one closer to the equator.'
  if (stormLevel(value) === 0) return 'The flux has dropped below storm level.'
  if (now < new Date(storm.peak10.time)) {
    return `Storm level reached ${duration(sinceStart)} ago. Earth’s magnetic field turns the protons away, except around the poles. The peak is still to come.`
  }
  const other = starcloud.passes ? 'Starcloud-1 touches its edge.' : 'Starcloud-1 stays under the shield.'
  return `The storm is past its peak. Suncatcher M1 crosses the open zone twice per orbit. ${other}`
}

export const LIVE_LOADING = 'Asking NOAA for the latest proton measurements.'
export const LIVE_FAILED = 'NOAA’s live proton data is not available right now. The past storms still work.'
export function liveStory(latest: { time: Date, p10: number }, spacecraft: string, now: Date, staleAfter: number) {
  const age = Math.max(0, (now.getTime() - latest.time.getTime()) / 60e3)
  const source = `${spacecraft} measured ${pfu(latest.p10)} at ${time(latest.time)} UTC, ${duration(age)} ago.`
  if (age > staleAfter) return `The live data is late. ${source} The flux right now is not known.`
  return `${source} ${stormLevel(latest.p10) ? 'That is above alert level.' : 'That is below storm level.'}`
}

// ---- satellites ----
const EDGE_MARGIN = 1 // degrees

export function shelter(open: boolean, hot: boolean | null) {
  if (!open) return 'Inside the shelter'
  return hot === null ? 'In the open zone, flux not known' : hot ? 'In the proton stream' : 'In the open zone, no storm'
}
export function nextChange({ open, change }: { open: boolean, change: number | null }) {
  // A first touch of the edge days from now says more about the model than about the satellite.
  if (change === null || change > 1440) return ''
  return open ? `Back in shelter in ${duration(Math.max(1, change))}.` : `Next open-zone pass in ${duration(Math.max(1, change))}.`
}
// The headline of the ride: what the shelter does for Suncatcher M1 at this moment.
export function ride(where: { open: boolean, change: number | null }, hot: boolean | null, snow: boolean) {
  const place = shelter(where.open, hot), next = nextChange(where)
  const line = `Suncatcher M1 is ${place[0]!.toLowerCase()}${place.slice(1)}. ${next}`.trim()
  if (where.open && hot) return snow ? `${line} White dots and lines: protons hitting a camera, illustrative.` : line
  return hot && !where.open ? `${line} Earth’s magnetic field turns the protons away.` : line
}
export function total(summary: Summary, edge: number, live: boolean) {
  const period = live ? 'Last three days' : 'This storm'
  if (summary.passes) {
    const spent = summary.exposedHours < 1.5 ? `${Math.max(1, Math.round(summary.exposedHours * 60))} min` : `${Math.round(summary.exposedHours)} h`
    return `${period}: ${summary.passes} ${summary.passes === 1 ? 'pass' : 'passes'}, about ${spent} exposed.`
  }
  if (!summary.hours) return `${period}: the flux never reached alert level.`
  // The model is not exact enough to say "never" this close to the edge.
  if (summary.highest > edge - EDGE_MARGIN) return `${period}: at the edge of the zone, within ${Math.max(.1, Math.ceil((edge - summary.highest) * 10) / 10).toFixed(1)}°.`
  return `${period}: not exposed.`
}
export const ESTIMATE = 'Model estimate, probably on the high side.'

// ---- observers ----
export function sighting(angle: number | null) {
  if (angle === null) return 'No flare selected'
  if (!canSee(angle)) return 'Cannot see this flare'
  const about = `about ${Math.round(angle)}°`
  return angle > 75 ? `Sees this flare at the edge, ${about}` : `Sees this flare, ${about} off centre`
}
