// Proton flux in pfu: particles per cm² per second per steradian.
export const ALERT_PFU = 10 // the level at which NOAA counts a radiation storm (S1)

export type Channel = 'p10' | 'p100' // protons above 10 and above 100 MeV
type Peak = { time: string, pfu: number }
export type Storm = {
  id: string, title: string, spacecraft: string
  source: { url: string, retrieved: string, sha256: string, columns: Record<Channel, string> }
  start: string, stepMinutes: number, onset: string, peak10: Peak, peak100: Peak
  noaa: {
    url: string, retrieved: string, onset: string, peak: string, peakPfu: number
    flare: { label: string, latitude: number, west: number }
  }
} & Record<Channel, (number | null)[]>

export const minutesIn = (storm: Storm) => storm.p10.length * storm.stepMinutes

// The 5-minute average that covers a moment. Null where the archive has no data.
export function sampleAt(storm: Storm, channel: Channel, minute: number) {
  const value = storm[channel][Math.floor(minute / storm.stepMinutes)]
  if (value === undefined) throw new RangeError(`Minute ${minute} is outside the ${storm.title} data`)
  return value
}

export function aboveAlertLevel(storm: Storm, minute: number) {
  const value = sampleAt(storm, 'p10', minute)
  return value !== null && value >= ALERT_PFU
}

// NOAA radiation storm scale: S1 from 10 pfu, one step for each factor of ten, up to S5.
// https://www.spaceweather.gov/noaa-scales-explanation
export function stormLevel(pfu: number) {
  let level = 0
  while (level < 5 && pfu >= ALERT_PFU * 10 ** level) level++
  return level
}
