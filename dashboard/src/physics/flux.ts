// Proton flux in pfu: particles per cm² per second per steradian.
export const ALERT_PFU = 10 // the level at which NOAA counts a radiation storm (S1)

export type Channel = 'p10' | 'p100' // protons above 10 and above 100 MeV
type Peak = { time: string, pfu: number }
// A run of 5-minute averages, from an archive file or from the live feed. Null means no data.
export type Series = { title: string, spacecraft: string, start: string, stepMinutes: number } & Record<Channel, (number | null)[]>
export type Storm = Series & {
  id: string
  source: { url: string, retrieved: string, sha256: string, columns: Record<Channel, string> }
  onset: string, peak10: Peak, peak100: Peak
  noaa: {
    url: string, retrieved: string, onset: string, peak: string, peakPfu: number
    flare: { label: string, latitude: number, west: number }
  }
}

export const minutesIn = (series: Series) => series.p10.length * series.stepMinutes

// The 5-minute average that covers a moment. Null where the archive has no data.
export function sampleAt(series: Series, channel: Channel, minute: number) {
  const value = series[channel][Math.floor(minute / series.stepMinutes)]
  if (value === undefined) throw new RangeError(`Minute ${minute} is outside the ${series.title} data`)
  return value
}

export function aboveAlertLevel(series: Series, minute: number) {
  const value = sampleAt(series, 'p10', minute)
  return value !== null && value >= ALERT_PFU
}

// NOAA radiation storm scale: S1 from 10 pfu, one step for each factor of ten, up to S5.
// https://www.spaceweather.gov/noaa-scales-explanation
export function stormLevel(pfu: number) {
  let level = 0
  while (level < 5 && pfu >= ALERT_PFU * 10 ** level) level++
  return level
}
