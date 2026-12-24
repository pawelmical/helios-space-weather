import type { Series } from '../physics/flux.ts'

export const LIVE_SOURCE = 'https://services.swpc.noaa.gov/json/goes/primary/integral-protons-3-day.json'
export const STALE_MINUTES = 30
const STEP = 5, MINUTE_MS = 60e3

export type FeedEntry = { time_tag: string, satellite: number, flux: number, energy: string }
export type Measurement = { time: Date, p10: number, p100: number | null }
export type Live = { series: Series, latest: Measurement }

const CHANNELS = { '>=10 MeV': 'p10', '>=100 MeV': 'p100' } as const

// Put the NOAA feed on an even 5-minute grid that ends now. Missing samples stay null.
export function parseFeed(feed: FeedEntry[], now: Date): Live {
  const wanted = feed.filter(entry => entry.energy in CHANNELS && Number.isFinite(entry.flux))
  const times = wanted.filter(entry => entry.energy === '>=10 MeV').map(entry => Date.parse(entry.time_tag))
  if (!times.length) throw new Error('The NOAA feed has no protons above 10 MeV')
  const start = Math.min(...times), last = Math.max(...times)
  const length = Math.floor((Math.max(now.getTime(), last) - start) / (STEP * MINUTE_MS)) + 1
  const series: Series = {
    title: 'Live now', spacecraft: `GOES-${wanted.at(-1)!.satellite}`, start: new Date(start).toISOString(), stepMinutes: STEP,
    p10: Array<number | null>(length).fill(null), p100: Array<number | null>(length).fill(null),
  }
  for (const { time_tag, energy, flux } of wanted) {
    const index = Math.round((Date.parse(time_tag) - start) / (STEP * MINUTE_MS))
    if (index >= 0 && index < length) series[CHANNELS[energy as keyof typeof CHANNELS]][index] = flux
  }
  const index = Math.round((last - start) / (STEP * MINUTE_MS))
  return { series, latest: { time: new Date(last), p10: series.p10[index]!, p100: series.p100[index] ?? null } }
}

export async function readLive(now: Date) {
  const response = await fetch(LIVE_SOURCE, { signal: AbortSignal.timeout(20e3) })
  if (!response.ok) throw new Error(`NOAA: HTTP ${response.status}`)
  return parseFeed(await response.json(), now)
}
