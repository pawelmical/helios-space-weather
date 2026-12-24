import { ALERT_PFU, type Channel, type Series } from '../physics/flux.ts'

export const FLOOR = -1, CEILING = 5 // powers of ten in pfu, the range of the timeline

// Height of a flux on the logarithmic scale, 0 at the bottom of the plot and 1 at the top.
export function heightOf(pfu: number) {
  const power = Math.log10(Math.max(10 ** FLOOR, pfu))
  return Math.min(1, (power - FLOOR) / (CEILING - FLOOR))
}

// The drawn curve joins the middles of the 5-minute averages with straight lines. This is its
// height between them. Null next to a gap in the data.
export function curveAt(series: Series, channel: Channel, minute: number) {
  const values = series[channel], place = Math.min(values.length - 1, Math.max(0, minute / series.stepMinutes - .5))
  const before = values[Math.floor(place)], after = values[Math.ceil(place)]
  if (before == null || after == null) return null
  return heightOf(before) + (heightOf(after) - heightOf(before)) * (place % 1)
}

export type Tooth = { points: { minute: number, height: number }[], hot: boolean }

// One tooth for each pass beyond the shelter edge. Its top is the measured curve itself, cut out
// between the minutes of the pass. Nothing is drawn where there is no data.
export function comb(series: Series, passes: { from: number, to: number }[]): Tooth[] {
  const last = series.p10.length * series.stepMinutes
  return passes.flatMap(({ from, to }) => {
    const minutes = [from]
    for (let i = Math.ceil(from / series.stepMinutes - .5); (i + .5) * series.stepMinutes < Math.min(to, last); i++) {
      if ((i + .5) * series.stepMinutes > from) minutes.push((i + .5) * series.stepMinutes)
    }
    minutes.push(Math.min(to, last))
    const teeth: Tooth[] = []
    let points: Tooth['points'] = []
    const close = () => {
      if (points.length > 1) teeth.push({ points, hot: Math.max(...points.map(({ height }) => height)) >= heightOf(ALERT_PFU) })
      points = []
    }
    for (const minute of minutes) {
      const height = curveAt(series, 'p10', minute)
      if (height === null) close()
      else points.push({ minute, height })
    }
    close()
    return teeth
  })
}
