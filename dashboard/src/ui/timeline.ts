import { ALERT_PFU, sampleAt, type Channel } from '../physics/flux.ts'
import { openings, type Replay } from '../replay.ts'
import { day, level, moment, pfu } from './copy.ts'
import { el } from './dom.ts'

const NS = 'http://www.w3.org/2000/svg'
const FLOOR = -1, CEILING = 5 // powers of ten in pfu
const TOP = 10, AXIS = 22, STRIP = 14, STRIP_GAP = 6
const SATELLITES = ['Suncatcher M1', 'Starcloud-1']
const WIDE = 640 // px, room for names beside the plot

function svg(tag: string, attributes: Record<string, string | number>, text = '') {
  const node = document.createElementNS(NS, tag)
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, String(value))
  if (text) node.textContent = text
  return node
}

// Proton flux over time with one strip of polar passes per satellite. The range input carries the
// keyboard and the screen reader, the pointer works on the whole plot.
export function createTimeline(host: HTMLElement, seek: (minute: number) => void) {
  const chart = svg('svg', { 'aria-hidden': 'true' }) as SVGSVGElement
  const head = el('div', { class: 'head' }), hint = el('div', { class: 'hint', 'aria-hidden': 'true' })
  const input = el('input', { type: 'range', min: '0', step: '5', 'aria-label': 'Time in the replay' })
  hint.hidden = true
  host.replaceChildren(chart, head, input, hint)

  let replay: Replay | undefined, edge = 60, left = 0, width = 0
  const x = (minute: number) => left + Math.min(1, minute / replay!.minutes) * (width - left)

  function draw() {
    width = host.clientWidth
    const height = host.clientHeight
    if (!replay || !width) return chart.replaceChildren()
    const { series, start, minutes } = replay, wide = width >= WIDE
    left = wide ? 118 : 0
    const bottom = height - AXIS - 2 * (STRIP + STRIP_GAP) - 4
    const y = (value: number) => {
      const power = Math.min(CEILING, Math.max(FLOOR, Math.log10(Math.max(1e-9, value))))
      return bottom - (power - FLOOR) / (CEILING - FLOOR) * (bottom - TOP)
    }
    chart.setAttribute('viewBox', `0 0 ${width} ${height}`)
    chart.replaceChildren(svg('defs', {}))
    const fade = svg('linearGradient', { id: 'fade', x1: 0, x2: 0, y1: 0, y2: 1 })
    fade.append(svg('stop', { offset: 0, class: 'fade-top' }), svg('stop', { offset: 1, class: 'fade-bottom' }))
    chart.firstChild!.appendChild(fade)

    for (const [value, name] of [[ALERT_PFU, '10, alert level'], [1000, '1,000'], [1e5, '100,000 pfu']] as const) {
      const line = y(value)
      chart.append(svg('line', { x1: left, x2: width, y1: line, y2: line, class: value === ALERT_PFU ? 'grid alert' : 'grid' }),
        svg('text', { x: wide ? 0 : 2, y: wide ? line + 4 : line + (value === 1e5 ? 14 : -5), class: 'tick' }, name))
    }
    // Days begin at midnight UTC.
    const first = Math.ceil(start.getTime() / 86400e3) * 86400e3
    for (let at = first; at < start.getTime() + minutes * 60e3; at += 86400e3) {
      const place = x((at - start.getTime()) / 60e3)
      chart.append(svg('line', { x1: place, x2: place, y1: bottom, y2: height - 2, class: 'grid' }))
      if (place < width - 50) chart.append(svg('text', { x: place + 6, y: height - 6, class: 'tick' }, day(new Date(at))))
    }

    const curve = (channel: Channel) => {
      const runs: string[][] = [[]]
      series[channel].forEach((value, i) => {
        if (value === null) return void (runs.at(-1)!.length && runs.push([]))
        runs.at(-1)!.push(`${x((i + .5) * series.stepMinutes).toFixed(1)} ${y(value).toFixed(1)}`)
      })
      return runs.filter(run => run.length > 1)
    }
    const line = (runs: string[][]) => runs.map(run => 'M' + run.join('L')).join('')
    const main = curve('p10')
    const area = main.map(run => `M${run[0]!.split(' ')[0]} ${bottom}L${run.join('L')}L${run.at(-1)!.split(' ')[0]} ${bottom}Z`).join('')
    chart.append(svg('path', { d: area, fill: 'url(#fade)' }), svg('path', { d: line(curve('p100')), class: 'curve p100' }),
      svg('path', { d: line(main), class: 'curve p10' }))
    const spot = Math.round(series.p10.length * .86), of = (channel: Channel) => y(series[channel].slice(spot).find(value => value !== null) ?? .1)
    const lower = Math.min(bottom - 4, Math.max(of('p100') - 9, of('p10') + 15)), upper = Math.max(TOP + 12, Math.min(of('p10') - 13, lower - 16))
    chart.append(svg('text', { x: x(spot * series.stepMinutes), y: upper, class: 'name p10' }, 'above 10 MeV'),
      svg('text', { x: x(spot * series.stepMinutes), y: lower, class: 'name p100' }, 'above 100 MeV'))

    replay.flights.forEach((flight, i) => {
      const row = bottom + 6 + i * (STRIP + STRIP_GAP)
      chart.append(svg('rect', { x: left, y: row, width: width - left, height: STRIP, class: 'strip' }))
      for (const { from, to } of openings(replay!, flight, edge)) {
        const value = sampleAt(series, 'p10', Math.min(minutes - 1, (from + to) / 2)) ?? 0, hot = value >= ALERT_PFU
        chart.append(svg('rect', {
          x: x(from).toFixed(1), y: row, width: Math.max(1, x(to) - x(from)).toFixed(1), height: STRIP, class: hot ? 'pass hot' : 'pass',
          opacity: hot ? (.35 + .65 * Math.min(1, Math.log10(value) / 4)).toFixed(2) : 1,
        }))
      }
      chart.append(svg('text', { x: wide ? 0 : 4, y: row + 11, class: wide ? 'satellite' : 'satellite inside' }, SATELLITES[i]))
    })
    input.style.left = head.style.left = `${left}px`
    input.style.width = `${width - left}px`
    head.style.height = `${height - AXIS}px`
  }

  const minuteAt = (event: PointerEvent) => {
    const share = (event.clientX - host.getBoundingClientRect().left - left) / (width - left)
    return Math.min(1, Math.max(0, share)) * replay!.minutes
  }
  function explain(event: PointerEvent) {
    if (!replay || event.pointerType !== 'mouse') return
    const minute = Math.min(replay.minutes - 1, minuteAt(event)), place = x(minute)
    const values = (['p10', 'p100'] as const).map(channel => sampleAt(replay!.series, channel, minute))
    const shown = (value: number | null) => value === null ? 'no data' : pfu(value)
    hint.replaceChildren(moment(new Date(replay.start.getTime() + minute * 60e3)),
      el('br'), `above 10 MeV: ${shown(values[0]!)}`, el('br'), `above 100 MeV: ${shown(values[1]!)}`)
    hint.hidden = false
    hint.style.left = `${Math.min(width - hint.offsetWidth, Math.max(0, place + (place > width - 230 ? -hint.offsetWidth - 12 : 12)))}px`
  }
  host.addEventListener('pointerdown', event => {
    if (event.button || !event.isPrimary || !replay) return
    host.setPointerCapture(event.pointerId)
    seek(minuteAt(event))
  })
  host.addEventListener('pointermove', event => {
    if (replay && host.hasPointerCapture(event.pointerId)) seek(minuteAt(event))
    explain(event)
  })
  host.addEventListener('pointerleave', () => { hint.hidden = true })
  input.addEventListener('input', () => seek(Number(input.value)))
  new ResizeObserver(draw).observe(host)

  return {
    show(next: Replay | undefined, nextEdge: number) {
      replay = next
      edge = nextEdge
      input.disabled = !replay
      head.hidden = !replay
      if (replay) input.max = String(replay.minutes)
      draw()
    },
    move(minute: number, now: Date, value: number | null) {
      if (!replay) return
      head.style.transform = `translateX(${(x(minute) - left).toFixed(1)}px)`
      input.value = String(minute)
      input.setAttribute('aria-valuetext', `${moment(now)}, ${value === null ? 'no measurement' : `${pfu(value)}, ${level(value)}`}`)
    },
  }
}
