import { ALERT_PFU, sampleAt, type Channel, type Series } from '../physics/flux.ts'
import { openings, type Replay } from '../replay.ts'
import { comb, heightOf } from './comb.ts'
import { day, level, moment, pfu, time } from './copy.ts'
import { el } from './dom.ts'

const NS = 'http://www.w3.org/2000/svg'
const SATELLITES = ['Suncatcher M1', 'Starcloud-1']
const WIDE = 740 // px. Narrower plots show one day, or the teeth would run together.
const DAY = 1440 // minutes
const SCALE = 104, AXIS = 22, GAP = 10, NAME = 19, OVERVIEW = 34

function svg(tag: string, attributes: Record<string, string | number> = {}, ...children: (Node | string)[]) {
  const node = document.createElementNS(NS, tag) as SVGElement
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, String(value))
  node.append(...children)
  return node
}
type Lane = { top: number, bottom: number }

// Two lanes over one time axis, one for each satellite, both with the measured flux. Every pass
// beyond the shelter edge fills the space under the curve. The range input carries the keyboard
// and the screen reader, the pointer works on the whole plot.
export function createTimeline(host: HTMLElement, seek: (minute: number) => void) {
  const chart = svg('svg', { 'aria-hidden': 'true' }), moving = svg('g'), still = svg('g'), window = svg('rect', { class: 'window' })
  const clip = svg('rect', { x: 0, y: 0 })
  chart.append(svg('defs', {}, svg('clipPath', { id: 'plot-clip' }, clip)), svg('g', { 'clip-path': 'url(#plot-clip)' }, moving), still)
  const head = el('div', { class: 'head' }), hint = el('div', { class: 'hint', 'aria-hidden': 'true' })
  const input = el('input', { type: 'range', min: '0', step: '5', 'aria-label': 'Time in the replay' })
  hint.hidden = true
  host.replaceChildren(chart, head, input, hint)

  let replay: Replay | undefined, edge = 60
  let width = 0, span = DAY, offset = 0, minuteNow = 0 // the plot shows `span` minutes from `offset`
  let overview = Infinity, held = false // y where the small view of the whole period starts
  const x = (minute: number) => minute / span * width

  function curve(series: Series, channel: Channel, lane: Lane, across: (minute: number) => number) {
    let path = '', pen = false
    series[channel].forEach((value, i) => {
      if (value === null) return void (pen = false)
      path += `${pen ? 'L' : 'M'}${across((i + .5) * series.stepMinutes).toFixed(1)} ${(lane.bottom - heightOf(value) * (lane.bottom - lane.top)).toFixed(1)}`
      pen = true
    })
    return path
  }

  function draw() {
    const whole = host.clientWidth, height = host.clientHeight
    if (!replay || !whole) { moving.replaceChildren(); still.replaceChildren(); return }
    const { series, start, minutes } = replay, wide = whole >= WIDE
    width = wide ? whole - SCALE : whole
    span = wide ? minutes : Math.min(DAY, minutes)
    const end = height - (wide ? 0 : OVERVIEW + 12), axis = end - AXIS
    overview = wide ? Infinity : height - OVERVIEW
    const label = wide ? 0 : 18 // a row of its own for the key and the top of the scale
    const room = axis - GAP - 2 * NAME - label, first = Math.round(room * .68)
    const lanes: Lane[] = [{ top: NAME + label, bottom: NAME + label + first }, { top: 2 * NAME + label + first + GAP, bottom: axis }]
    chart.setAttribute('viewBox', `0 0 ${whole} ${height}`)
    clip.setAttribute('width', String(width))
    clip.setAttribute('height', String(end))
    moving.replaceChildren()
    still.replaceChildren()

    // Days begin at midnight UTC. One day alone gets a mark every six hours.
    const every = wide ? DAY : DAY / 4, begin = start.getTime() / 60e3
    for (let at = Math.ceil(begin / every) * every - begin; at < minutes; at += every) {
      const date = new Date((begin + at) * 60e3), midnight = date.getUTCHours() === 0
      moving.append(svg('line', { x1: x(at), x2: x(at), y1: lanes[0]!.top, y2: axis + 6, class: 'grid' }))
      if (minutes - at > every / 5) moving.append(svg('text', { x: x(at) + (midnight ? 6 : 4), y: end - 4, class: midnight ? 'tick day' : 'tick' }, midnight ? day(date) : time(date)))
    }
    lanes.forEach((lane, i) => {
      const y = (value: number) => lane.bottom - heightOf(value) * (lane.bottom - lane.top)
      for (const [value, label] of i ? [[ALERT_PFU, wide ? '10 pfu' : '10 pfu, alert level']] as const : wide ? [[1e5, '100,000 pfu'], [1000, '1,000'], [ALERT_PFU, '10, alert level']] as const : [[1e5, '100,000 pfu'], [ALERT_PFU, '']] as const) {
        const line = y(value)
        still.append(svg('line', { x1: 0, x2: width, y1: line, y2: line, class: value === ALERT_PFU ? 'grid alert' : 'grid' }))
        if (wide) still.append(svg('text', { x: width + 10, y: line + 4, class: 'tick' }, label))
        else still.append(svg('text', { x: width - 3, y: line - 4, class: 'tick end' }, label))
      }
      still.append(svg('line', { x1: 0, x2: width, y1: lane.bottom, y2: lane.bottom, class: 'base' }))
      const teeth = comb(series, openings(replay!, replay!.flights[i]!, edge))
      const shape = (hot: boolean) => teeth.filter(tooth => tooth.hot === hot).map(({ points }) =>
        `M${x(points[0]!.minute).toFixed(1)} ${lane.bottom}` + points.map(({ minute, height: up }) =>
          `L${x(minute).toFixed(1)} ${(lane.bottom - up * (lane.bottom - lane.top)).toFixed(1)}`).join('') + `L${x(points.at(-1)!.minute).toFixed(1)} ${lane.bottom}Z`).join('')
      moving.append(svg('path', { d: shape(false), class: 'tooth' }), svg('path', { d: shape(true), class: 'tooth hot' }))
      if (!i) moving.append(svg('path', { d: curve(series, 'p100', lane, x), class: 'curve p100' }))
      moving.append(svg('path', { d: curve(series, 'p10', lane, x), class: i ? 'curve p10 quiet' : 'curve p10' }))
      const row = lane.top - 6 - (i ? 0 : label), key = 'one bar: one pass beyond the shelter edge'
      const say = i ? teeth.length ? '' : 'not exposed' : wide ? key : ''
      still.append(svg('text', { x: 0, y: row, class: 'satellite' }, SATELLITES[i]!, svg('tspan', { dx: 8, class: i ? 'calm' : 'key' }, say)))
      if (i) {
        // An empty lane ends in an unbroken line in the colour of the shelter.
        if (!teeth.length) still.append(svg('line', { x1: 0, x2: width, y1: lane.bottom, y2: lane.bottom, class: 'sheltered' }))
        return
      }
      still.append(svg('text', { x: width - 104, y: row, class: 'name p10' }, 'above 10 MeV'), svg('text', { x: width, y: row, class: 'name p100' }, 'above 100 MeV'))
      if (!wide) still.append(svg('text', { x: 0, y: lane.top - 6, class: 'tick' }, width < 330 ? 'one bar: one pass' : key))
    })
    if (!wide) {
      const lane = { top: overview + 3, bottom: height - 1 }, across = (minute: number) => minute / minutes * width
      window.setAttribute('width', across(span).toFixed(1))
      window.setAttribute('height', String(OVERVIEW))
      window.setAttribute('y', String(overview))
      still.append(window, svg('path', { d: curve(series, 'p10', lane, across), class: 'curve p10' }),
        svg('line', { x1: 0, x2: width, y1: lane.bottom, y2: lane.bottom, class: 'base' }))
    }
    input.style.width = `${width}px`
    head.style.top = `${lanes[0]!.top - 4}px`
    head.style.height = `${axis + 10 - lanes[0]!.top}px`
    place()
  }

  // Keep the chosen moment in the middle of a one-day plot, except while a finger holds it.
  function place() {
    if (!replay) return
    if (!held) offset = Math.min(replay.minutes - span, Math.max(0, minuteNow - span / 2))
    moving.setAttribute('transform', `translate(${(-x(offset)).toFixed(1)} 0)`)
    window.setAttribute('x', (offset / replay.minutes * width).toFixed(1))
    head.style.transform = `translateX(${x(Math.min(replay.minutes, minuteNow) - offset).toFixed(1)}px)`
  }

  let whole = false // the pointer went down on the small view of the whole period
  const minuteAt = (event: PointerEvent) => {
    const share = Math.min(1, Math.max(0, (event.clientX - host.getBoundingClientRect().left) / width))
    return whole ? share * replay!.minutes : Math.min(replay!.minutes, offset + share * span)
  }
  function explain(event: PointerEvent) {
    if (!replay || event.pointerType !== 'mouse') return
    const minute = Math.min(replay.minutes - 1, minuteAt(event)), at = x(minute - offset)
    const values = (['p10', 'p100'] as const).map(channel => sampleAt(replay!.series, channel, minute))
    const shown = (value: number | null) => value === null ? 'no data' : pfu(value)
    hint.replaceChildren(moment(new Date(replay.start.getTime() + minute * 60e3)),
      el('br'), `above 10 MeV: ${shown(values[0]!)}`, el('br'), `above 100 MeV: ${shown(values[1]!)}`)
    hint.hidden = false
    hint.style.left = `${Math.min(width - hint.offsetWidth, Math.max(0, at + (at > width - 230 ? -hint.offsetWidth - 12 : 12)))}px`
  }
  host.addEventListener('pointerdown', event => {
    if (event.button || !event.isPrimary || !replay) return
    host.setPointerCapture(event.pointerId)
    whole = event.clientY - host.getBoundingClientRect().top >= overview - 6
    held = !whole
    seek(minuteAt(event))
  })
  host.addEventListener('pointermove', event => {
    if (replay && host.hasPointerCapture(event.pointerId)) seek(minuteAt(event))
    if (!whole) explain(event)
  })
  for (const name of ['pointerup', 'pointercancel']) host.addEventListener(name, () => { held = whole = false; place() })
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
      minuteNow = minute
      place()
      input.value = String(minute)
      input.setAttribute('aria-valuetext', `${moment(now)}, ${value === null ? 'no measurement' : `${pfu(value)}, ${level(value)}`}`)
    },
  }
}
