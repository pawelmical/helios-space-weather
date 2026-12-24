import { createClock } from './clock.ts'
import { readCurrentElements, type CurrentElements } from './data/elements.ts'
import { readSnapshot, readStorms, type Snapshot } from './data/files.ts'
import { readLive, STALE_MINUTES, type Live } from './data/live.ts'
import { SHELTER_EDGES } from './physics/field.ts'
import { ALERT_PFU, sampleAt, type Storm } from './physics/flux.ts'
import { OBSERVERS, viewingAngle, type ObserverId } from './physics/observers.ts'
import { createOrbit, replayStart, type Orbit } from './physics/orbit.ts'
import { createReplay, shelterAt, summarize, type Replay, type Summary } from './replay.ts'
import type { View } from './scene/camera.ts'
import { createStage } from './scene/stage.ts'
import { createAbout } from './ui/about.ts'
import * as copy from './ui/copy.ts'
import { $, choice, el, say } from './ui/dom.ts'
import { observerPanels, satellitePanels } from './ui/panels.ts'
import { createTimeline } from './ui/timeline.ts'

// Replayed minutes per second. A pass through the open zone takes about 16 minutes, so the ride
// is slower, or it would be over in a second.
const SPEED: Record<View, number> = { earth: 12, goes: 12, helios: 12, ride: 3 }
const LEAD_IN = 45 // minutes shown before the storm reaches alert level
const REFRESH_MS = 5 * 60e3
const LIVE = 'live'
const reduced = matchMedia('(prefers-reduced-motion: reduce)')

function start(storms: Storm[], snapshot: Snapshot) {
  const saved = snapshot.elements.map(createOrbit)
  const replays = new Map<string, Replay>()
  const state = {
    show: storms[0]!.id, edge: 60 as number, view: 'earth' as View,
    minute: 0, playing: !reduced.matches,
    following: false, // the live view keeps up with the clock
    chosen: null as ObserverId | null, // HELIOS observer whose side of the Sun is lit
    seconds: 40, // clock of the clouds, protons and other motion without data
  }
  let live: { data: Live, replay: Replay, orbits: Orbit[], elements: CurrentElements } | undefined
  let liveFailed = false, liveBusy = false
  let summaries: Summary[] = []
  const clock = createClock()
  let request = 0 // animation frame

  const storm = () => storms.find(({ id }) => id === state.show)
  function replayOf(entry: Storm) {
    const known = replays.get(entry.id)
    if (known) return known
    const replay = createReplay(entry, saved, replayStart(new Date(entry.start), new Date(snapshot.retrieved)))
    replays.set(entry.id, replay)
    return replay
  }
  const current = () => { const past = storm(); return past ? replayOf(past) : live?.replay }

  // ---- page ----
  const play = $<HTMLButtonElement>('#play'), title = $('#title'), text = $('#say'), note = $('#note span')
  const satellites = satellitePanels($('#satellites'), snapshot.elements.map(entry => Number(entry.INCLINATION)), copy.ESTIMATE)
  const observers = observerPanels($('#observers'), id => { state.chosen = id; schedule() })
  const timeline = createTimeline($('#plot'), minute => {
    state.minute = minute
    state.following = state.show === LIVE && minute >= current()!.minutes - 5
    schedule()
  })
  const showView = choice<View>($('#views'), 'Viewpoint', [
    { value: 'earth', name: 'Both orbits' }, { value: 'ride', name: 'Ride Suncatcher' },
    { value: 'goes', name: 'GOES orbit' }, { value: 'helios', name: 'HELIOS concept' },
  ], view => { state.view = view; refresh() })
  const showStorm = choice($('#storms'), 'Storm',
    [...storms.map(({ id, title }) => ({ value: id, name: title })), { value: LIVE, name: 'Live now' }], select)
  const showEdge = choice($('#field'), 'Magnetic field', SHELTER_EDGES.map(({ edge, name }) => ({ value: edge as number, name })),
    edge => { state.edge = edge; refresh() })
  const about = createAbout($('#about'), storms, snapshot)
  // The first picture opens in Earth's shadow and travels to its place. Any action ends that.
  let opening = !reduced.matches
  const beside = matchMedia('(min-width: 901px)')
  const stage = createStage($<HTMLCanvasElement>('#scene'), $('#marks'), $('#notice'), `${import.meta.env.BASE_URL}assets/`,
    () => beside.matches ? { left: $('#say').getBoundingClientRect().right, bottom: $('#views').offsetHeight + 14 } : { left: 0, bottom: 0 },
    () => schedule(), scene => { if (opening) scene.open(); opening = false })
  for (const name of ['pointerdown', 'pointermove', 'keydown', 'wheel', 'touchstart']) {
    addEventListener(name, () => { opening = false; stage.scene?.skip() }, { once: true, passive: true })
  }

  function select(id: string) {
    state.show = id
    state.playing = !reduced.matches
    state.following = id === LIVE
    const past = storm()
    if (past) state.minute = Math.max(0, (Date.parse(past.onset) - Date.parse(past.start)) / 60e3 - LEAD_IN)
    else void updateLive()
    refresh()
  }

  // ---- live data ----
  async function updateLive() {
    if (liveBusy) return
    liveBusy = true
    const [data, elements] = await Promise.allSettled([readLive(new Date()), readCurrentElements(snapshot, localStore())])
    liveBusy = false
    liveFailed = data.status === 'rejected'
    if (data.status === 'rejected') console.warn('Live proton data is unavailable.', data.reason)
    else if (elements.status === 'fulfilled') {
      const orbits = elements.value.elements.map(createOrbit), { series } = data.value
      live = { data: data.value, orbits, elements: elements.value, replay: createReplay(series, orbits, new Date(series.start)) }
    }
    if (state.show === LIVE) refresh()
  }
  setInterval(() => { if (state.show === LIVE && !document.hidden) void updateLive() }, REFRESH_MS)
  // Without motion the live view still has to keep up with the clock.
  setInterval(() => { if (state.following) schedule() }, 10e3)

  // ---- drawing ----
  // Everything that depends on a choice, not on time.
  function refresh() {
    showView(state.view)
    showStorm(state.show)
    showEdge(state.edge)
    const replay = current(), concept = state.view === 'helios'
    summaries = replay ? replay.flights.map(flight => summarize(replay, flight, state.edge)) : []
    timeline.show(replay, state.edge)
    $('#satellites').hidden = concept
    $('#observers').hidden = !concept
    $('#field').hidden = concept // the shelter plays no part there
    say(title, copy.title(state.view, state.show === LIVE))
    say(note, concept ? 'The HELIOS view shows true angles but not true sizes or distances. Protons and flare are illustrative.' : notes())
    document.documentElement.classList.toggle('waiting', !replay)
    schedule()
  }
  function notes() {
    const simple = state.view === 'ride' ? 'Satellite, proton streaks and camera snow are illustrative.' : 'Simplified: dipole field, fixed shelter edge. Proton streaks are illustrative.'
    if (storm()) return `Measured: GOES protons (NOAA NCEI). Orbits: CelesTrak, ${copy.longDay(new Date(snapshot.retrieved))}, as if the storm came that day. ${simple}`
    if (!live) return simple
    const { fresh, retrieved } = live.elements, when = copy.moment(new Date(retrieved))
    return `Measured: ${live.data.series.spacecraft} protons (NOAA SWPC), refreshed every 5 minutes. ${fresh
      ? `Orbits: CelesTrak, retrieved ${when}.` : `Orbits: saved on ${when}, because CelesTrak did not answer. Positions may be off.`} ${simple}`
  }

  // The flux at the chosen moment. Live data arrives late, so a recent measurement still counts.
  function reading(replay: Replay, now: Date) {
    const value = state.minute < replay.minutes ? sampleAt(replay.series, 'p10', state.minute) : null
    if (value !== null || storm() || !live) return { value, measured: null }
    const age = (now.getTime() - live.data.latest.time.getTime()) / 60e3
    return age >= 0 && age <= STALE_MINUTES ? { value: live.data.latest.p10, measured: live.data.latest.time } : { value: null, measured: null }
  }

  function advance(elapsed: number) {
    const replay = current()
    if (!state.playing) return
    state.seconds += elapsed
    if (!replay || state.following) return
    state.minute += elapsed * SPEED[state.view]
    if (state.minute < replay.minutes - 1) return
    if (state.show === LIVE) state.following = true
    else { state.minute = replay.minutes - 1; state.playing = false }
  }

  function paint(elapsed: number) {
    const replay = current(), past = storm()
    if (state.following && replay) state.minute = (Date.now() - replay.start.getTime()) / 60e3
    const ended = past && replay && state.minute >= replay.minutes - 1.5
    say(play, state.playing ? 'Pause' : ended ? 'Replay' : 'Play')
    play.disabled = !replay
    say($('#speed'), copy.speed(SPEED[state.view], state.following))

    const offset = state.minute * 60e3
    const now = replay ? new Date(replay.start.getTime() + offset) : new Date()
    const { value, measured } = replay ? reading(replay, now) : { value: null, measured: null }
    const flare = past?.noaa.flare ?? null

    if (replay) {
      say($('#flux'), value === null ? 'No measurement' : copy.pfu(value))
      say($('#clock'), copy.moment(measured ?? now))
      say($('#by'), value === null ? '' : `measured by ${replay.series.spacecraft}`)
      say($('#level'), value === null ? '' : copy.level(value))
      timeline.move(state.minute, now, value)
      satellites.forEach((panel, i) => {
        const where = shelterAt(replay.flights[i]!, state.minute, state.edge), hot = value === null ? null : value >= ALERT_PFU
        say(panel.state, copy.shelter(where.open, hot))
        panel.state.classList.toggle('hot', where.open && hot === true)
        say(panel.next, copy.nextChange(where))
        say(panel.total, copy.total(summaries[i]!, state.edge, !past))
        panel.estimate.hidden = !summaries[i]!.passes
      })
    } else {
      say($('#flux'), '')
      say($('#clock'), '')
      say($('#level'), '')
      say($('#by'), '')
      for (const { state: line, next, total, estimate } of satellites) {
        for (const node of [line, next, total]) say(node, '')
        estimate.hidden = true
      }
    }
    observers.forEach((node, i) => {
      const angle = flare && viewingAngle(flare, OBSERVERS[i]!.west)
      say(node, copy.sighting(angle))
      node.classList.toggle('hot', angle !== null && angle >= 90)
    })
    say(text, state.view === 'helios' ? `${copy.CONCEPT}${past ? ` ${copy.TYPICAL_PATH}` : ' Pick a past storm to see its flare from each side.'}`
      : past && replay && state.view === 'ride' && value !== null ? copy.ride(shelterAt(replay.flights[0]!, state.minute, state.edge), value >= ALERT_PFU, !reduced.matches)
      : past ? copy.story(past, now, value, summaries[1]!)
        : live && !liveFailed ? copy.liveStory(live.data.latest, live.data.series.spacecraft, new Date(), STALE_MINUTES)
          : liveFailed ? copy.LIVE_FAILED : copy.LIVE_LOADING)

    // Minutes since the flare is taken to light up, an hour before the protons reach alert level.
    const since = past ? (now.getTime() - Date.parse(past.onset)) / 60e3 + 60 : -1
    return stage.scene?.draw({
      view: state.view, edge: state.edge, chosen: state.chosen,
      exposed: replay ? shelterAt(replay.flights[0]!, state.minute, state.edge).open : false, pfu: value ?? 0, seconds: state.seconds, reduced: reduced.matches,
      date: replay ? new Date(replay.orbitStart.getTime() + offset) : now, orbits: past || !live ? saved : live.orbits,
      spacecraft: replay?.series.spacecraft ?? 'GOES', flare, brightness: since < 0 ? 0 : .35 + .65 * Math.exp(-since / 300),
    }, elapsed) ?? false
  }

  function tick(now: number) {
    request = 0
    const elapsed = clock.step(now)
    advance(elapsed)
    if (paint(elapsed) || state.playing) schedule()
    else clock.rest()
  }
  function schedule() {
    if (!request && !document.hidden) request = requestAnimationFrame(tick)
  }
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) { cancelAnimationFrame(request); request = 0; clock.rest() } else schedule()
  })
  play.addEventListener('click', () => {
    const replay = current()
    state.playing = !state.playing
    if (!state.playing) state.following = false
    else if (storm() && replay && state.minute >= replay.minutes - 1.5) state.minute = 0
    schedule()
  })

  select(state.show)
  // The table in the text needs all storms. Work them out one by one, after the first picture.
  const rows: { storm: Storm, summaries: Summary[] }[] = []
  function next() {
    const entry = storms[rows.length]
    if (!entry) return about.showExposure(rows)
    const replay = replayOf(entry)
    rows.push({ storm: entry, summaries: SHELTER_EDGES.map(({ edge }) => summarize(replay, replay.flights[0]!, edge)) })
    setTimeout(next, 50)
  }
  setTimeout(next, 500)
}

// Reading the property itself throws when the browser blocks storage.
function localStore(): Pick<Storage, 'getItem' | 'setItem'> {
  try { return localStorage } catch { return { getItem: () => null, setItem: () => {} } }
}

Promise.all([readStorms(), readSnapshot()]).then(([storms, snapshot]) => start(storms, snapshot)).catch(error => {
  console.error(error)
  $('#say').replaceChildren(el('span', { role: 'alert' }, 'The storm data could not be loaded. Please reload the page.'))
})
