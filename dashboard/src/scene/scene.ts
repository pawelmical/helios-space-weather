import * as T from 'three'
import { sunDirection, type Orbit } from '../physics/orbit.ts'
import type { ObserverId } from '../physics/observers.ts'
import { createCamera, type Frame, type View } from './camera.ts'
import { createConcept, type Flare } from './concept.ts'
import { DRAWN } from './constellation.ts'
import type { Maps } from './earth.ts'
import { createFinish } from './finish.ts'
import { createLabels, type Mark } from './labels.ts'
import { createNear } from './near.ts'
import { createStars } from './sky.ts'
import { createSnow, snowfall } from './snow.ts'
import { createSpacecraft } from './spacecraft.ts'

export type SceneState = {
  view: View, date: Date, orbits: Orbit[], edge: number, pfu: number
  spacecraft: string // the satellite that measured the protons
  flare: Flare | null, brightness: number // flare of the storm and how bright it is drawn
  exposed: boolean // whether Suncatcher M1 is beyond the shelter edge
  chosen: ObserverId | null // HELIOS observer whose side of the Sun is lit
  seconds: number, reduced: boolean
}

const { clamp } = T.MathUtils
const LAYERS = ['day', 'night', 'clouds'] as const

// Decoded away from the main thread, so the page does not stop for a large map.
async function loadMaps(renderer: T.WebGLRenderer, assets: string, width: number) {
  const loader = new T.ImageBitmapLoader().setOptions({ imageOrientation: 'flipY', premultiplyAlpha: 'none', colorSpaceConversion: 'none' })
  return Promise.all(LAYERS.map(async name => {
    const texture = new T.Texture(await loader.loadAsync(`${assets}earth-${name}-${width}.webp`))
    texture.flipY = false
    if (name === 'day') texture.colorSpace = T.SRGBColorSpace
    else texture.format = T.RedFormat
    texture.wrapS = T.RepeatWrapping
    texture.minFilter = T.LinearMipmapLinearFilter
    texture.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy())
    texture.needsUpdate = true
    return texture
  }))
}

// `clear` tells how much of the picture is taken by text on the left and by buttons at the bottom.
export async function mountScene(canvas: HTMLCanvasElement, context: WebGL2RenderingContext, host: HTMLElement, assets: string,
  clear: () => { left: number, bottom: number }, changed: () => void) {
  const renderer = new T.WebGLRenderer({ canvas, context, antialias: false })
  renderer.setClearColor(0x000000)
  let textures = await loadMaps(renderer, assets, 1024)
  const viewport = { value: new T.Vector2(1, 1) }, margin = { value: 0 }
  const maps: Maps = { day: { value: textures[0]! }, night: { value: textures[1]! }, clouds: { value: textures[2]! } }
  const craft = createSpacecraft(renderer), stars = createStars(), camera = createCamera(), labels = createLabels(host)
  const near = createNear(viewport, margin, maps, craft, stars), concept = createConcept(viewport, maps, craft, stars)
  const finish = createFinish(renderer), snow = createSnow(margin)
  const turn = { yaw: 0, pitch: 0 }, frame: Frame = { width: 0, height: 0, left: 0, bottom: 0 }
  let view: View | undefined, cut = true, calm = 1, shown: SceneState | undefined, disposed = false
  // Steps down when the device cannot keep up: glow, then resolution, then detail and streaks.
  let saving = 0, slow = 0, samples = 0, first = 0, settled = false
  const quality = () => saving < 2 ? 1 : Math.max(.5, .8 ** (saving - 1))

  function resize() {
    const width = canvas.clientWidth, height = canvas.clientHeight
    if (!width || !height) return
    // Bound the shaded area on very large screens.
    const ratio = Math.min(Math.min(2, devicePixelRatio) * quality(), Math.sqrt(4.2e6 / (width * height)))
    Object.assign(frame, { width, height }, clear())
    renderer.setPixelRatio(ratio)
    renderer.setSize(width, height, false)
    finish.resize(width, height, ratio)
    finish.glow = saving < 1
    for (const size of [viewport.value, snow.viewport]) size.set(width, height)
    cut = true
    // Setting the size clears the canvas. Draw at once, so no empty frame is shown.
    if (shown) draw(shown, 0)
  }

  function nearMarks(state: SceneState): Mark[] {
    if (state.view === 'goes') return [{ text: `${state.spacecraft} ${state.flare ? 'measured' : 'measures'} the protons here`, at: near.goes, dy: -34 }]
    if (state.view !== 'earth') return []
    // Behind the globe a satellite is out of sight. Its name then goes to the nearest visible stretch of its path.
    const marks: Mark[] = near.fleet.map(({ place }, i) => {
      const name = ['Suncatcher M1', 'Starcloud-1'][i]!, orbit = state.orbits[i]!, eye = camera.lens.position
      if (!labels.hidden(place, eye)) return { text: name, at: place, beside: true }
      const path = Array.from({ length: 24 }, (_, k) => near.along(orbit, state.date, -k / 24 * orbit.minutesPerTurn)).filter(point => !labels.hidden(point, eye))
      const across = new T.Vector3().setFromMatrixColumn(camera.lens.matrixWorld, 0).multiplyScalar(i ? -1 : 1)
      return { text: `${name} orbit`, at: path.reduce((best, point) => point.dot(across) > best.dot(across) ? point : best, path[0] ?? place), beside: true }
    })
    // The name of the edge goes to its right end as seen by the camera.
    const right = new T.Vector3().setFromMatrixColumn(camera.lens.matrixWorld, 0)
    const turns = Array.from({ length: 36 }, (_, i) => near.edgePoint(state.edge, i / 18 * Math.PI))
    if (!frame.left) right.negate() // the other end, away from the name of Suncatcher M1
    const end = turns.reduce((best, point) => point.dot(right) > best.dot(right) ? point : best)
    return [...marks, { text: 'Edge of the\nmagnetic shelter', at: end.multiplyScalar(1.02), beside: true }]
  }

  function conceptMarks(state: SceneState): Mark[] {
    const [l1, l4, l5] = concept.observers.map(({ spot }) => spot)
    const marks: Mark[] = [
      { text: 'L1', at: l1!, dy: -28 }, { text: 'L4', at: l4!, dy: -28 }, { text: 'L5', at: l5!, dy: 30 },
      { text: 'Earth', at: concept.earth, dy: 40 },
    ]
    const facing = concept.site.dot(camera.lens.position.clone().normalize()) > .05
    if (state.flare && state.brightness > 0 && facing) marks.push({ text: 'Flare', at: concept.site.clone().multiplyScalar(DRAWN.sun), dy: -18 })
    return [...marks, { text: 'Typical magnetic path to Earth', at: concept.path, dy: 58 }]
  }

  // It never climbs back within a visit, unless three steps bring nothing: then the screen itself is
  // limited, for example to 30 pictures a second in a battery saver, and full quality costs nothing.
  function govern(gap: number) {
    if (settled) return
    if (gap > 250) { samples = slow = 0; return }
    samples++
    slow += gap
    if (samples < 45) return
    const average = slow / samples
    if (average > 24 && saving < 5) {
      first ||= average
      if (saving === 3 && average > first * .9) { saving = 0; settled = true } else saving++
      resize()
    }
    samples = slow = 0
  }

  function draw(state: SceneState, elapsed: number) {
    if (!frame.width) return false
    if (state.view !== view) { turn.yaw = turn.pitch = 0; Object.assign(frame, clear()) }
    const changedView = state.view !== view
    view = state.view
    shown = state
    const helios = view === 'helios', ride = view === 'ride', fine = saving < 3
    const [suncatcher] = state.orbits as [Orbit, Orbit], still = cut || state.reduced
    // Seen from Suncatcher M1 the streaks thin out as soon as it is back in the shelter.
    const rain = ride && !state.exposed ? .1 : 1
    calm = still || changedView ? rain : T.MathUtils.damp(calm, rain, 4, elapsed)
    let moving = Math.abs(calm - rain) > .01
    if (helios) moving = concept.update({ ...state, octaves: fine ? 4 : 2, elapsed: still ? 0 : elapsed }) || moving
    else near.update({ ...state, ride, octaves: ride ? fine ? 4 : 2 : 0, rain: calm * (saving < 4 ? 1 : .5) })
    near.fleet[0]!.trail.mesh.visible = !ride
    near.showGoes(view === 'goes')
    const sun = sunDirection(state.date), path = {
      here: near.along(suncatcher, state.date, 0),
      behind: near.along(suncatcher, state.date, -2.6), ahead: near.along(suncatcher, state.date, 9.4),
    }
    margin.value = frame.left / frame.width
    moving = camera.move(state.view, turn, path, new T.Vector3(sun.x, sun.z, -sun.y), frame, elapsed, still) || moving
    finish.render(helios ? concept.scene : near.scene, camera.lens)
    const falling = ride && state.exposed && !state.reduced ? snowfall(state.pfu, frame.width * frame.height) : 0
    moving = snow.draw(renderer, falling, state.seconds, elapsed, cut || changedView || state.reduced) || moving
    cut = false
    labels.show(helios ? conceptMarks(state) : nearMarks(state), camera.lens, frame, !helios)
    return moving
  }

  const abort = new AbortController(), options = { signal: abort.signal }
  function rotate(yaw: number, pitch: number) {
    turn.yaw += yaw
    turn.pitch = clamp(turn.pitch + pitch, -1.9, 1.4)
    changed()
  }
  canvas.addEventListener('keydown', event => {
    const steps: Record<string, [number, number]> = {
      ArrowLeft: [-.14, 0], ArrowRight: [.14, 0], ArrowUp: [0, .1], ArrowDown: [0, -.1], Home: [-turn.yaw, -turn.pitch],
    }
    const step = steps[event.key]
    if (!step) return
    rotate(...step)
    event.preventDefault()
  }, options)
  let x = 0, y = 0
  canvas.addEventListener('pointerdown', event => {
    if (event.button || !event.isPrimary) return
    canvas.setPointerCapture(event.pointerId)
    x = event.clientX
    y = event.clientY
  }, options)
  canvas.addEventListener('pointermove', event => {
    if (!canvas.hasPointerCapture(event.pointerId)) return
    rotate((event.clientX - x) * .006, (event.clientY - y) * .005)
    x = event.clientX
    y = event.clientY
  }, options)
  const observer = new ResizeObserver(resize)
  observer.observe(canvas)
  resize()
  // Compile both scenes now, so the first change of view does not stall.
  await Promise.all([renderer.compileAsync(near.scene, camera.lens), renderer.compileAsync(concept.scene, camera.lens)])

  // The first picture uses small maps. The sharp ones follow once the page is up.
  const small = Math.max(screen.width, screen.height) <= 1024 || renderer.capabilities.maxTextureSize < 4096
  loadMaps(renderer, assets, small ? 2048 : 4096).then(sharp => {
    if (disposed) return sharp.forEach(texture => texture.dispose())
    for (const texture of textures) texture.dispose()
    textures = sharp
    LAYERS.forEach((name, i) => { maps[name].value = sharp[i]! })
    changed()
  }).catch(error => console.warn('The sharp maps are unavailable. The small ones stay.', error))

  return {
    open: camera.open, skip: camera.skip,
    // Draws one frame. True while the camera is still moving and needs another one.
    draw(state: SceneState, elapsed: number, gap: number) {
      const moving = draw(state, elapsed)
      govern(gap)
      return moving
    },
    dispose() {
      disposed = true
      abort.abort()
      observer.disconnect()
      labels.clear()
      for (const part of [near, concept, craft, stars, snow, finish, ...textures, renderer]) part.dispose()
    },
  }
}
export type Scene = Awaited<ReturnType<typeof mountScene>>
