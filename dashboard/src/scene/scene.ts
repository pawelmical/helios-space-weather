import * as T from 'three'
import { sunDirection, type Orbit } from '../physics/orbit.ts'
import { createCamera, type View } from './camera.ts'
import { createConcept, type Flare } from './concept.ts'
import { DRAWN } from './constellation.ts'
import { createLabels, type Mark } from './labels.ts'
import { createNear } from './near.ts'
import { createStars } from './protons.ts'
import { createSpacecraft } from './spacecraft.ts'

export type SceneState = {
  view: View, date: Date, orbits: Orbit[], edge: number, pfu: number
  spacecraft: string // the satellite that measured the protons
  flare: Flare | null, brightness: number // flare of the storm and how bright it is drawn
  seconds: number, reduced: boolean
}

const PHONE = 900 // px of longer screen side in device pixels that a small map still covers
const { clamp } = T.MathUtils

export async function mountScene(canvas: HTMLCanvasElement, context: WebGL2RenderingContext, host: HTMLElement, assets: string, changed: () => void) {
  const renderer = new T.WebGLRenderer({ canvas, context, antialias: true })
  renderer.setClearColor(0x080b10)
  const small = Math.max(screen.width, screen.height) <= PHONE || renderer.capabilities.maxTextureSize < 4096
  const texture = await new T.TextureLoader().loadAsync(`${assets}earth-${small ? 2048 : 4096}.webp`)
  texture.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy())
  texture.wrapS = T.RepeatWrapping

  const viewport = { value: new T.Vector2(1, 1) }, map = { value: texture as T.Texture }
  const craft = createSpacecraft(), stars = createStars(), camera = createCamera(), labels = createLabels(host)
  const near = createNear(viewport, map, craft, stars), concept = createConcept(viewport, map, craft, stars)
  const turn = { yaw: 0, pitch: 0 }, size = { width: 0, height: 0 }
  let view: View | undefined, quality = 1, slow = 0, samples = 0, cut = true, shown: SceneState | undefined

  function resize() {
    const width = canvas.clientWidth, height = canvas.clientHeight
    if (!width || !height) return
    // Bound the shaded area on very large screens.
    const ratio = Math.min(Math.min(2, devicePixelRatio) * quality, Math.sqrt(4.2e6 / (width * height)))
    Object.assign(size, { width, height })
    renderer.setPixelRatio(ratio)
    renderer.setSize(width, height, false)
    viewport.value.set(width, height)
    cut = true
    // Setting the size clears the canvas. Draw at once, so no empty frame is shown.
    if (shown) draw(shown, 0)
  }

  function nearMarks(state: SceneState): Mark[] {
    if (state.view === 'goes') return [{ text: `${state.spacecraft} ${state.flare ? 'measured' : 'measures'} the protons here`, at: near.goes, dy: -30 }]
    if (state.view !== 'earth') return []
    const marks: Mark[] = near.fleet.map(({ place }, i) => ({ text: ['Suncatcher M1', 'Starcloud-1'][i]!, at: place.clone().multiplyScalar(1.03), dy: -16 }))
    // The name of the edge goes where the edge faces the camera.
    const turns = Array.from({ length: 24 }, (_, i) => near.edgePoint(state.edge, i / 12 * Math.PI))
    const facing = turns.reduce((best, point) => point.distanceTo(camera.lens.position) < best.distanceTo(camera.lens.position) ? point : best)
    return [...marks, { text: 'Edge of the magnetic shelter', at: facing, dy: 16 }]
  }

  function conceptMarks(state: SceneState): Mark[] {
    const [l1, l4, l5] = concept.observers.map(({ spot }) => spot)
    const marks: Mark[] = [
      { text: 'L1', at: l1!, dy: -26 }, { text: 'L4', at: l4!, dy: -26 }, { text: 'L5', at: l5!, dy: 28 },
      { text: 'Earth', at: concept.earth, dy: 34 },
    ]
    const facing = concept.site.dot(camera.lens.position.clone().normalize()) > .05
    if (state.flare && state.brightness > 0 && facing) marks.push({ text: 'Flare', at: concept.site.clone().multiplyScalar(DRAWN.sun), dy: -18 })
    return [...marks, { text: 'Typical magnetic path to Earth', at: concept.path, dy: 40 }]
  }

  // Lower the resolution when the device cannot keep up. It never climbs back within a visit.
  function govern(gap: number) {
    if (gap > 250) { samples = slow = 0; return }
    samples++
    slow += gap
    if (samples < 45) return
    if (slow / samples > 24 && quality > .5) {
      quality = Math.max(.5, quality * .8)
      resize()
    }
    samples = slow = 0
  }

  function draw(state: SceneState, elapsed: number) {
    if (!size.width) return false
    if (state.view !== view) turn.yaw = turn.pitch = 0
    view = state.view
    shown = state
    const helios = view === 'helios', detail = quality > .6 ? 5 : 3
    const [suncatcher] = state.orbits as [Orbit, Orbit]
    if (helios) concept.update({ ...state, detail: detail - 1 })
    else near.update({ ...state, detail: view === 'ride' ? detail + 2 : detail })
    near.fleet[0]!.trail.mesh.visible = view !== 'ride'
    near.showGoes(view === 'goes')
    const sun = sunDirection(state.date), ride = {
      here: near.along(suncatcher, state.date, 0),
      behind: near.along(suncatcher, state.date, -3.2), ahead: near.along(suncatcher, state.date, 9.4),
    }
    const moving = camera.move(state.view, turn, ride, new T.Vector3(sun.x, sun.z, -sun.y), size.width / size.height, elapsed, cut || state.reduced)
    cut = false
    renderer.render(helios ? concept.scene : near.scene, camera.lens)
    labels.show(helios ? conceptMarks(state) : nearMarks(state), camera.lens, size.width, size.height, !helios)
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

  return {
    // Draws one frame. True while the camera is still moving and needs another one.
    draw(state: SceneState, elapsed: number, gap: number) {
      const moving = draw(state, elapsed)
      govern(gap)
      return moving
    },
    dispose() {
      abort.abort()
      observer.disconnect()
      labels.clear()
      for (const part of [near, concept, craft, stars, texture, renderer]) part.dispose()
    },
  }
}
export type Scene = Awaited<ReturnType<typeof mountScene>>
