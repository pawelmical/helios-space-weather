import * as T from 'three'
import { OBSERVERS, canSee, spiralWest, viewingAngle, type ObserverId } from '../physics/observers.ts'
import { additive } from './blend.ts'
import { DRAWN, drawnObserver, place, type Vec } from './constellation.ts'
import { createEarth, type Maps } from './earth.ts'
import { strength } from './near.ts'
import type { createStars } from './sky.ts'
import type { createSpacecraft } from './spacecraft.ts'
import { orbit, path, sightLine } from './stroke.ts'
import { createSun } from './sun.ts'

export const WIND_KM_S = 400 // a typical solar wind
const DRIFTERS = 520
const vector = (at: Vec) => new T.Vector3(...at)
const { seededRandom } = T.MathUtils

export type Flare = { latitude: number, west: number }
export type ConceptState = {
  flare: Flare | null, brightness: number, pfu: number, seconds: number, octaves: number
  chosen: ObserverId | null, elapsed: number // the observer whose side of the Sun is lit
}

// The mission concept: the Sun, Earth and three observers. Angles are true, sizes are not.
export function createConcept(viewport: T.IUniform, maps: Maps, craft: ReturnType<typeof createSpacecraft>, stars: ReturnType<typeof createStars>) {
  const scene = new T.Scene(), sun = createSun(), ring = orbit(viewport), home = vector(place(0, 1))
  const earth = createEarth({ radius: DRAWN.earth, haze: .16, centre: home, maps, segments: 64 })
  const spiral = (au: number) => vector(place(spiralWest(au, WIND_KM_S), au))
  const from = DRAWN.sun, to = 1 - DRAWN.earth
  const road = path(Array.from({ length: 121 }, (_, i) => spiral(from + (to - from) * i / 120)), 0xffa15c, 1.6, viewport)
  road.uniforms.uOpacity.value = .6
  ring.uniforms.uOpacity.value = .6

  scene.environment = craft.surroundings
  let seeing = 0, facing = home // the side fades out where it was
  const observers = OBSERVERS.map(({ id, west }) => {
    const body = craft.build('observer'), spot = vector(drawnObserver(id)), line = sightLine(0xa4e1fc, viewport)
    body.position.copy(spot)
    body.rotation.y = Math.atan2(spot.z, -spot.x)
    body.scale.setScalar(1.2)
    line.uniforms.uFrom.value.copy(spot)
    line.uniforms.uReach.value = 1.02
    scene.add(body, line.mesh)
    return { id, west, spot, line }
  })

  // Illustrative protons that follow the magnetic path to Earth.
  const seeds = Array.from({ length: DRIFTERS }, () => [seededRandom(), seededRandom() - .5, seededRandom() - .5, seededRandom() - .5] as const)
  const places = new T.BufferAttribute(new Float32Array(DRIFTERS * 3), 3).setUsage(T.DynamicDrawUsage)
  const cloud = new T.BufferGeometry().setAttribute('position', places)
  const dots = new T.PointsMaterial({ color: 0xffb27a, size: 1.8, sizeAttenuation: false, opacity: .9, ...additive })
  const drifters = new T.Points(cloud, dots)
  drifters.frustumCulled = false
  scene.add(sun.group, earth.group, ring.mesh, road.mesh, drifters, stars.build(),
    new T.PointLight(0xffe2bd, 4.6, 0, 0), new T.AmbientLight(0x9fc4e6, 1.3))

  const site = new T.Vector3(1, 0, 0), towardsSun = new T.Vector3(-1, 0, 0)
  return {
    scene, observers, site, earth: home, path: spiral(.52),
    update({ flare, brightness, pfu, seconds, octaves, chosen, elapsed }: ConceptState) {
      const watcher = observers.find(({ id }) => id === chosen)
      if (watcher) facing = watcher.spot
      const wanted = watcher ? 1 : 0
      seeing = elapsed ? T.MathUtils.damp(seeing, wanted, 7, elapsed) : wanted
      sun.look(facing, seeing)
      if (flare) {
        const [x, , z] = place(flare.west, Math.cos(T.MathUtils.degToRad(flare.latitude)))
        site.set(x, Math.sin(T.MathUtils.degToRad(flare.latitude)), z)
      }
      sun.update(seconds, site, brightness, octaves)
      earth.update({ angle: 2.5 + seconds * .035, sun: towardsSun, close: false, octaves: 0 })
      for (const { id, west, line } of observers) {
        line.uniforms.uOpacity.value = !chosen ? .8 : id === chosen ? 1.5 : .25
        line.uniforms.uTo.value.copy(site).multiplyScalar(DRAWN.sun)
        line.mesh.visible = flare !== null && canSee(viewingAngle(flare, west))
      }
      const amount = Math.round(strength(pfu) ** 1.3 * DRIFTERS)
      cloud.setDrawRange(0, amount)
      for (let i = 0; i < amount; i++) {
        const [phase, x, y, z] = seeds[i]!, au = from + (to - from) * ((phase + seconds * .16) % 1)
        const spot = spiral(au), spread = .05 + .05 * au
        places.setXYZ(i, spot.x + x * spread, y * spread, spot.z + z * spread)
      }
      places.needsUpdate = true
      return Math.abs(seeing - wanted) > .01 // still fading
    },
    dispose() {
      for (const part of [sun, earth, ring, road, cloud, dots, ...observers.map(({ line }) => line)]) part.dispose()
    },
  }
}
