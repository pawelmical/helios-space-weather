import * as T from 'three'
import { OBSERVERS, canSee, spiralWest, viewingAngle } from '../physics/observers.ts'
import { additive } from './blend.ts'
import { DRAWN, drawnObserver, place, type Vec } from './constellation.ts'
import { createEarth } from './earth.ts'
import { strength } from './near.ts'
import { createStars } from './protons.ts'
import type { createSpacecraft } from './spacecraft.ts'
import { orbit, path, sightLine } from './stroke.ts'
import { createSun } from './sun.ts'

export const WIND_KM_S = 400 // a typical solar wind
const DRIFTERS = 520
const vector = (at: Vec) => new T.Vector3(...at)
const { seededRandom } = T.MathUtils

export type Flare = { latitude: number, west: number }
export type ConceptState = { flare: Flare | null, brightness: number, pfu: number, seconds: number, detail: number }

// The mission concept: the Sun, Earth and three observers. Angles are true, sizes are not.
export function createConcept(viewport: T.IUniform, map: T.IUniform<T.Texture>, craft: ReturnType<typeof createSpacecraft>, stars: ReturnType<typeof createStars>) {
  const scene = new T.Scene(), sun = createSun(), ring = orbit(viewport), home = vector(place(0, 1))
  const earth = createEarth({ radius: DRAWN.earth, haze: .42, centre: home, map, segments: 64 })
  const spiral = (au: number) => vector(place(spiralWest(au, WIND_KM_S), au))
  const from = DRAWN.sun, to = 1 - DRAWN.earth
  const road = path(Array.from({ length: 121 }, (_, i) => spiral(from + (to - from) * i / 120)), 0xffa15c, 1.6, viewport)
  road.uniforms.uOpacity.value = .6
  ring.uniforms.uOpacity.value = .6

  const observers = OBSERVERS.map(({ id, west }) => {
    const body = craft.build('observer'), spot = vector(drawnObserver(id)), line = sightLine(0xa4e1fc, viewport)
    body.position.copy(spot)
    body.rotation.y = Math.atan2(spot.z, -spot.x)
    body.scale.setScalar(1.2)
    line.uniforms.uFrom.value.copy(spot)
    line.uniforms.uReach.value = 1.02
    scene.add(body, line.mesh)
    return { west, spot, line }
  })

  // Illustrative protons that follow the magnetic path to Earth.
  const seeds = Array.from({ length: DRIFTERS }, () => [seededRandom(), seededRandom() - .5, seededRandom() - .5, seededRandom() - .5] as const)
  const places = new T.BufferAttribute(new Float32Array(DRIFTERS * 3), 3).setUsage(T.DynamicDrawUsage)
  const cloud = new T.BufferGeometry().setAttribute('position', places)
  const dots = new T.PointsMaterial({ color: 0xffb27a, size: 1.7, sizeAttenuation: false, opacity: .85, ...additive })
  const drifters = new T.Points(cloud, dots)
  drifters.frustumCulled = false
  scene.add(sun.group, earth.group, ring.mesh, road.mesh, drifters, stars.build(),
    new T.PointLight(0xffe2bd, 4.6, 0, 0), new T.HemisphereLight(0xb9d3ea, 0x4a5a6c, 1.8))

  const site = new T.Vector3(1, 0, 0), towardsSun = new T.Vector3(-1, 0, 0), north = new T.Vector3(0, 1, 0)
  return {
    scene, observers, site, earth: home, path: spiral(.52),
    update({ flare, brightness, pfu, seconds, detail }: ConceptState) {
      if (flare) {
        const [x, , z] = place(flare.west, Math.cos(T.MathUtils.degToRad(flare.latitude)))
        site.set(x, Math.sin(T.MathUtils.degToRad(flare.latitude)), z)
      }
      sun.update(seconds, site, brightness, detail)
      // No shelter edge on this small globe.
      earth.update({ seconds, angle: 2.5 + seconds * .035, sun: towardsSun, pole: north, edge: 200, storm: 0, detail: 3 })
      for (const { west, line } of observers) {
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
    },
    dispose() {
      for (const part of [sun, earth, ring, road, cloud, dots, ...observers.map(({ line }) => line)]) part.dispose()
    },
  }
}
