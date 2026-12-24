import * as T from 'three'
import { DEGREE, EARTH_RADIUS_KM, geomagneticPole, invariantLatitude, type Vector } from '../physics/field.ts'
import { ALERT_PFU } from '../physics/flux.ts'
import { earthAngle, sunDirection, toInertial, type Orbit } from '../physics/orbit.ts'
import { createEarth } from './earth.ts'
import { createTrail } from './orbits.ts'
import { createCage, createProtons, createStars } from './protons.ts'
import type { createSpacecraft } from './spacecraft.ts'

const ICE = new T.Color(0x8fd2f0), HOT = new T.Color(0xff7d3c)
const UP = new T.Vector3(0, 1, 0), ORIGIN = new T.Vector3()
const GEO_RADIUS = 42164 / EARTH_RADIUS_KM
const GOES_PLACE = -.12 // illustrative place on its ring, in radians from the Sun side
const { clamp } = T.MathUtils

// Physics has z to the north, the scene has y. Earth radii instead of km.
const axes = ({ x, y, z }: Vector) => new T.Vector3(x, z, -y)

// 0 without protons, 1 for the strongest storm in the archive.
export const strength = (pfu: number) => clamp(Math.log10(Math.max(1, pfu)) / 4.5, 0, 1)

export type NearState = { date: Date, orbits: Orbit[], edge: number, pfu: number, seconds: number, detail: number }

// Earth with its magnetic shelter and the satellites, in the inertial frame.
export function createNear(viewport: T.IUniform, map: T.IUniform<T.Texture>, craft: ReturnType<typeof createSpacecraft>, stars: ReturnType<typeof createStars>) {
  const scene = new T.Scene()
  const earth = createEarth({ radius: 1, haze: .09, centre: ORIGIN, map, segments: 128 })
  const protons = createProtons(), cage = createCage(), field = new T.Group()
  field.add(protons.mesh, cage.mesh)
  earth.globe.add(field)
  const fleet = (['suncatcher', 'starcloud'] as const).map(kind => {
    const body = craft.build(kind), trail = createTrail(viewport)
    body.scale.setScalar(1.35)
    scene.add(body, trail.mesh)
    return { body, trail, place: new T.Vector3() }
  })
  const goes = craft.build('goes')
  goes.scale.setScalar(6)
  const ringPoints = Array.from({ length: 201 }, (_, i) =>
    new T.Vector3(Math.cos(i / 100 * Math.PI), 0, Math.sin(i / 100 * Math.PI)).multiplyScalar(GEO_RADIUS))
  const ring = new T.Line(new T.BufferGeometry().setFromPoints(ringPoints),
    new T.LineBasicMaterial({ color: 0x5f8ba6, transparent: true, opacity: .55 }))
  const lamp = new T.DirectionalLight(0xfff0dd, 3.4)
  scene.add(earth.group, goes, ring, stars.build(), lamp, new T.HemisphereLight(0xb9d3ea, 0x4a5a6c, 2.2))

  const at = (orbit: Orbit, date: Date) => {
    const place = toInertial(orbit.position(date), earthAngle(date))
    return { x: place.x / EARTH_RADIUS_KM, y: place.y / EARTH_RADIUS_KM, z: place.z / EARTH_RADIUS_KM }
  }
  const basis = new T.Matrix4(), forward = new T.Vector3(), out = new T.Vector3(), side = new T.Vector3()

  return {
    scene, fleet, goes: goes.position,
    // GOES flies far outside the other views and would only get in the way.
    showGoes(shown: boolean) { goes.visible = ring.visible = shown },
    update({ date, orbits, edge, pfu, seconds, detail }: NearState) {
      const angle = earthAngle(date), pole = geomagneticPole(date), sky = toInertial(pole, angle), power = strength(pfu)
      const sun = axes(sunDirection(date))
      earth.update({ seconds, angle, sun, pole: axes(pole), edge, storm: power * power, detail })
      field.quaternion.setFromUnitVectors(UP, axes(pole))
      protons.uniforms.uTime.value = seconds
      protons.uniforms.uEdge.value = edge
      protons.uniforms.uAmount.value = power ** 1.6
      cage.update(edge)
      lamp.position.copy(sun).multiplyScalar(10)

      fleet.forEach(({ body, trail, place }, i) => {
        const orbit = orbits[i]!, turn = orbit.minutesPerTurn * 60e3
        trail.update(share => {
          const spot = at(orbit, new Date(date.getTime() - (1 - share) * turn))
          const hot = pfu >= ALERT_PFU && invariantLatitude({ x: spot.x * EARTH_RADIUS_KM, y: spot.y * EARTH_RADIUS_KM, z: spot.z * EARTH_RADIUS_KM }, sky) > edge
          // The path fades behind the satellite, but an open stretch stays bright.
          const light = .5 + .5 * clamp((share - .55) / .45, 0, 1)
          return { point: axes(spot), color: (hot ? HOT : ICE).clone().multiplyScalar(hot ? Math.max(.9, light) : light) }
        })
        place.copy(axes(at(orbit, date)))
        out.copy(place).normalize()
        forward.copy(axes(at(orbit, new Date(date.getTime() + 5e3)))).sub(place)
        forward.addScaledVector(out, -forward.dot(out)).normalize()
        side.crossVectors(forward, out)
        body.position.copy(place)
        body.quaternion.setFromRotationMatrix(basis.makeBasis(forward, out, side))
      })
      const station = Math.atan2(-sun.z, sun.x) + GOES_PLACE
      goes.position.set(Math.cos(station), 0, -Math.sin(station)).multiplyScalar(GEO_RADIUS)
      goes.rotation.y = station
    },
    // A point on the shelter edge at a magnetic longitude.
    edgePoint(edge: number, turn: number) {
      const flat = Math.cos(edge * DEGREE)
      return new T.Vector3(flat * Math.cos(turn), Math.sin(edge * DEGREE), flat * Math.sin(turn)).applyMatrix4(field.matrixWorld)
    },
    // Where a satellite is a few minutes earlier or later, for the camera that rides with it.
    along: (orbit: Orbit, date: Date, minutes: number) => axes(at(orbit, new Date(date.getTime() + minutes * 60e3))),
    dispose() {
      for (const part of [earth, protons, cage, ...fleet.map(({ trail }) => trail)]) part.dispose()
      ring.geometry.dispose()
      ring.material.dispose()
    },
  }
}
