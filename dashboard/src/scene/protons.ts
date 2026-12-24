import * as T from 'three'
import { additive } from './blend.ts'
import { glow } from './glsl.ts'

const { degToRad, seededRandom } = T.MathUtils
const STREAKS = 4200

// Illustrative streaks that run down the open field lines into both polar zones.
// Along a dipole line r = L sin²θ, so a streak that lands at θ0 passes sin θ = sqrt(r) sin θ0.
export function createProtons() {
  const seeds: number[] = [], share: number[] = [], tail: number[] = []
  for (let i = 0; i < STREAKS; i++) {
    const landing = seededRandom(), turn = seededRandom() * Math.PI * 2, phase = seededRandom()
    const south = seededRandom() < .5 ? -1 : 1
    for (const end of [0, 1]) {
      seeds.push(landing, turn, phase * south + (south < 0 ? -1e-6 : 0))
      share.push(i / STREAKS)
      tail.push(end)
    }
  }
  const geometry = new T.BufferGeometry()
  geometry.setAttribute('position', new T.Float32BufferAttribute(seeds, 3))
  geometry.setAttribute('share', new T.Float32BufferAttribute(share, 1))
  geometry.setAttribute('tail', new T.Float32BufferAttribute(tail, 1))
  const uniforms = { uTime: { value: 0 }, uEdge: { value: 60 }, uAmount: { value: 0 } }
  const material = new T.ShaderMaterial({
    uniforms, ...additive,
    vertexShader: /* glsl */`
      uniform float uTime, uEdge, uAmount;
      attribute float share, tail;
      varying float vLight;
      void main() {
        float hemisphere = position.z < 0. ? -1. : 1., phase = abs(position.z);
        float landing = sin(radians(90. - uEdge) * sqrt(position.x) * .98);
        float from = min(7.5, .96 / (landing * landing));
        float run = fract(phase + uTime * (.07 + .06 * fract(phase * 7.)));
        float r = max(1., mix(from, 1., run) + (1. - tail) * .09);
        float colatitude = asin(min(1., sqrt(r) * landing));
        vec3 point = vec3(sin(colatitude) * cos(position.y), hemisphere * cos(colatitude), sin(colatitude) * sin(position.y)) * r;
        vLight = step(share, uAmount) * smoothstep(0., .3, run) * (.35 + .65 * tail) * mix(1., .45, smoothstep(2., 6., r));
        gl_Position = projectionMatrix * modelViewMatrix * vec4(point, 1.);
      }`,
    fragmentShader: /* glsl */`
      varying float vLight;
      ${glow}
      void main() {
        if (vLight < .01) discard;
        gl_FragColor = emit(vec3(1., .60, .30) * vLight);
      }`,
  })
  const mesh = new T.LineSegments(geometry, material)
  mesh.frustumCulled = false
  mesh.renderOrder = 4
  return { mesh, uniforms, dispose() { geometry.dispose(); material.dispose() } }
}

// Magnetic field lines at the edge of the shelter, y along the dipole.
export function createCage() {
  const material = new T.LineBasicMaterial({ color: 0x6fb6d8, opacity: .2, transparent: true, depthWrite: false, blending: T.AdditiveBlending })
  const mesh = new T.LineSegments(new T.BufferGeometry(), material)
  let drawn = 0
  return {
    mesh,
    update(edge: number) {
      if (edge === drawn) return
      drawn = edge
      const points: number[] = [], lines = 20, steps = 90
      for (let j = 0; j < lines; j++) {
        const turn = j / lines * Math.PI * 2
        const at = (i: number) => {
          const latitude = degToRad(-edge + 2 * edge * i / steps)
          const r = (Math.cos(latitude) / Math.cos(degToRad(edge))) ** 2
          return [r * Math.cos(latitude) * Math.cos(turn), r * Math.sin(latitude), r * Math.cos(latitude) * Math.sin(turn)]
        }
        for (let i = 0; i < steps; i++) points.push(...at(i), ...at(i + 1))
      }
      mesh.geometry.dispose()
      mesh.geometry = new T.BufferGeometry().setAttribute('position', new T.Float32BufferAttribute(points, 3))
    },
    dispose() { mesh.geometry.dispose(); material.dispose() },
  }
}

export function createStars() {
  const points: number[] = []
  for (let i = 0; i < 1500; i++) {
    const height = seededRandom() * 2 - 1, turn = seededRandom() * Math.PI * 2, flat = Math.sqrt(1 - height * height)
    points.push(flat * Math.cos(turn) * 40, height * 40, flat * Math.sin(turn) * 40)
  }
  const geometry = new T.BufferGeometry().setAttribute('position', new T.Float32BufferAttribute(points, 3))
  const material = new T.PointsMaterial({ color: 0x8fa3b5, size: 1.4, sizeAttenuation: false, transparent: true, opacity: .7 })
  return { build: () => new T.Points(geometry, material), dispose() { geometry.dispose(); material.dispose() } }
}
