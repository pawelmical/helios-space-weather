import * as T from 'three'
import { additive } from './blend.ts'
import { glow, quiet } from './glsl.ts'

const { degToRad, seededRandom } = T.MathUtils
const STREAKS = 3000

// Illustrative streaks that run down the open field lines into both polar zones.
// Along a dipole line r = L sin²θ, so a streak that lands at θ0 passes sin θ = sqrt(r) sin θ0.
export function createProtons(margin: T.IUniform<number>) {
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
  const uniforms = { uTime: { value: 0 }, uEdge: { value: 60 }, uAmount: { value: 0 }, uMargin: margin }
  const material = new T.ShaderMaterial({
    uniforms, ...additive,
    vertexShader: /* glsl */`
      uniform float uTime, uEdge, uAmount, uMargin;
      ${quiet}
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
        // The last stretch above the air is the brightest.
        vLight *= 1. + 1.6 * exp(-(r - 1.) * 14.);
        vec4 seen = modelViewMatrix * vec4(point, 1.);
        gl_Position = projectionMatrix * seen;
        // Streaks right in front of the lens would cross the whole picture.
        vLight *= smoothstep(.12, .7, -seen.z) * quiet(gl_Position.x / gl_Position.w, uMargin);
      }`,
    fragmentShader: /* glsl */`
      varying float vLight;
      ${glow}
      void main() {
        if (vLight < .01) discard;
        gl_FragColor = emit(vec3(1., .42, .12) * vLight * 1.15);
      }`,
  })
  const mesh = new T.LineSegments(geometry, material)
  mesh.frustumCulled = false
  mesh.renderOrder = 4
  return { mesh, uniforms, dispose() { geometry.dispose(); material.dispose() } }
}

// Magnetic field lines at the edge of the shelter, y along the dipole.
export function createCage(margin: T.IUniform<number>) {
  const material = new T.ShaderMaterial({
    uniforms: { uMargin: margin }, ...additive,
    vertexShader: /* glsl */`
      uniform float uMargin;
      varying float vLight;
      ${quiet}
      void main() {
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
        vLight = quiet(gl_Position.x / gl_Position.w, uMargin);
      }`,
    fragmentShader: /* glsl */`
      varying float vLight;
      ${glow}
      void main() { gl_FragColor = emit(vec3(.16, .47, .69) * vLight * .16); }`,
  })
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
