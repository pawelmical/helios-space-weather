import * as T from 'three'
import { additive } from './blend.ts'
import { glow, square } from './glsl.ts'

// Screen-space line of constant CSS width between two moving points or along a fixed arc.
const vertex = /* glsl */`
uniform vec2 uViewport;
uniform float uWidth;
#ifdef STRAIGHT
uniform vec3 uFrom, uTo;
#endif
attribute float side, share;
attribute vec3 ahead;
varying float vShare, vSide, vDistance;
void main() {
  #ifdef STRAIGHT
  vec3 here = mix(uFrom, uTo, share), next = here + (uTo - uFrom) * .01;
  #else
  vec3 here = position, next = ahead;
  #endif
  vec4 a = projectionMatrix * viewMatrix * vec4(here, 1.), b = projectionMatrix * viewMatrix * vec4(next, 1.);
  vec2 along = (b.xy / b.w - a.xy / a.w) * uViewport;
  vec2 across = normalize(vec2(-along.y, along.x) + 1e-7);
  a.xy += across * side * (uWidth + 1.) / uViewport * a.w;
  vShare = share; vSide = side * (uWidth + 1.) / uWidth;
  vDistance = distance(here, cameraPosition);
  gl_Position = a;
}`
const fragment = /* glsl */`
uniform vec3 uColor;
uniform float uOpacity, uReach, uDash;
varying float vShare, vSide, vDistance;
${glow}
${square}
void main() {
  #ifdef STRAIGHT
  // The line grows from the observer to the front and softens at both ends.
  float shape = (1. - smoothstep(uReach - .02, uReach, vShare)) * smoothstep(.0, .09, vShare);
  shape *= mix(.42, 1., vShare);
  if (uDash > 0.) shape *= smoothstep(.35, .5, abs(fract(vShare * uDash) - .5) * 2.);
  #elif defined(EVEN)
  float shape = 1.;
  #else
  float shape = exp(-square((vShare - .5) / .16)) * .85 + .15;
  #endif
  float feather = 1. - smoothstep(.45, 1.1, abs(vSide));
  gl_FragColor = emit(uColor * shape * feather * uOpacity * smoothstep(.05, .4, vDistance));
}`

function ribbon(points: T.Vector3[], kind: 'STRAIGHT' | 'EVEN' | 'ARC', color: number, width: number, viewport: T.IUniform) {
  const count = points.length, positions: number[] = [], ahead: number[] = []
  const side: number[] = [], share: number[] = [], index: number[] = []
  points.forEach((point, i) => {
    const next = points[i + 1] ?? point.clone().multiplyScalar(2).sub(points[i - 1]!)
    for (const s of [-1, 1]) {
      positions.push(...point.toArray())
      ahead.push(...next.toArray())
      side.push(s)
      share.push(i / (count - 1))
    }
    if (i < count - 1) index.push(i * 2, i * 2 + 1, i * 2 + 2, i * 2 + 1, i * 2 + 3, i * 2 + 2)
  })
  const geometry = new T.BufferGeometry()
  geometry.setAttribute('position', new T.Float32BufferAttribute(positions, 3))
  geometry.setAttribute('ahead', new T.Float32BufferAttribute(ahead, 3))
  geometry.setAttribute('side', new T.Float32BufferAttribute(side, 1))
  geometry.setAttribute('share', new T.Float32BufferAttribute(share, 1))
  geometry.setIndex(index)
  const uniforms = {
    uViewport: viewport, uWidth: { value: width }, uColor: { value: new T.Color(color) },
    uOpacity: { value: 1 }, uReach: { value: 1 }, uDash: { value: 0 },
    uFrom: { value: new T.Vector3() }, uTo: { value: new T.Vector3(1, 0, 0) },
  }
  const material = new T.ShaderMaterial({
    uniforms, vertexShader: vertex, fragmentShader: fragment, side: T.DoubleSide,
    defines: { [kind]: '' }, ...additive,
  })
  const mesh = new T.Mesh(geometry, material)
  mesh.frustumCulled = false
  mesh.renderOrder = 6
  return { mesh, uniforms, dispose() { geometry.dispose(); material.dispose() } }
}

export function sightLine(color: number, viewport: T.IUniform) {
  const points = Array.from({ length: 40 }, (_, i) => new T.Vector3(i / 39, 0, 0))
  return ribbon(points, 'STRAIGHT', color, 1.35, viewport)
}

// Earth's orbit, brightest between L5 and L4 where the constellation stands.
export function orbit(viewport: T.IUniform) {
  const points = Array.from({ length: 193 }, (_, i) => {
    const angle = (i / 192 - .5) * Math.PI * 2
    return new T.Vector3(Math.cos(angle), 0, -Math.sin(angle))
  })
  return ribbon(points, 'ARC', 0x86b4d2, 1.1, viewport)
}

export const path = (points: T.Vector3[], color: number, width: number, viewport: T.IUniform) =>
  ribbon(points, 'EVEN', color, width, viewport)
