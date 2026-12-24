import * as T from 'three'

const SEGMENTS = 256
const vertex = /* glsl */`
uniform vec2 uViewport;
uniform float uWidth;
attribute vec3 ahead, tint;
attribute float side;
varying vec3 vTint;
varying float vSide;
void main() {
  vec4 a = projectionMatrix * viewMatrix * vec4(position, 1.), b = projectionMatrix * viewMatrix * vec4(ahead, 1.);
  vec2 along = (b.xy / b.w - a.xy / a.w) * uViewport;
  a.xy += normalize(vec2(-along.y, along.x) + 1e-7) * side * (uWidth + 1.) / uViewport * a.w;
  vTint = tint; vSide = side * (uWidth + 1.) / uWidth;
  gl_Position = a;
}`
const fragment = /* glsl */`
varying vec3 vTint;
varying float vSide;
void main() {
  gl_FragColor = vec4(vTint, 1. - smoothstep(.6, 1.1, abs(vSide)));
  #include <colorspace_fragment>
}`

// The path of one satellite over its last turn, redrawn as time moves. Constant width on screen.
export function createTrail(viewport: T.IUniform, width: number) {
  const geometry = new T.BufferGeometry(), count = (SEGMENTS + 1) * 2
  const attribute = (size: number) => new T.BufferAttribute(new Float32Array(count * size), size).setUsage(T.DynamicDrawUsage)
  const position = attribute(3), ahead = attribute(3), tint = attribute(3), side = attribute(1)
  const index: number[] = []
  for (let i = 0; i < count; i++) side.setX(i, i % 2 ? 1 : -1)
  for (let i = 0; i < SEGMENTS; i++) index.push(i * 2, i * 2 + 1, i * 2 + 2, i * 2 + 1, i * 2 + 3, i * 2 + 2)
  for (const [name, values] of Object.entries({ position, ahead, tint, side })) geometry.setAttribute(name, values)
  geometry.setIndex(index)
  const material = new T.ShaderMaterial({
    uniforms: { uViewport: viewport, uWidth: { value: width } }, vertexShader: vertex, fragmentShader: fragment,
    transparent: true, depthWrite: false, side: T.DoubleSide,
  })
  const mesh = new T.Mesh(geometry, material)
  mesh.frustumCulled = false
  mesh.renderOrder = 5
  return {
    mesh, segments: SEGMENTS,
    // `at` gives the point and its colour for a share of the turn, 1 being the satellite itself.
    update(at: (share: number) => { point: T.Vector3, color: T.Color }) {
      let previous: T.Vector3 | undefined
      for (let i = 0; i <= SEGMENTS; i++) {
        const { point, color } = at(i / SEGMENTS)
        for (const k of [i * 2, i * 2 + 1]) {
          position.setXYZ(k, point.x, point.y, point.z)
          tint.setXYZ(k, color.r, color.g, color.b)
          if (previous) ahead.setXYZ(k - 2, point.x, point.y, point.z)
        }
        if (i === SEGMENTS && previous) {
          const beyond = point.clone().multiplyScalar(2).sub(previous)
          for (const k of [i * 2, i * 2 + 1]) ahead.setXYZ(k, beyond.x, beyond.y, beyond.z)
        }
        previous = point
      }
      for (const values of [position, ahead, tint]) values.needsUpdate = true
    },
    dispose() { geometry.dispose(); material.dispose() },
  }
}
