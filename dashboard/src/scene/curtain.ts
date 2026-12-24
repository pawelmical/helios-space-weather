import * as T from 'three'
import { additive } from './blend.ts'
import { glow } from './glsl.ts'

const AROUND = 720, UP = 14
const TOP = 1.17 // Earth radii. Higher than both satellites, so Suncatcher M1 really flies through it.

// The edge of the magnetic shelter as a thin wall of light around each magnetic pole, y along the
// dipole. It stands on the field lines that land at the edge: r = L sin²θ. Straight, still threads
// keep it apart from an aurora, which is something else.
export function createCurtain() {
  const places: number[] = [], index: number[] = []
  for (const hemisphere of [1, -1]) {
    const first = places.length / 3
    for (let i = 0; i <= AROUND; i++) for (let j = 0; j <= UP; j++) places.push(i / AROUND, j / UP, hemisphere)
    for (let i = 0; i < AROUND; i++) for (let j = 0; j < UP; j++) {
      const a = first + i * (UP + 1) + j, b = a + UP + 1
      index.push(a, b, a + 1, b, b + 1, a + 1)
    }
  }
  const geometry = new T.BufferGeometry().setAttribute('position', new T.Float32BufferAttribute(places, 3)).setIndex(index)
  const uniforms = { uEdge: { value: 60 }, uLight: { value: 1 } }
  const material = new T.ShaderMaterial({
    uniforms, ...additive, side: T.DoubleSide,
    vertexShader: /* glsl */`
      uniform float uEdge;
      varying float vTurn, vUp, vNear;
      void main() {
        float r = mix(1.001, ${TOP.toFixed(2)}, position.y), turn = position.x * 6.2831853;
        float colatitude = asin(min(1., sqrt(r) * sin(radians(90. - uEdge))));
        vec3 point = vec3(sin(colatitude) * cos(turn), position.z * cos(colatitude), sin(colatitude) * sin(turn)) * r;
        vec4 world = modelMatrix * vec4(point, 1.);
        vTurn = position.x; vUp = position.y; vNear = distance(world.xyz, cameraPosition);
        gl_Position = projectionMatrix * viewMatrix * world;
      }`,
    fragmentShader: /* glsl */`
      uniform float uLight;
      varying float vTurn, vUp, vNear;
      ${glow}
      float hash(float n) { return fract(sin(n * 127.1) * 43758.5453); }
      float threads(float count) {
        float x = vTurn * count, cell = floor(x), blur = clamp(fwidth(x), .0, 1.);
        float line = smoothstep(.5, .0, abs(fract(x) - .5) * 1.4) * hash(mod(cell, count));
        return mix(line, .32, smoothstep(.35, 1., blur));
      }
      void main() {
        // Interpolation can overshoot at the rim of a triangle.
        float up = clamp(vUp, 0., 1.);
        float threaded = .16 + threads(360.) * .95 + threads(1150.) * .6;
        // Dim at the ground. A bright foot makes the edge look like the rim of a bowl from afar.
        float body = smoothstep(-.10, .30, up) * exp(-up * 2.2) * (1. - smoothstep(.55, 1., up)) * .36 * threaded;
        gl_FragColor = emit(vec3(.33, .72, .96) * body * uLight * smoothstep(.02, .22, vNear));
      }`,
  })
  const mesh = new T.Mesh(geometry, material)
  mesh.frustumCulled = false
  mesh.renderOrder = 4
  return { mesh, uniforms, dispose() { geometry.dispose(); material.dispose() } }
}
