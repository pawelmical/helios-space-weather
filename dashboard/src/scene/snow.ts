import * as T from 'three'
import { quiet } from './glsl.ts'

const MOST = 3400 // hits that can be in play at once
const AREA = 640_000 // CSS px² that this number is meant for
const BUSY = .3 // share of its cycle that a hit is lit

// How many hits to draw for a measured flux: same logarithm as the timeline, 0 at 1 pfu and all of
// them at 10^4.5 pfu, just above the strongest storm in the archive.
export function snowfall(pfu: number, area: number) {
  const power = Math.min(1, Math.max(0, Math.log10(Math.max(1, pfu)) / 4.5))
  return Math.round(MOST * power ** 1.5 * Math.min(1, area / AREA))
}

// Protons that strike a camera leave white dots and short lines on the picture, as on the images
// of SOHO. Illustrative: this is not a picture from Suncatcher M1. Every hit has its own clock and
// a new place each time, so no part of the picture flashes repeatedly.
export function createSnow(margin: T.IUniform<number>) {
  const corner: number[] = [], seed: number[] = [], index: number[] = []
  for (let i = 0; i < MOST; i++) {
    for (const [x, y] of [[-1, -1], [1, -1], [-1, 1], [1, 1]] as const) {
      corner.push(x, y, 0)
      seed.push(T.MathUtils.seededRandom())
    }
    // One seed for the whole hit.
    seed.fill(seed[i * 4]!, i * 4, i * 4 + 4)
    index.push(i * 4, i * 4 + 1, i * 4 + 2, i * 4 + 1, i * 4 + 3, i * 4 + 2)
  }
  const geometry = new T.BufferGeometry()
  geometry.setAttribute('position', new T.Float32BufferAttribute(corner, 3))
  geometry.setAttribute('seed', new T.Float32BufferAttribute(seed, 1))
  geometry.setIndex(index)
  const uniforms = { uTime: { value: 0 }, uViewport: { value: new T.Vector2(1, 1) }, uMargin: margin }
  const material = new T.ShaderMaterial({
    uniforms, transparent: true, depthTest: false, depthWrite: false,
    vertexShader: /* glsl */`
      uniform float uTime, uMargin;
      ${quiet}
      uniform vec2 uViewport;
      attribute float seed;
      varying vec2 vAt, vSize;
      varying float vLight;
      float hash(float n) { return fract(sin(n) * 43758.5453); }
      void main() {
        float beat = uTime / (.55 + .7 * hash(seed * 311.7)) + hash(seed * 74.7), turn = floor(beat), age = fract(beat);
        float key = seed * 917.3 + turn * 1.618;
        vec2 place = vec2(hash(key), hash(key + 3.1)) * 2. - 1.;
        float angle = hash(key + 5.3) * 6.2831853, kind = hash(key + 7.7), pick = hash(key + 9.1);
        // Most protons hit head on and leave a dot. A few graze the sensor and leave a line.
        vec2 size = kind < .76 ? vec2(0., .75 + .8 * pick * pick) : vec2(2.5 + 15. * pick * pick * pick, .65); // half length, radius
        vLight = age < ${BUSY} ? (1. - smoothstep(${(BUSY * .35).toFixed(3)}, ${BUSY}, age)) * (.55 + .45 * hash(key + 11.9)) : 0.;
        // Fewer hits over the text, not fainter ones.
        if (hash(key + 13.7) * .88 + .121 > quiet(place.x, uMargin)) vLight = 0.;
        vSize = size;
        vAt = position.xy * (vec2(size.x, 0.) + size.y + 1.8);
        vec2 spot = vec2(cos(angle) * vAt.x - sin(angle) * vAt.y, sin(angle) * vAt.x + cos(angle) * vAt.y);
        gl_Position = vLight > 0. ? vec4(place + spot * 2. / uViewport, 0., 1.) : vec4(2., 2., 2., 1.);
      }`,
    fragmentShader: /* glsl */`
      varying vec2 vAt, vSize;
      varying float vLight;
      void main() {
        float far = length(vec2(max(abs(vAt.x) - vSize.x, 0.), vAt.y)) - vSize.y, hit = 1. - smoothstep(-.3, .6, far);
        // A thin dark rim keeps a hit readable on sunlit ice.
        float rim = (1. - smoothstep(.4, 1.7, far)) * .6;
        gl_FragColor = vec4(vec3(hit), max(hit, rim) * vLight);
      }`,
  })
  const mesh = new T.Mesh(geometry, material), scene = new T.Scene(), lens = new T.Camera()
  mesh.frustumCulled = false
  scene.add(mesh)
  let shown = 0
  return {
    viewport: uniforms.uViewport.value,
    // Eases towards the wanted number of hits, about half a second from calm to storm. True on the way.
    draw(renderer: T.WebGLRenderer, wanted: number, seconds: number, elapsed: number, cut: boolean) {
      shown = cut ? wanted : T.MathUtils.damp(shown, wanted, 5, elapsed)
      const settling = Math.abs(shown - wanted) > 1
      if (shown < 1) return settling
      uniforms.uTime.value = seconds
      geometry.setDrawRange(0, Math.round(shown) * 6)
      renderer.autoClear = false
      renderer.render(scene, lens)
      renderer.autoClear = true
      return settling
    },
    dispose() { geometry.dispose(); material.dispose() },
  }
}
