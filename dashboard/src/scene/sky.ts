import * as T from 'three'
import { additive } from './blend.ts'
import { glow, quiet } from './glsl.ts'

const { seededRandom } = T.MathUtils
const FAR = 60, SPREAD = .5 // half the glare, in radians
const SIZE = .00465 // the real angular radius of the Sun from Earth, in radians

export function createStars() {
  const points: number[] = [], shades: number[] = []
  for (let i = 0; i < 2200; i++) {
    const height = seededRandom() * 2 - 1, turn = seededRandom() * Math.PI * 2, flat = Math.sqrt(1 - height * height)
    points.push(flat * Math.cos(turn) * 70, height * 70, flat * Math.sin(turn) * 70)
    // Few bright stars, many faint ones.
    const light = .05 + .5 * seededRandom() ** 5
    shades.push(light * .92, light * .96, light)
  }
  const geometry = new T.BufferGeometry()
  geometry.setAttribute('position', new T.Float32BufferAttribute(points, 3))
  geometry.setAttribute('color', new T.Float32BufferAttribute(shades, 3))
  const material = new T.PointsMaterial({ vertexColors: true, size: 1.6, sizeAttenuation: false, ...additive })
  return { build: () => new T.Points(geometry, material), dispose() { geometry.dispose(); material.dispose() } }
}

// The Sun as seen from Earth, in its true direction and size. Earth hides it like any other object.
export function createSunlight(margin: T.IUniform<number>) {
  const geometry = new T.PlaneGeometry(2, 2)
  const direction = { value: new T.Vector3(1, 0, 0) }
  const material = new T.ShaderMaterial({
    uniforms: { uSun: direction, uMargin: margin }, ...additive,
    vertexShader: /* glsl */`
      uniform vec3 uSun;
      uniform float uMargin;
      varying vec2 vAngle, vPlace;
      varying float vCalm;
      ${quiet}
      void main() {
        vec3 right = normalize(cross(uSun, vec3(0., 1., 0.))), up = cross(right, uSun);
        vAngle = position.xy * ${SPREAD};
        gl_Position = projectionMatrix * viewMatrix * vec4(cameraPosition + (uSun + right * vAngle.x + up * vAngle.y) * ${FAR.toFixed(1)}, 1.);
        vPlace = gl_Position.xw;
        vec4 centre = projectionMatrix * viewMatrix * vec4(cameraPosition + uSun, 1.);
        vCalm = centre.w > 0. ? max(0., (quiet(centre.x / centre.w, uMargin) - .12) / .88) : 0.;
      }`,
    fragmentShader: /* glsl */`
      uniform float uMargin;
      varying vec2 vAngle;
      varying vec2 vPlace;
      varying float vCalm;
      ${glow}
      ${quiet}
      void main() {
        float r = length(vAngle), soft = fwidth(r);
        float disc = 1. - smoothstep(${SIZE} - soft, ${SIZE} + soft, r);
        float glare = .00035 / (r * r + .0004) + .012 / (r + .03);
        glare *= 1. - smoothstep(.1, ${SPREAD}, r);
        // Once in every turn the Sun crosses the text. There it fades away.
        float calm = quiet(vPlace.x / vPlace.y, uMargin) * vCalm;
        gl_FragColor = emit(vec3(1., .96, .90) * (disc * 24. + glare * .9) * calm);
      }`,
  })
  const mesh = new T.Mesh(geometry, material)
  mesh.frustumCulled = false
  mesh.renderOrder = 1
  return { mesh, direction, dispose() { geometry.dispose(); material.dispose() } }
}
