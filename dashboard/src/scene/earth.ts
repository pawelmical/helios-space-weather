import * as T from 'three'
import { additive } from './blend.ts'
import { glow, noise } from './glsl.ts'

const surface = /* glsl */`
uniform sampler2D uMap;
uniform float uTime, uEdge, uStorm;
uniform vec3 uSun, uPole;
uniform int uOctaves;
varying vec3 vObject, vWorld, vSurface;
${noise}
void main() {
  vec3 o = normalize(vObject), n = normalize(vSurface), view = normalize(cameraPosition - vWorld);
  vec2 uv = vec2(atan(-o.z, o.x) / 6.2831853 + .5, asin(o.y) / 3.14159265 + .5);
  // atan jumps at the antimeridian. Explicit gradients keep the seam out of the mipmaps.
  vec2 dx = dFdx(uv), dy = dFdy(uv);
  dx.x -= floor(dx.x + .5); dy.x -= floor(dy.x + .5);
  vec3 map = textureGrad(uMap, uv, dx, dy).rgb;
  float light = dot(n, uSun);
  float day = smoothstep(-.09, .26, light);
  float rough = noise(o * 9.) * .5 + .5 + noise(o * 34.) * .35;
  float dry = exp(-pow((abs(o.y) - .38) / .16, 2.));
  vec3 land = mix(vec3(.10, .19, .075), vec3(.44, .335, .19), clamp(dry * .85 + rough * .22 - .08, 0., 1.));
  // Keep the coast sharp when the map is magnified.
  float shore = clamp(fwidth(map.r) * .8, .04, .3);
  vec3 ground = mix(vec3(.012, .062, .155), land, smoothstep(.5 - shore, .5 + shore, map.r));
  ground = mix(ground, vec3(.80, .88, .94), max(map.b, smoothstep(.985, .997, o.y)));
  vec3 q = o + vec3(0., uTime * .002, 0.);
  float swirl = noise(q * 3. + 5.);
  float cloud = smoothstep(.02, .42, fbm(q * vec3(4.6, 8., 4.6) + swirl * 1.7, uOctaves) + .05);
  ground = mix(ground, vec3(.90, .94, .97), cloud * .78);
  vec3 color = ground * (max(light, 0.) * 1.7 + .025) * vec3(1., .965, .90);
  color += vec3(1., .82, .58) * pow(max(dot(reflect(-uSun, n), view), 0.), 38.) * (1. - map.r) * (1. - cloud) * .35 * day;
  // Warm band where sunlight grazes the atmosphere.
  color += vec3(.34, .18, .09) * exp(-pow((light - .05) / .08, 2.)) * .1;
  // City lights are populated places from Natural Earth, not noise.
  color += vec3(1., .70, .36) * map.g * smoothstep(-.02, -.2, light) * (1. - cloud * .7) * .6;
  color += ground * vec3(.10, .16, .28) * (1. - day) * .42;
  float rim = pow(1. - max(dot(n, view), 0.), 2.7);
  color += vec3(.22, .52, .98) * rim * (day * .9 + .10);
  // The open zone around each magnetic pole: a line at its edge and a glow while protons come in.
  float latitude = degrees(asin(min(1., abs(dot(o, uPole)))));
  float zone = smoothstep(uEdge - 1.2, uEdge + 2., latitude);
  float curtain = .55 + .8 * max(0., noise(vec3(o * 13. + uTime * .12)) + .35);
  color += vec3(1., .40, .13) * zone * curtain * uStorm * .62;
  color += vec3(.64, .88, .99) * exp(-pow((latitude - uEdge) / .28, 2.)) * .55;
  gl_FragColor = vec4(pow(1. - exp(-color * 1.85), vec3(1. / 1.75)), 1.);
}`

// The glow is drawn on the inside of a larger sphere, so it also works from low orbit.
const air = /* glsl */`
uniform float uRadius, uReach;
uniform vec3 uCentre, uSun;
varying vec3 vWorld;
${glow}
void main() {
  vec3 ray = normalize(vWorld - cameraPosition), offset = cameraPosition - uCentre;
  vec3 closest = offset - ray * min(dot(offset, ray), 0.);
  float r = length(closest) / uRadius;
  float day = smoothstep(-.7, .75, dot(normalize(closest), uSun));
  float shell = exp(-max(r - .99, 0.) * 3.4 / uReach) * (1. - smoothstep(1. + uReach * .35, 1. + uReach, r));
  gl_FragColor = emit(vec3(.18, .47, 1.) * shell * (day * .93 + .07));
}`

const vertex = /* glsl */`
varying vec3 vObject, vWorld, vSurface;
void main() {
  vObject = position;
  vSurface = mat3(modelMatrix) * normal;
  vec4 world = modelMatrix * vec4(position, 1.);
  vWorld = world.xyz;
  gl_Position = projectionMatrix * viewMatrix * world;
}`

type Look = { radius: number, haze: number, centre: T.Vector3, map: T.IUniform<T.Texture>, segments: number }
type Moment = { seconds: number, angle: number, sun: T.Vector3, pole: T.Vector3, edge: number, storm: number, detail: number }

// `angle` turns the globe, `pole` is the magnetic pole in the axes of the globe itself.
export function createEarth({ radius, haze, centre, map, segments }: Look) {
  const sun = { value: new T.Vector3(1, 0, 0) }
  const uniforms = {
    uMap: map, uSun: sun, uPole: { value: new T.Vector3(0, 1, 0) },
    uTime: { value: 0 }, uEdge: { value: 60 }, uStorm: { value: 0 }, uOctaves: { value: 5 },
  }
  const geometry = new T.SphereGeometry(radius, segments, segments * .75)
  const material = new T.ShaderMaterial({ uniforms, vertexShader: vertex, fragmentShader: surface })
  const shell = new T.SphereGeometry(radius * (1 + haze) * 1.02, 64, 48)
  const shellMaterial = new T.ShaderMaterial({
    uniforms: { uRadius: { value: radius }, uReach: { value: haze }, uCentre: { value: centre }, uSun: sun },
    vertexShader: vertex, fragmentShader: air, side: T.BackSide, ...additive,
  })
  const globe = new T.Mesh(geometry, material), glowing = new T.Mesh(shell, shellMaterial), group = new T.Group()
  glowing.renderOrder = 3
  group.position.copy(centre)
  group.add(globe, glowing)
  return {
    group, globe,
    update(now: Moment) {
      globe.rotation.y = now.angle
      sun.value.copy(now.sun)
      uniforms.uPole.value.copy(now.pole)
      uniforms.uTime.value = now.seconds
      uniforms.uEdge.value = now.edge
      uniforms.uStorm.value = now.storm
      uniforms.uOctaves.value = now.detail
    },
    dispose() { for (const item of [geometry, material, shell, shellMaterial]) item.dispose() },
  }
}
