import * as T from 'three'
import { additive } from './blend.ts'
import { glow, noise, square } from './glsl.ts'

export type Maps = Record<'day' | 'night' | 'clouds', T.IUniform<T.Texture>>

const surface = /* glsl */`
uniform sampler2D uDay, uNight, uClouds;
uniform float uShoulder, uFloor;
uniform vec3 uSun;
uniform int uOctaves;
varying vec3 vObject, vWorld, vSurface;
${noise}
void main() {
  vec3 o = normalize(vObject), n = normalize(vSurface), view = normalize(cameraPosition - vWorld);
  vec2 uv = vec2(atan(-o.z, o.x) / 6.2831853 + .5, asin(clamp(o.y, -1., 1.)) / 3.14159265 + .5);
  // atan jumps at the antimeridian. Explicit gradients keep the seam out of the mipmaps.
  vec2 dx = dFdx(uv), dy = dFdy(uv);
  dx.x -= floor(dx.x + .5); dy.x -= floor(dy.x + .5);
  vec3 ground = textureGrad(uDay, uv, dx, dy).rgb;
  // Ice is almost evenly white on the map. Its own relief is drawn stronger, or it would be a blank sheet.
  float ice = smoothstep(.35, .7, min(ground.r, ground.b));
  float relief = dot((ground - textureLod(uDay, uv, 4.).rgb) * 1.6 + (textureLod(uDay, uv, 2.).rgb - textureLod(uDay, uv, 6.5).rgb) * 1.8, vec3(.3, .6, .1));
  ground = mix(ground, clamp(vec3(dot(ground, vec3(.3, .6, .1)) + relief - .06), .05, 1.) * vec3(.84, .94, 1.04), ice);
  float light = dot(n, uSun), day = smoothstep(-.10, .16, light);

  // The cloud map is soft from close by. Noise only breaks up edges that are already there.
  float cover = textureGrad(uClouds, uv, dx, dy).r;
  if (uOctaves > 0) cover = clamp(cover + fbm(o * 95., uOctaves) * 1.5 * cover * (1.25 - cover), 0., 1.);
  // Clouds throw a short shadow away from the Sun.
  vec3 east = normalize(cross(vec3(0., 1., 0.), n) + vec3(1e-9, 0., 0.)), north = cross(n, east);
  vec2 away = vec2(dot(uSun, east) / max(.12, length(o.xz)), dot(uSun, north)) * vec2(.5, 1.) * .0016;
  float shade = textureGrad(uClouds, uv + away, dx, dy).r * day;

  float sea = smoothstep(.0, .035, ground.b - ground.r) * (1. - smoothstep(.25, .5, ground.r));
  ground = mix(ground, ground * vec3(.62, .74, .80) + vec3(.001, .004, .009), sea);
  ground *= 1. - shade * (1. - cover) * .45;
  vec3 albedo = mix(ground, vec3(.80, .83, .86), cover * .92);

  vec3 warmth = mix(vec3(1., .52, .25), vec3(1., .97, .92), smoothstep(-.02, .32, light));
  vec3 color = albedo * warmth * smoothstep(-.06, .10, light) * (max(light, 0.) * 1.9 + .05);
  float glint = pow(max(dot(reflect(-uSun, n), view), 0.), 70.);
  color += warmth * glint * sea * (1. - cover) * .55 * day;
  // A faint light on the night side, so that the continents can still be read.
  color += albedo * vec3(.55, .74, 1.) * uFloor * (1. - day);
  float city = textureGrad(uNight, uv, dx, dy).r;
  color += vec3(1., .66, .32) * pow(city, 1.25) * 1.35 * smoothstep(.02, -.14, light) * (1. - cover * .75);

  // Air scatters blue light towards the limb.
  float rim = max(1. - max(dot(n, view), 0.), 0.); // rounding can take the product above 1
  color = mix(color, vec3(.10, .26, .60) * (day * .95 + .012), pow(rim, 3.2) * .72);
  // Like a camera set for the bright ice: highlights are held back, dark parts stay as they are.
  color /= 1. + color * uShoulder;
  gl_FragColor = vec4(color, 1.);
}`

// The glow is drawn on the inside of a larger sphere, so it also works from low orbit.
const air = /* glsl */`
uniform float uRadius, uReach;
uniform vec3 uCentre, uSun;
varying vec3 vWorld;
${glow}
${square}
void main() {
  vec3 ray = normalize(vWorld - cameraPosition), offset = cameraPosition - uCentre;
  vec3 closest = offset - ray * min(dot(offset, ray), 0.);
  float r = length(closest) / uRadius, light = dot(normalize(closest), uSun);
  float day = smoothstep(-.32, .5, light);
  float height = max(r - 1., 0.) / uReach;
  float shell = exp(-height * 6.5) * (1. - smoothstep(.55, 1., height)) * smoothstep(.985, 1., r);
  // Low sun reddens the air right at the edge of the night.
  vec3 tint = mix(vec3(.10, .30, .85), vec3(.85, .33, .10), exp(-square((light + .04) / .12)) * exp(-height * 14.) * .7);
  gl_FragColor = emit(tint * shell * (day * .95 + .018));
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

type Look = { radius: number, haze: number, centre: T.Vector3, maps: Maps, segments: number }
// `close` is the view from orbit: more cloud detail and an exposure that holds the ice back.
type Moment = { angle: number, sun: T.Vector3, close: boolean, octaves: number }

// `angle` turns the globe.
export function createEarth({ radius, haze, centre, maps, segments }: Look) {
  const sun = { value: new T.Vector3(1, 0, 0) }
  const uniforms = {
    uDay: maps.day, uNight: maps.night, uClouds: maps.clouds, uSun: sun,
    uShoulder: { value: .35 }, uFloor: { value: .03 }, uOctaves: { value: 0 },
  }
  const geometry = new T.SphereGeometry(radius, segments, segments * .75)
  const material = new T.ShaderMaterial({ uniforms, vertexShader: vertex, fragmentShader: surface })
  const shell = new T.SphereGeometry(radius * (1 + haze) * 1.02, 96, 64)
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
    update({ angle, sun: direction, close, octaves }: Moment) {
      globe.rotation.y = angle
      sun.value.copy(direction)
      uniforms.uShoulder.value = close ? 1.5 : .35
      uniforms.uFloor.value = close ? .075 : .06
      uniforms.uOctaves.value = octaves
    },
    dispose() { for (const item of [geometry, material, shell, shellMaterial]) item.dispose() },
  }
}
