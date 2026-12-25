import * as T from 'three'
import { DRAWN } from './constellation.ts'
import { additive } from './blend.ts'
import { glow, noise, square } from './glsl.ts'

// Styled after extreme-ultraviolet solar images: mottled plasma, bright active regions,
// dark filaments and a limb that brightens because more corona lies along the line of sight.
const surface = /* glsl */`
uniform float uTime, uFlare, uSeeing;
uniform vec3 uSite, uSeen;
uniform int uOctaves;
varying vec3 vWorld, vNormal2;
${noise}
${square}
vec3 ramp(float x) {
  vec3 c = mix(vec3(.055, .010, .003), vec3(.33, .065, .010), smoothstep(0., .3, x));
  c = mix(c, vec3(.86, .29, .045), smoothstep(.22, .56, x));
  c = mix(c, vec3(1., .62, .20), smoothstep(.5, .8, x));
  c = mix(c, vec3(1., .90, .70), smoothstep(.76, 1.08, x));
  return c * (.72 + .5 * smoothstep(.7, 1.3, x));
}
void main() {
  vec3 n = normalize(vWorld), view = normalize(cameraPosition - vWorld);
  float mu = clamp(dot(normalize(vNormal2), view), 0., 1.); // rounding can take the product above 1
  // The equator turns faster than the poles.
  float turn = uTime * .022 * (1. - .22 * n.y * n.y);
  vec3 q = vec3(cos(turn) * n.x - sin(turn) * n.z, n.y, sin(turn) * n.x + cos(turn) * n.z);
  float slow = uTime * .045;
  vec3 warp = vec3(noise(q * 2.6 + slow), noise(q * 2.6 + 19.1 - slow), noise(q * 2.6 + 43.7 + slow));
  float mottle = fbm(q * 6.5 + warp * 2.1 + slow, uOctaves);
  float grain = fbm(q * 21. + warp * 5. + slow * 2.4, uOctaves);
  float web = 1. - abs(noise(q * 2.7 + warp * 1.5 - slow * .6)) * 5.;
  float gate = smoothstep(.02, .3, noise(q * 1.9 + 31.));
  // Active regions gather in two belts either side of the equator.
  float belts = exp(-square((abs(n.y) - .3) / .17));
  float region = smoothstep(.06, .34, noise(q * 2.35 + 7.3)) * belts;
  float knots = smoothstep(.0, .5, fbm(q * 13. + warp * 6. + slow * 1.5, uOctaves) + .12);
  float filament = smoothstep(.55, 1., web) * gate * (1. - region) * smoothstep(.95, .5, abs(n.y));
  float hole = smoothstep(.62, .95, abs(n.y) + warp.x * .3);
  float strands = 1. - abs(noise(q * 9. + warp * 4.5 + slow)) * 2.6;
  float heat = .43 + mottle * .55 + grain * .62 + strands * .10 + region * (.16 + knots * .5) - filament * .2 - hole * .2;
  // The region where the flare of the selected storm started.
  float reach = distance(n, uSite);
  float along = dot(n - uSite, normalize(cross(vec3(0., 1., 0.), uSite)));
  float ribbon = exp(-square((abs(n.y - uSite.y - .25 * along + warp.y * .08) - .035) / .028));
  heat += uFlare * (exp(-reach * reach * 26.) * (.45 + knots * .5) + ribbon * exp(-reach * reach * 34.) * 1.1);
  heat *= .74 + .34 * mu;
  vec3 light = ramp(heat);
  light += vec3(1., .47, .13) * pow(1. - mu, 2.6) * (.62 + mottle * .9);
  // The half that a chosen observer can see stays lit, up to 90° from the point below it.
  float seen = dot(n, uSeen), line = exp(-square(seen / .012));
  light = pow(max(1. - exp(-light * 1.45), 0.), vec3(1.86)) * 1.5;
  light *= mix(1., mix(.045, 1.12, smoothstep(-.012, .012, seen)), uSeeing);
  gl_FragColor = vec4(light + vec3(.37, .75, .97) * line * uSeeing * .8, 1.);
}`

// Brightness of the outer corona falls with r^-2.5, the same exponent HELIOS uses for the
// background in the archived generate_synthetic_cme_images(). Streamers are sampled in world space, so
// they stay attached to the Sun when the camera moves.
const corona = /* glsl */`
uniform float uTime, uRadius, uFlare, uSeeing;
uniform vec3 uSite, uSeen;
varying vec3 vWorld;
${noise}
${glow}
void main() {
  vec3 ray = normalize(vWorld - cameraPosition);
  vec3 closest = cameraPosition - ray * dot(cameraPosition, ray);
  float r = length(closest) / uRadius;
  vec3 dir = normalize(closest);
  float slow = uTime * .018;
  float sway = noise(dir * 2.2 + slow);
  float streamer = noise(dir * 3.1 + sway * .8 + vec3(0., slow, 0.)) * .5 + .5;
  float ray2 = noise(dir * 13. + sway * 2. - slow) * .5 + .5;
  float equator = mix(.55, 1.15, exp(-dir.y * dir.y * 3.2));
  float body = pow(max(r, .9), -2.5) * (.36 + 1.05 * pow(max(streamer, 0.), 2.4) * equator) * (.74 + .52 * ray2);
  float inner = exp(-(r - 1.) * 9.5) * (.75 + .5 * noise(dir * 8. + slow * 3.));
  float edge = 1. - smoothstep(2.2, 4.6, r);
  float flare = uFlare * exp(-distance(closest / uRadius, uSite) * 3.1);
  vec3 light = vec3(1., .60, .27) * body * .17 * edge + vec3(1., .40, .09) * inner * .42 + vec3(1., .74, .42) * flare * .5;
  light *= mix(1., mix(.25, 1., smoothstep(-.35, .35, dot(dir, uSeen))), uSeeing);
  gl_FragColor = emit(light);
}`

export function createSun() {
  const time = { value: 0 }, flare = { value: 0 }, octaves = { value: 4 }
  const site = { value: new T.Vector3(1, 0, 0) }, seen = { value: new T.Vector3(1, 0, 0) }, seeing = { value: 0 }
  const geometry = new T.SphereGeometry(DRAWN.sun, 72, 48)
  const material = new T.ShaderMaterial({
    uniforms: { uTime: time, uFlare: flare, uSite: site, uSeen: seen, uSeeing: seeing, uOctaves: octaves },
    vertexShader: /* glsl */`
      varying vec3 vWorld, vNormal2;
      void main() {
        vNormal2 = normal;
        vWorld = position;
        gl_Position = projectionMatrix * viewMatrix * vec4(position, 1.);
      }`,
    fragmentShader: surface,
  })
  const halo = new T.PlaneGeometry(2, 2)
  const haloMaterial = new T.ShaderMaterial({
    uniforms: { uTime: time, uFlare: flare, uSite: site, uSeen: seen, uSeeing: seeing, uRadius: { value: DRAWN.sun } },
    vertexShader: /* glsl */`
      uniform float uRadius;
      varying vec3 vWorld;
      void main() {
        // Face the camera through the centre of the Sun.
        vec3 forward = normalize(cameraPosition);
        vec3 right = normalize(cross(vec3(0., 1., 0.), forward)), up = cross(forward, right);
        vWorld = (right * position.x + up * position.y) * uRadius * 4.8;
        gl_Position = projectionMatrix * viewMatrix * vec4(vWorld, 1.);
      }`,
    fragmentShader: corona,
    ...additive,
  })
  const group = new T.Group()
  const disc = new T.Mesh(geometry, material), crown = new T.Mesh(halo, haloMaterial)
  crown.renderOrder = 2
  disc.frustumCulled = crown.frustumCulled = false
  group.add(disc, crown)
  return {
    group,
    update(seconds: number, flareSite: T.Vector3, flareAmount: number, detail: number) {
      site.value.copy(flareSite)
      time.value = seconds
      flare.value = flareAmount
      octaves.value = detail
    },
    // Where the chosen observer stands, and how far the other half is dimmed.
    look(from: T.Vector3, amount: number) {
      seen.value.copy(from).normalize()
      seeing.value = amount
    },
    dispose() { for (const item of [geometry, material, halo, haloMaterial]) item.dispose() },
  }
}
