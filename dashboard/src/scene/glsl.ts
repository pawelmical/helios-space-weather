// Gradient noise with an integer hash. Written for this project, no external source.
export const noise = /* glsl */`
uvec3 hash3(uvec3 v) {
  v = v * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v ^= v >> 16u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return v;
}
vec3 gradient(ivec3 cell) {
  return vec3(hash3(uvec3(cell + 4096)) & 0xffffu) / 32767.5 - 1.;
}
float noise(vec3 p) {
  ivec3 i = ivec3(floor(p));
  vec3 f = fract(p), u = f * f * f * (f * (f * 6. - 15.) + 10.);
  vec4 near = vec4(
    dot(gradient(i), f),
    dot(gradient(i + ivec3(1, 0, 0)), f - vec3(1, 0, 0)),
    dot(gradient(i + ivec3(0, 1, 0)), f - vec3(0, 1, 0)),
    dot(gradient(i + ivec3(1, 1, 0)), f - vec3(1, 1, 0)));
  vec4 far = vec4(
    dot(gradient(i + ivec3(0, 0, 1)), f - vec3(0, 0, 1)),
    dot(gradient(i + ivec3(1, 0, 1)), f - vec3(1, 0, 1)),
    dot(gradient(i + ivec3(0, 1, 1)), f - vec3(0, 1, 1)),
    dot(gradient(i + ivec3(1, 1, 1)), f - vec3(1, 1, 1)));
  vec4 z = mix(near, far, u.z);
  vec2 y = mix(z.xy, z.zw, u.y);
  return mix(y.x, y.y, u.x);
}
float fbm(vec3 p, int octaves) {
  float sum = 0., weight = .5;
  for (int i = 0; i < octaves; i++) {
    sum += weight * noise(p);
    p = p * 2.03 + 11.7;
    weight *= .5;
  }
  return sum;
}
`

// Loose effects fade out towards the column of text on the left. `x` is a place in the picture, -1 to 1,
// and `margin` the share of the picture that the text takes.
export const quiet = /* glsl */`
float quiet(float x, float margin) { return margin > 0. ? mix(.12, 1., smoothstep(margin * .8, margin * 1.35, x * .5 + .5)) : 1.; }
`

// Light added to what is behind it. Values are linear and may exceed 1: finish.ts maps the tones.
export const glow = /* glsl */`
vec4 emit(vec3 light) { return vec4(light, 0.); }
`

// pow() is not defined for a base below zero, not even with the exponent 2.
export const square = /* glsl */`
float square(float x) { return x * x; }
`
