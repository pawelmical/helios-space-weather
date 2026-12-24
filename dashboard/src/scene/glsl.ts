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

// Light added to the page behind the canvas: colour without coverage.
export const glow = /* glsl */`
vec4 emit(vec3 light) { return vec4(1. - exp(-light), 0.); }
`
