import * as T from 'three'
import { square } from './glsl.ts'

// Generic hardware at an exaggerated size. The shapes are illustrative, not the real designs.
export type Craft = 'suncatcher' | 'starcloud' | 'goes' | 'observer'
type Size = [number, number, number]

const { seededRandom } = T.MathUtils

function drawn(size: number, paint: (pen: CanvasRenderingContext2D) => void, color = true) {
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = size
  paint(canvas.getContext('2d')!)
  const texture = new T.CanvasTexture(canvas)
  texture.wrapS = texture.wrapT = T.RepeatWrapping
  texture.anisotropy = 8
  if (color) texture.colorSpace = T.SRGBColorSpace
  return texture
}

// Solar cells: dark silicon with cut corners, thin fingers and two brighter bars.
const cellPicture = () => drawn(512, pen => {
  pen.fillStyle = '#7d8c9c'
  pen.fillRect(0, 0, 512, 512)
  const step = 128
  for (let x = 0; x < 512; x += step) for (let y = 0; y < 512; y += step) {
    const shade = seededRandom() * 10
    pen.fillStyle = `rgb(${10 + shade} ${22 + shade} ${58 + shade * 2})`
    pen.beginPath()
    pen.moveTo(x + 16, y + 4)
    for (const [dx, dy] of [[112, 4], [124, 16], [124, 112], [112, 124], [16, 124], [4, 112], [4, 16]] as const) pen.lineTo(x + dx, y + dy)
    pen.fill()
    pen.fillStyle = '#9fb4cc30'
    for (let i = 10; i < 124; i += 7) pen.fillRect(x + 4, y + i, 120, 1)
    pen.fillStyle = '#b9c7d6a0'
    for (const bar of [42, 84]) pen.fillRect(x + bar, y + 4, 2, 120)
  }
})

// Crumpled foil as a normal map: flat facets around random points.
function foilNormals() {
  const size = 256, spots = Array.from({ length: 420 }, () => [seededRandom() * size, seededRandom() * size, seededRandom() - .5, seededRandom() - .5] as const)
  return drawn(size, pen => {
    const image = pen.createImageData(size, size)
    const wrap = (d: number) => Math.min(Math.abs(d), size - Math.abs(d))
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
      let best = 1e9, tilt: readonly [number, number] = [0, 0]
      for (const [sx, sy, tx, ty] of spots) {
        const far = wrap(x - sx) ** 2 + wrap(y - sy) ** 2
        if (far < best) { best = far; tilt = [tx, ty] }
      }
      image.data.set([128 + tilt[0] * 105, 128 + tilt[1] * 105, 235, 255], (y * size + x) * 4)
    }
    pen.putImageData(image, 0, 0)
  }, false)
}

// What metal reflects in orbit: black sky, a bright blue Earth below and its thin edge.
function reflections(renderer: T.WebGLRenderer) {
  const scene = new T.Scene(), geometry = new T.SphereGeometry(5, 32, 24)
  const material = new T.ShaderMaterial({
    side: T.BackSide,
    vertexShader: 'varying vec3 v; void main() { v = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }',
    fragmentShader: /* glsl */`
      varying vec3 v;
      ${square}
      void main() {
        float up = normalize(v).y;
        vec3 light = mix(vec3(.30, .42, .60), vec3(.012, .016, .024), smoothstep(-.42, -.34, up));
        gl_FragColor = vec4(light + vec3(.3, .6, 1.) * exp(-square((up + .36) / .04)), 1.);
      }`,
  })
  scene.add(new T.Mesh(geometry, material))
  const maker = new T.PMREMGenerator(renderer), target = maker.fromScene(scene, .02)
  for (const part of [geometry, material, maker]) part.dispose()
  return target
}

export function createSpacecraft(renderer: T.WebGLRenderer) {
  const box = new T.BoxGeometry(1, 1, 1)
  const rod = new T.CylinderGeometry(.5, .5, 1, 10)
  const barrel = new T.CylinderGeometry(.5, .5, 1, 28, 1)
  const bell = new T.CylinderGeometry(.28, .5, 1, 24, 1, true)
  const dish = new T.SphereGeometry(1, 28, 10, 0, Math.PI * 2, 0, .95)
  const cellMap = cellPicture(), foilMap = foilNormals(), surround = reflections(renderer)
  const foil = new T.MeshStandardMaterial({ color: 0xd9a04e, roughness: .5, metalness: .85, normalMap: foilMap, normalScale: new T.Vector2(.32, .32), envMapIntensity: 1.5 })
  const cells = new T.MeshStandardMaterial({ map: cellMap, roughness: .28, metalness: .35, envMapIntensity: .9 })
  const metal = new T.MeshStandardMaterial({ color: 0xaeb8c0, roughness: .38, metalness: .8, side: T.DoubleSide, envMapIntensity: 1.3 })
  const white = new T.MeshStandardMaterial({ color: 0xc9ced2, roughness: .75, metalness: .05 })
  const dark = new T.MeshStandardMaterial({ color: 0x14181d, roughness: .5, metalness: .4 })

  function build(craft: Craft) {
    const body = new T.Group()
    const add = (geometry: T.BufferGeometry, material: T.Material, at: Size, size: Size, turn: Size = [0, 0, 0]) => {
      const mesh = new T.Mesh(geometry, material)
      mesh.position.set(...at)
      mesh.scale.set(...size)
      mesh.rotation.set(...turn)
      body.add(mesh)
      return mesh
    }
    const strut = (from: Size, to: Size, thick: number) => {
      const a = new T.Vector3(...from), b = new T.Vector3(...to), mesh = add(rod, metal, [0, 0, 0], [thick, a.distanceTo(b), thick])
      mesh.position.copy(a).lerp(b, .5)
      mesh.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), b.sub(a).normalize())
    }
    // A wing of `count` panels along z, held by a yoke. The panels lie flat, cells on both sides.
    const wing = (side: number, start: number, count: number, deep: number, long: number, y: number, x = 0) => {
      strut([x, y, side * (start - .012)], [x - deep * .36, y, side * start], .0011)
      strut([x, y, side * (start - .012)], [x + deep * .36, y, side * start], .0011)
      for (let i = 0; i < count; i++) {
        const z = side * (start + long / 2 + i * (long + .0014))
        add(box, metal, [x, y, z], [deep + .0010, .0009, long + .0006])
        add(box, cells, [x, y, z], [deep, .0014, long])
        if (i) for (const hinge of [-.3, .3]) add(rod, metal, [x + deep * hinge, y, z - side * (long / 2 + .0007)], [.0014, .0034, .0014], [0, 0, Math.PI / 2])
      }
    }
    // Local +y points away from Earth, except on an observer, where +x looks at the Sun.
    if (craft === 'suncatcher') {
      add(box, foil, [0, 0, 0], [.026, .017, .020])
      for (const y of [-.0088, .0088]) add(box, metal, [0, y, 0], [.0275, .0012, .0215])
      for (const x of [-.0132, .0132]) for (const z of [-.0102, .0102]) add(box, metal, [x, 0, z], [.0011, .0176, .0011])
      // Radiators face away from the wings and carry the heat of the computers.
      add(box, white, [0, .0146, 0], [.022, .0104, .0010])
      for (const x of [-.0075, 0, .0075]) add(box, metal, [x, .0146, 0], [.0006, .0106, .0014])
      for (const side of [-1, 1]) wing(side, .0225, 3, .0215, .0185, .002)
      // Round optics towards the neighbours and one antenna towards the ground.
      for (const z of [-.0055, .0055]) {
        add(barrel, dark, [-.0148, .0028, z], [.0062, .0048, .0062], [0, 0, Math.PI / 2])
        add(barrel, metal, [-.0170, .0028, z], [.0070, .0010, .0070], [0, 0, Math.PI / 2])
      }
      strut([.006, -.0095, 0], [.006, -.0135, 0], .0012)
      add(dish, white, [.006, -.0095, 0], [.0056, .0056, .0056], [Math.PI, 0, 0])
      strut([-.011, .009, .008], [-.020, .021, .010], .0005)
    }
    if (craft === 'starcloud') {
      add(box, metal, [0, 0, 0], [.022, .028, .022])
      add(box, foil, [0, -.006, 0], [.0228, .010, .0228])
      for (const side of [-1, 1]) wing(side, .020, 2, .026, .018, .012)
      add(box, white, [-.0118, .002, 0], [.0008, .022, .018])
      add(barrel, dark, [0, -.0165, 0], [.010, .006, .010])
    }
    if (craft === 'goes') {
      add(box, foil, [0, 0, 0], [.026, .030, .024])
      add(box, dark, [0, -.016, .003], [.010, .004, .010])
      strut([0, .002, .012], [0, .002, .030], .0016)
      for (let i = 0; i < 3; i++) add(box, cells, [0, .002, .040 + i * .0205], [.0014, .034, .019])
      strut([0, .010, -.012], [0, .016, -.055], .0010)
      add(dish, white, [.009, -.024, -.004], [.0105, .0105, .0105])
    }
    if (craft === 'observer') {
      add(box, foil, [0, 0, 0], [.028, .024, .022])
      for (const side of [-1, 1]) for (let i = 0; i < 2; i++) add(box, cells, [.004, 0, side * (.031 + i * .0245)], [.0016, .024, .023])
      strut([.004, 0, -.02], [.004, 0, .02], .0016)
      add(barrel, white, [.024, .003, 0], [.0125, .024, .0125], [0, 0, Math.PI / 2])
      add(barrel, dark, [.0363, .003, 0], [.0105, .0008, .0105], [0, 0, Math.PI / 2])
      add(dish, white, [-.018, .004, 0], [.013, .013, .013], [0, 0, Math.PI / 2])
    }
    return body
  }
  return {
    build, surroundings: surround.texture,
    dispose() { for (const item of [box, rod, barrel, bell, dish, cellMap, foilMap, surround, foil, cells, metal, white, dark]) item.dispose() },
  }
}
