import * as T from 'three'

// Generic hardware at an exaggerated size. The shapes are illustrative, not the real designs.
export type Craft = 'suncatcher' | 'starcloud' | 'goes' | 'observer'

export function createSpacecraft() {
  const box = new T.BoxGeometry(1, 1, 1)
  const boom = new T.CylinderGeometry(.0012, .0012, 1, 6).rotateX(Math.PI / 2)
  const tube = new T.CylinderGeometry(.0062, .0072, .030, 20, 1).rotateZ(Math.PI / 2)
  const dish = new T.SphereGeometry(.013, 20, 8, 0, Math.PI * 2, 0, 1.05)
  const foil = new T.MeshStandardMaterial({ color: 0xd9b47a, roughness: .45, metalness: .35 })
  const cells = new T.MeshStandardMaterial({ color: 0x35609e, roughness: .3, metalness: .4, emissive: 0x142a50 })
  const metal = new T.MeshStandardMaterial({ color: 0xcdd8e0, roughness: .36, metalness: .45, side: T.DoubleSide })

  function build(craft: Craft) {
    const body = new T.Group()
    const add = (geometry: T.BufferGeometry, material: T.Material, at: [number, number, number], size?: [number, number, number]) => {
      const mesh = new T.Mesh(geometry, material)
      mesh.position.set(...at)
      if (size) mesh.scale.set(...size)
      body.add(mesh)
      return mesh
    }
    // Local +y points away from Earth, except on an observer, where +x looks at the Sun.
    if (craft === 'suncatcher') {
      add(box, foil, [0, 0, 0], [.030, .022, .024])
      add(boom, metal, [0, .006, 0], [1, 1, .15])
      for (const side of [-1, 1]) for (const i of [0, 1]) add(box, cells, [0, .006, side * (.031 + i * .030)], [.026, .0014, .027])
      add(box, metal, [0, -.014, 0], [.012, .008, .012])
    }
    if (craft === 'starcloud') {
      add(box, metal, [0, 0, 0], [.022, .030, .022])
      for (const side of [-1, 1]) add(box, cells, [0, .012, side * .029], [.030, .0014, .034])
      add(box, foil, [0, -.017, 0], [.013, .005, .013])
    }
    if (craft === 'goes') {
      add(box, foil, [0, 0, 0], [.030, .034, .028])
      add(boom, metal, [0, 0, .030], [1, 1, .06])
      add(box, cells, [0, 0, .062], [.0014, .032, .058])
      add(dish, metal, [.008, -.028, -.004])
    }
    if (craft === 'observer') {
      add(box, foil, [0, 0, 0], [.030, .026, .024])
      add(boom, metal, [0, 0, 0], [1, 1, .13])
      for (const side of [-1, 1]) add(box, cells, [.004, 0, side * .044], [.0016, .024, .050])
      add(tube, metal, [.026, .003, 0])
      add(dish, metal, [-.027, .004, 0]).rotation.z = Math.PI / 2
    }
    return body
  }
  return { build, dispose() { for (const item of [box, boom, tube, dish, foil, cells, metal]) item.dispose() } }
}
