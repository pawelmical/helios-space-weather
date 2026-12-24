import * as T from 'three'
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js'
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js'
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js'
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js'

// The last steps of a frame: a soft glow on what is brighter than white, then tone mapping.
export function createFinish(renderer: T.WebGLRenderer) {
  renderer.toneMapping = T.NeutralToneMapping
  const composer = new EffectComposer(renderer, new T.WebGLRenderTarget(1, 1, { type: T.HalfFloatType, samples: 4 }))
  const picture = new RenderPass(new T.Scene(), new T.Camera())
  const bloom = new UnrealBloomPass(new T.Vector2(1, 1), .34, .62, 1), output = new OutputPass()
  for (const pass of [picture, bloom, output]) composer.addPass(pass)
  return {
    resize(width: number, height: number, ratio: number) {
      composer.setPixelRatio(ratio)
      composer.setSize(width, height)
    },
    set glow(on: boolean) { bloom.enabled = on },
    render(scene: T.Scene, lens: T.Camera) {
      picture.scene = scene
      picture.camera = lens
      composer.render()
    },
    dispose() { for (const part of [bloom, output, picture, composer]) part.dispose() },
  }
}
