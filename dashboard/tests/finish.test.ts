import test from 'node:test'
import assert from 'node:assert/strict'
import { Vector2 } from 'three'
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js'
import { skipBroken } from '../src/scene/finish.ts'

test('the glow of this three.js version still has the line that keeps broken pixels out', () => {
  const { fragmentShader } = new UnrealBloomPass(new Vector2(1, 1), 1, 0, 1).materialHighPassFilter
  assert.equal(fragmentShader.split('texture2D( tDiffuse, vUv )').length, 2, 'it reads the picture once')
  assert.match(skipBroken(fragmentShader), /floatBitsToUint\(texel\)/)
})
