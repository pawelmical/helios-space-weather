import * as T from 'three'

// Add light and leave the alpha channel alone, so what lies behind is lit, not covered.
export const additive = {
  transparent: true, depthWrite: false, blending: T.CustomBlending,
  blendSrc: T.OneFactor, blendDst: T.OneFactor,
  blendSrcAlpha: T.ZeroFactor, blendDstAlpha: T.OneFactor,
} as const
