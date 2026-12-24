import { defineConfig } from 'vite'

export default defineConfig({
  base: '/helios-space-weather/',
  build: { target: 'es2022', chunkSizeWarningLimit: 800 },
})
