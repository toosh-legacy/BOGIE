import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react()],
  base: './',
  // three.js lives in the lazily loaded 3D viewer chunk, not the main bundle
  build: { chunkSizeWarningLimit: 700 },
})
