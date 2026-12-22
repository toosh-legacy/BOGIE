import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react()],
  // relative by default (works from any folder); the Pages workflow sets VITE_BASE=/BOGIE/
  base: process.env.VITE_BASE || './',
  // three.js lives in the lazily loaded 3D viewer chunk, not the main bundle
  build: { chunkSizeWarningLimit: 700 },
})
