import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// base: './' — GitHub Pages의 저장소 하위 경로(/저장소명/)와 무관하게 동작
export default defineConfig({
  plugins: [react()],
  base: './',
})
