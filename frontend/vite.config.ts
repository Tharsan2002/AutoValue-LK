import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import tailwind from '@tailwindcss/vite'
import { resolveApiOrigin } from './src/api-origin'

export default defineConfig(({ command, mode, isPreview }) => {
  if (!isPreview) {
    const { VITE_API_BASE_URL } = loadEnv(mode, process.cwd(), 'VITE_')
    resolveApiOrigin(VITE_API_BASE_URL, command === 'serve')
  }
  return { plugins: [react(), tailwind()] }
})
