import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const API_TARGET = process.env.VITE_API_TARGET || 'http://localhost:8000'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 3000,
    proxy: {
      '/images':         { target: API_TARGET, changeOrigin: true },
      '/analyze':        { target: API_TARGET, changeOrigin: true },
      '/upload_analyze': { target: API_TARGET, changeOrigin: true },
    },
  },
})
