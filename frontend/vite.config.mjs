import vue from '@vitejs/plugin-vue'
import { cpSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

const local = (name) => fileURLToPath(new URL(name, import.meta.url))

export default {
  plugins: [
    vue(),
    {
      name: 'copy-licenses',
      writeBundle() {
        cpSync(local('./licenses'), local('../web/licenses'), { recursive: true })
      },
    },
  ],
  build: { outDir: '../web', emptyOutDir: true, chunkSizeWarningLimit: 1500 },
}
