import {defineConfig} from 'vite'
import react from '@vitejs/plugin-react'
export default defineConfig({
  plugins:[react()],
  server:{host:'127.0.0.1',proxy:{'/api':'http://127.0.0.1:8765'}},
  build:{manifest:true,rollupOptions:{output:{manualChunks(id){
    // Keep the shared CJS runtime out of lazy math chunks, otherwise React's
    // helper import makes the entire formula engine an initial dependency.
    if(id.includes('commonjsHelpers'))return 'vendor'
    if(['react','react-dom','scheduler'].some(name=>id.includes('/node_modules/'+name+'/')))return 'react'
    if(id.includes('/node_modules/cytoscape/'))return 'graph'
    if(['react-markdown','remark-gfm','remark-math','rehype-katex'].some(name=>id.includes('/node_modules/'+name+'/')))return 'markdown'
  }}}},
})
