import {defineConfig} from 'vite';import react from '@vitejs/plugin-react';import tw from '@tailwindcss/vite';import {viteSingleFile} from 'vite-plugin-singlefile';
export default defineConfig(({mode})=>({plugins:[react(),tw(),mode==='single'&&viteSingleFile()]}));
