import { defineConfig } from 'vite';

export default defineConfig({
  // Relative asset paths, so the built demo also works from a sub-folder (e.g. GitHub Pages).
  base: './',
  worker: { format: 'es' },
  // Dev only: scan the worker up front so Vite does not re-bundle its dependencies mid-session.
  optimizeDeps: { entries: ['index.html', 'src/**/*.worker.ts'] },
});
