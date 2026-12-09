// Bundle the demo into one self-contained HTML file that runs the simulation in the page.
// Output: dist/warte-demo.html

import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const read = (p) => readFile(root + p, 'utf8');

// Modules in dependency order. Local imports are dropped and `export` keywords removed.
const modules = ['src/core.js', 'src/sim.js', 'public/ui.js', 'public/demo.js'];
const strip = (src) => src
  .replace(/^import[^;]+from\s+'[^']+';\s*$/gm, '')
  .replace(/^export\s+(?=(const|function|class|async)\b)/gm, '');

const js = (await Promise.all(modules.map(read))).map(strip).join('\n');
const css = await read('public/styles.css');
let html = await read('public/index.html');

html = html
  .replace('<link rel="stylesheet" href="styles.css">', `<style>\n${css}</style>`)
  .replace('<script type="module" src="demo.js"></script>', `<script type="module">\nglobalThis.WARTE_MODE = 'local';\n${js}\n</script>`);

await mkdir(root + 'dist', { recursive: true });
await writeFile(root + 'dist/warte-demo.html', html);
console.log(`dist/warte-demo.html (${(html.length / 1024).toFixed(1)} KB)`);
