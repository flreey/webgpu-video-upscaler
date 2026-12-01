import { execFileSync } from 'node:child_process';
import { cpSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const libDir = join(root, 'lib');
const modelsDir = join(root, 'models');

rmSync(libDir, { recursive: true, force: true });
rmSync(modelsDir, { recursive: true, force: true });

execFileSync(process.execPath, [join(root, 'node_modules/typescript/bin/tsc'), '-p', 'tsconfig.lib.json'], {
  stdio: 'inherit',
  cwd: root,
});

// TypeScript does not rewrite string literals inside new URL('./engine.worker.ts', import.meta.url).
const indexPath = join(libDir, 'index.js');
const indexCode = readFileSync(indexPath, 'utf8');
const patched = indexCode.replace("'./engine.worker.ts'", "'./engine.worker.js'");
if (patched === indexCode) {
  throw new Error('Expected worker specifier "./engine.worker.ts" in lib/index.js');
}
writeFileSync(indexPath, patched);

// Guard: ensure no relative .ts specifiers remain in emitted JS or .d.ts files.
for (const file of readdirSync(libDir)) {
  if (!file.endsWith('.js') && !file.endsWith('.d.ts')) continue;
  const content = readFileSync(join(libDir, file), 'utf8');
  if (/['"]\.\/[^'"]+\.ts['"]/.test(content)) {
    throw new Error(`Found relative .ts specifier in emitted lib/${file}`);
  }
}

cpSync(join(root, 'public/models'), modelsDir, { recursive: true });
console.log('Built lib/ and copied models/ successfully.');
