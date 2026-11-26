// Run in a disposable directory after npm ci --ignore-scripts, then copy only
// the resulting bundle, lock and upstream licenses into the package vendor tree.
import {build} from 'esbuild';
import {readFile, writeFile, mkdir, copyFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {join} from 'node:path';

const result = await build({
  entryPoints: ['runtime_entry.mjs'],
  outfile: 'mathjax.mjs',
  bundle: true,
  format: 'esm',
  platform: 'node',
  target: 'node24',
  minify: true,
  legalComments: 'inline',
  alias: {'#default-font/svg/default.js': '@mathjax/mathjax-tex-font/mjs/svg/default.js'},
  metafile: true,
});
await writeFile('bundle-inputs.json', JSON.stringify(result.metafile, null, 2) + '\n');
if (process.argv[2]) {
  const target = process.argv[2];
  await mkdir(target, {recursive: true});
  const files = {
    'mathjax.mjs': 'mathjax.mjs',
    'package-lock.json': 'package-lock.json',
    'bundle-inputs.json': 'bundle-inputs.json',
    'MathJax-LICENSE.txt': 'node_modules/@mathjax/src/LICENSE',
  };
  const inventory = {};
  for (const [name, source] of Object.entries(files)) {
    await copyFile(source, join(target, name));
    const bytes = await readFile(source);
    inventory[name] = {sha256: createHash('sha256').update(bytes).digest('hex'), size_bytes: bytes.length};
  }
  const lock = JSON.parse(await readFile('package-lock.json', 'utf8'));
  const packages = ['@mathjax/src', '@mathjax/mathjax-tex-font'].map(name => {
    const entry = lock.packages[`node_modules/${name}`];
    return {name, version: entry.version, source: entry.resolved, integrity: entry.integrity,
      license: 'Apache-2.0', license_file: 'MathJax-LICENSE.txt'};
  });
  await writeFile(join(target, 'manifest.json'), JSON.stringify({schema_version: 1,
    node_version: '24.18.0', bundler: {name: 'esbuild', version: '0.25.12', scope: 'build only, not runtime'},
    packages, files: inventory,
    scope: 'Pinned MathJax base/AMS/textmacros/textcomp layout and TeX glyph paths; internal original-name text is outlined with verified Noto JP by Python before strict SVG publication.',
  }, null, 2) + '\n');
}
