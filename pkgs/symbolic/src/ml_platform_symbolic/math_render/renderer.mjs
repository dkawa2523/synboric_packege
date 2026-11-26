// One fixed-version process, one JSON request and result per input line.
import {createInterface} from 'node:readline';
import {render} from './vendor/mathjax.mjs';

async function main() {
  if (process.versions.node !== '24.18.0') {
    throw new Error(`Math rendering requires Node 24.18.0; found ${process.versions.node}`);
  }
  for await (const line of createInterface({input: process.stdin, crlfDelay: Infinity})) {
    if (!line.trim()) continue;
    const request = JSON.parse(line);
    if (typeof request.id !== 'string' || typeof request.latex !== 'string' ||
        !Number.isFinite(request.width) || request.width < 200 || request.width > 4000) {
      throw new Error('Invalid math rendering request');
    }
    try {
      const value = await render(request.latex, request.width);
      process.stdout.write(JSON.stringify({id: request.id, ...value}) + '\n');
    } catch (error) {
      throw new Error(`Equation ${JSON.stringify(request.id)}: ${error.message}`);
    }
  }
}
main().catch(error => {
  process.stderr.write(error.message + '\n');
  process.exitCode = 1;
});
