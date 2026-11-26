import readline from 'node:readline';
import './figure_detail.js';
import './figure_render.js';
const renderer=globalThis.SymbolicFigures;
for await (const line of readline.createInterface({input:process.stdin,crlfDelay:Infinity})) {
  if (!line.trim()) continue;
  const {operation='figure',figure,figures,font,options}=JSON.parse(line);
  try {
    const value=operation==='glyphs'?renderer.collectGlyphs(figures):renderer.renderFigure(figure,font,options);
    process.stdout.write(JSON.stringify({result:value})+'\n');
  } catch (error) {
    process.stdout.write(JSON.stringify({error:{message:error.message,kind:error.name}})+'\n');
  }
}
