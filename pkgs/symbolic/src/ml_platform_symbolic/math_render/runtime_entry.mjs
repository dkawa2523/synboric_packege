// Bundled with the pinned packages in package-lock.json. No browser or network.
import {mathjax} from '@mathjax/src/mjs/mathjax.js';
import {TeX} from '@mathjax/src/mjs/input/tex.js';
import {SVG} from '@mathjax/src/mjs/output/svg.js';
import {liteAdaptor} from '@mathjax/src/mjs/adaptors/liteAdaptor.js';
import {RegisterHTMLHandler} from '@mathjax/src/mjs/handlers/html.js';
import {MathJaxTexFont} from '@mathjax/mathjax-tex-font/mjs/svg.js';
import '@mathjax/src/mjs/input/tex/ams/AmsConfiguration.js';
import '@mathjax/src/mjs/input/tex/textmacros/TextMacrosConfiguration.js';
import '@mathjax/src/mjs/input/tex/textcomp/TextcompConfiguration.js';

const EM = 16;
const adaptor = liteAdaptor({fontSize: EM});
RegisterHTMLHandler(adaptor);
const tex = new TeX({
  packages: ['base', 'ams', 'textmacros', 'textcomp'],
  maxBuffer: 1000000,
  formatError(_jax, error) { throw new Error(`MathJax TeX error: ${error.message}`); },
});
const output = new SVG({
  fontData: MathJaxTexFont,
  fontCache: 'none',
  useXlink: false,
  displayOverflow: 'linebreak',
  linebreaks: {inline: false, width: '100%'},
});
const document = mathjax.document('', {InputJax: tex, OutputJax: output});

export async function render(latex, width) {
  const node = await document.convertPromise(latex, {display: true, em: EM, ex: EM / 2, containerWidth: width});
  const svg = adaptor.tags(node, 'svg')[0];
  if (!svg || adaptor.tags(node, 'mjx-merror').length) {
    throw new Error('MathJax produced an equation error');
  }
  const box = adaptor.getAttribute(svg, 'viewBox').split(/\s+/).map(Number);
  if (box.length !== 4 || !box.every(Number.isFinite) || box[2] <= 0 || box[3] <= 0) {
    throw new Error('MathJax produced invalid SVG dimensions');
  }
  const pixelWidth = box[2] * EM / 1000;
  const pixelHeight = box[3] * EM / 1000;
  // Native SVG paths use a 1000-unit em. Explicit pixel dimensions make the
  // browser and resvg use the same scale without an ambient font's ex metrics.
  adaptor.setAttribute(svg, 'width', `${pixelWidth.toFixed(4)}px`);
  adaptor.setAttribute(svg, 'height', `${pixelHeight.toFixed(4)}px`);
  adaptor.setAttribute(svg, 'color', '#203342');
  adaptor.setAttribute(svg, 'style', 'color:#203342;max-width:100%;height:auto;');
  const serialized = adaptor.outerHTML(svg);
  if (/data-mml-node="merror"/.test(serialized)) throw new Error('MathJax returned merror');
  // Internal text boxes are outlined by Python using a verified Noto JP face.
  // The public renderer still rejects all text/external font dependencies.
  return {svg: serialized, width: pixelWidth, height: pixelHeight, font_fallback: adaptor.tags(node, 'text').length > 0};
}
