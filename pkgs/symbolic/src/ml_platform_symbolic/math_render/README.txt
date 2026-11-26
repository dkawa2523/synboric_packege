Offline equation renderer

Runtime: Node 24.18.0, bundled @mathjax/src 4.1.3 and MathJax TeX font 4.1.3.
The enabled TeX packages are base, AMS, textmacros and textcomp. Original-name
text keeps standard TeX escaping; the text packages render reserved characters
and genuine backslashes/carets/tildes literally, rather than exposing escapes.
The generated SVG contains glyph paths, not external fonts. Text/CSV export and
viewing exported HTML/SVG/PNG do not require Node. Mathematical aliases are
display symbols only; full saved names, units and exact coefficients stay in
the presentation data and text exports.

Rebuild in a disposable directory with Node 24.18.0:
1. Copy package.json, runtime_entry.mjs and build.mjs there.
2. Copy vendor/package-lock.json there as package-lock.json.
3. npm ci --ignore-scripts --no-audit --no-fund
4. node build.mjs /absolute/path/to/package/math_render/vendor

Only the bundled runtime, lock, input inventory, license and manifest are shipped.
The npm dependencies not represented in bundle-inputs.json are not runtime code.
Source, wheel and image inventories must include the entire math_render tree.
