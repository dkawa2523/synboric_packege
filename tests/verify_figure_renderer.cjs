'use strict';
const assert=require('node:assert/strict'), fs=require('node:fs'), path=require('node:path'), vm=require('node:vm');
const source=['figure_detail.js','figure_render.js'].map(file=>fs.readFileSync(
  path.join(__dirname,'../pkgs/symbolic/src/ml_platform_symbolic',file),'utf8')).join('\n');
const node={}, browser={};
for(const environment of [node,browser]){
  vm.createContext(environment);
  vm.runInContext(source,environment);
}
const renderer=node.SymbolicFigures;
const glyph=c=>({advance:c==='i'?250:600,bounds:[0,-100,c==='i'?200:550,800],path:'M 0 0 H 500 V 700 H 0 Z'});
const atlas=figure=>({upem:1000,glyphs:Object.fromEntries([...renderer.collectGlyphs([figure])].map(c=>[c,glyph(c)])),
  identity:{sha256:'fixed-test-font'}});
let passed=0;
function test(name,run){run();passed++;console.log('PASS '+name);}
function figure(changes={}){
  return {id:'fixture',kind:'observed_prediction',collection:'method',title:'Observed vs predicted · A · Selection',
    x_label:'Observed [m]',y_label:'Predicted [m]',scope:'Conditions in HTML',models:[],reference:'identity',
    rows:[{x:0,y:1,series:'a',plotted:true},{x:1,y:2,series:'a',plotted:true}],...changes};
}
const render=(f,options={})=>renderer.renderFigure(f,atlas(f),options);
const visible=svg=>[...svg.matchAll(/\bdata-text="([^"]*)"/g)].map(m=>m[1]).join('|');
function legendBounds(svg){
  return svg.match(/<g data-legend="true"><rect x="([^"]+)" y="([^"]+)" width="([^"]+)" height="([^"]+)"/)?.slice(1).map(Number);
}
function plotBounds(svg){
  return ['left','right','top','bottom'].map(side=>Number(svg.match(new RegExp('data-plot-'+side+'="([^"]+)"'))[1]));
}
test('Node and offline browser use identical geometry and glyph paths',()=>{
  const f=figure(),font=atlas(f), svg=renderer.renderFigure(f,font);
  assert.equal(svg,browser.SymbolicFigures.renderFigure(f,font));
  assert(svg.includes('<use href="#fixture-g'));
  assert(!svg.includes('<text'));
  assert(!svg.includes('font-family'));
  const numbers=(keys)=>keys.map(key=>Number(svg.match(new RegExp('data-plot-'+key+'="([^"]+)"'))[1]));
  const [left,right,top,bottom]=numbers(['left','right','top','bottom']);
  assert.equal(right-left,bottom-top);
  assert(svg.includes('data-reference="identity"'));
});
test('font advance and ink bounds use the same explicit glyph record',()=>{
  const t=renderer.makeText({upem:1000,glyphs:{i:glyph('i')}},'measure-');
  assert.equal(t.measure('ii',20),10);
  assert.equal(JSON.stringify(t.bounds('ii',20)),JSON.stringify([0,-16,9,2]));
});
test('narrow figure titles wrap at word boundaries before splitting a long token',()=>{
  const f=figure({title:'Dictionary candidates (seed 17) · Selection'}),svg=render(f,{width:400});
  const heading=[...svg.matchAll(/data-context-line="\d+"[^>]*data-text="([^"]+)"/g)].map(m=>m[1]);
  assert(heading.length>1);
  assert.equal(heading.join(' '),f.title);
  assert(heading.at(-1).endsWith('Selection'));
});
test('method Pareto joins saved eligible points and preserves an independent frozen representative',()=>{
  const f=figure({kind:'selection_tradeoff',reference:null, title:'Method X · Selection',
    x_label:'Expression size [AST nodes]',y_label:'Selection RMSE [m]',rows:[
      {x:2,y:.8,series:'x',plotted:true,eligible:true,pareto:true},
      {x:3,y:.4,series:'x',plotted:true,eligible:true,pareto:true},
      {x:4,y:.4,series:'x',plotted:true,eligible:true,pareto:false,representative:true},
      {x:4,y:.7,series:'x',plotted:true,eligible:true,pareto:false},
      {x:2,y:.1,series:'x',plotted:true,eligible:false,pareto:false},
      {x:5,y:null,series:'x',plotted:false,plot_reason:'unavailable RMSE'}]});
  const svg=render(f);
  assert(svg.includes('data-pareto-front="true"'));
  assert(svg.includes('data-row="2" data-series="x" data-x="4" data-y="0.4" data-mark-role="representative"'));
  assert(svg.includes('data-mark-role="ineligible"'));
  assert(svg.includes('data-marker-shape="diamond"'));
  assert(svg.includes('data-marker-shape="cross"'));
  assert(!svg.includes('data-row="5"'));
  assert(svg.includes('data-source-row-indices="[0,1,2,3,4,5]"'));
  assert(!visible(svg).includes('unavailable RMSE'));
  const [left,right,top,bottom]=plotBounds(svg);
  const [x,y,w,h]=legendBounds(svg);
  assert(x>=left&&x+w<=right&&y>=top&&y+h<=bottom);
});
test('cross-method Pareto uses method colors and separates its legend from all saved points',()=>{
  const f=figure({kind:'selection_tradeoff',collection:'comparison',candidate_scope:'cross_method',reference:null,
    title:'Cross-method candidate Pareto front',x_label:'Expression size [AST nodes]',y_label:'Selection RMSE [m]',
    formula_subject_ids:[],series_order:['pysr','parfam'],series_colors:{pysr:'#005a9c',parfam:'#b84a00'},y_scale:'log',rows:[
      {x:2,y:.8,series:'pysr',method:'pysr',plotted:true,eligible:true,pareto:true},
      {x:3,y:.4,series:'parfam',method:'parfam',plotted:true,eligible:true,pareto:true,representative:true},
      {x:4,y:.6,series:'parfam',method:'parfam',plotted:true,eligible:true},
      {x:5,y:1,series:'pysr',method:'pysr',plotted:true,eligible:false}]});
  const svg=render(f,{width:400}), [, , ,bottom]=plotBounds(svg);
  assert(legendBounds(svg)[1]>bottom);
  assert(svg.includes('data-y-scale="log"'));
  assert(/<path d="M [^"]+ H [^"]+ V [^"]+"[^>]*data-pareto-front="true"/.test(svg));
  assert(svg.includes('stroke="#005a9c"')&&svg.includes('stroke="#b84a00"'));
  assert(svg.includes('data-pareto-highlight="true" data-source-row="1"'));
  assert(visible(svg).includes('PySR')&&visible(svg).includes('ParFam'));
  assert.equal((svg.match(/data-mark-role=/g)||[]).length,4);
  const zero=render({...f,y_scale:'linear',rows:[...f.rows,{...f.rows[3],x:6,y:0}]});
  assert(zero.includes('data-y-scale="linear"')&&zero.includes('data-y="0"'));
});
test('comparison preserves the sign and position of the archived differences',()=>{
  const f=figure({kind:'selection_pair_difference',collection:'comparison',reference:'zero',
    rows:[{x:1,y:-2,series:'a-b',left:'a',right:'b',plotted:true},{x:2,y:3,series:'a-b',left:'a',right:'b',plotted:true}]});
  const svg=render(f);
  assert(svg.includes('data-reference="zero"'));
  assert(svg.includes('data-mark-role="negative"')&&svg.includes('data-mark-role="positive"'));
  assert(svg.includes('data-marker-shape="down"')&&svg.includes('data-marker-shape="triangle"'));
});
test('exactly coincident method roles retain their saved positions, source rows and distinct marks',()=>{
  const f=figure({kind:'selection_tradeoff',reference:null,rows:[
    {x:3,y:.4,series:'x',plotted:true,eligible:true,pareto:true},
    {x:3,y:.4,series:'x',plotted:true,eligible:true,representative:true},
    {x:3,y:.4,series:'x',plotted:true,eligible:true},
    {x:3,y:.4,series:'x',plotted:true,eligible:false},
    {x:2,y:.8,series:'x',plotted:true,eligible:true,pareto:true}]});
  const svg=render(f);
  const marks=[...svg.matchAll(/<[^<>]+ data-center-x="([^"]+)" data-center-y="([^"]+)"[^<>]+ data-row="([0-3])"[^<>]+>/g)];
  assert.equal(marks.length,4);
  assert.equal(new Set(marks.map(([,x,y])=>`${x}|${y}`)).size,1);
  assert.equal((svg.match(/data-coincident-candidates="4"/g)||[]).length,1);
  assert(svg.includes('data-source-rows="[0,1,2,3]"'));
  const [,cx,cy]=marks[0];
  const [lx,ly,lw,lh]=legendBounds(svg);
  assert(Number(cx)+14<=lx||Number(cx)-14>=lx+lw||Number(cy)+14<=ly||Number(cy)-14>=ly+lh);
  assert.match(svg,/<circle[^>]+stroke-dasharray="2 2"[^>]+data-legend-marker/);
  assert.match(marks.find(mark=>mark[3]==='2')[0],/fill="none".*data-mark-role="candidate"/);
  assert(svg.indexOf('data-pareto-front="true"')<svg.indexOf('data-mark-role="candidate"'));
});
test('profile gaps retain evidence row positions without drawing artificial points',()=>{
  const f=figure({kind:'profile',collection:'request',reference:null,threshold:1.9,optimum_value:0,
    accepted_endpoints:{left:-1,right:1},endpoint_validation:{delta_nll:{left:1.9,right:1.9}},
    rows:[{x:-1,y:1.9,series:'a',plotted:true},{x:0,y:null,series:'a',plotted:false},{x:1,y:1.9,series:'a',plotted:true}]});
  const svg=render(f);
  assert(!svg.includes('data-segment="true"'));
  assert(!svg.includes('data-row="1"'));
  assert(svg.includes('data-source-row-indices="[0,1,2]"'));
  assert.equal((svg.match(/data-profile-endpoint=/g)||[]).length,2);
  assert(svg.includes('data-evidence="endpoint_validation.delta_nll.left"'));
  assert(svg.includes('data-reference="threshold"'));
});
test('saved lines stop at unsupported rows and keep explicit interval ends',()=>{
  const f=figure({geometry:'line',reference:null,rows:[
    {x:0,y:0,series:'a',plotted:true},{x:1,y:1,series:'a',plotted:true},
    {x:2,y:1,series:'a',plotted:true,supported:false},{x:3,y:1,series:'a',plotted:true},
    {x:4,x_end:7,y:2,series:'a',plotted:true}]});
  const svg=render(f);
  assert.deepEqual([...svg.matchAll(/data-segment="true" data-source-row="(\d+)"/g)].map(match=>match[1]),['1','4']);
  assert(!svg.includes('data-row="2"'));
  assert(svg.includes('data-source-row-indices="[0,1,2,3,4]"'));
});
test('saved grids reserve measured space for color ticks and show unavailable cells',()=>{
  const f=figure({kind:'detail',collection:'request',reference:null,geometry:'grid',
    color_center:0,value_label:'Finite four-point contrast [N]',label_cells:true,rows:[
      {x:0,y:0,z:1.23456e105,plotted:true},{x:1,y:0,z:0,plotted:true},
      {x:0,y:1,z:-1.23456e105,plotted:true},{x:1,y:1,z:null,plotted:false}]});
  const font=atlas(f),svg=renderer.renderFigure(f,font,{width:400}),metrics=renderer.makeText(font,'test-');
  const tickEdges=[...svg.matchAll(/data-colorbar-tick="[^"]+" data-text="([^"]+)"[^>]+data-text-x="([^"]+)"/g)]
    .map(([,label,x])=>Number(x)+metrics.measure(label,11));
  const titleX=Number(svg.match(/data-colorbar-label="true"[^>]+data-text-x="([^"]+)"/)[1]);
  assert.equal(tickEdges.length,3);
  assert(Math.max(...tickEdges)+7<titleX && titleX+8<400);
  assert.equal((svg.match(/data-grid-valid="true"/g)||[]).length,3);
  assert.match(svg,/data-row="3"[^>]*data-grid-valid="false"/);
  assert.match(svg,/data-grid-missing-key="true"[^>]*data-text="No value"/);
});
test('log response shades the Train range and breaks the candidate envelope at invalid rows',()=>{
  const f=figure({kind:'detail',collection:'request',geometry:'line',reference:null,x_scale:'log',reference_x_range:[.1,10],
    title:'Conditional response',title_subject_ids:['a'],subject_ids:['a','b'],models:[{candidate_id:'a',label:'E17'},{candidate_id:'b',label:'E28'}],
    rows:[{x:.1,y:.4,series:'a',candidate_id:'a',plotted:true,band_valid:true,band_lower:.3,band_upper:.6},
      {x:1,y:.3,series:'a',candidate_id:'a',plotted:true,band_valid:true,band_lower:.2,band_upper:.5},
      {x:10,y:null,series:'a',candidate_id:'a',plotted:false,band_valid:false},
      {x:100,y:.1,series:'a',candidate_id:'a',plotted:true,band_valid:true,band_lower:.1,band_upper:.4},
      {x:.1,y:.6,series:'b',candidate_id:'b',plotted:true},{x:1,y:.5,series:'b',candidate_id:'b',plotted:true},
      {x:100,y:.4,series:'b',candidate_id:'b',plotted:true}]
  });
  const svg=render(f,{equationIds:['a','b']});
  assert(svg.includes('data-x-scale="log"')&&svg.includes('data-train-range="true"'));
  assert.equal((svg.match(/data-candidate-range=/g)||[]).length,2);
  assert.match(visible(svg),/Conditional response · f1/);
  assert(!visible(svg).includes('E17'));
});
test('math axes occupy measured space and get local IDs',()=>{
  const f=figure({subject_ids:['a'],models:[{candidate_id:'a',label:'E1',display_name:'Saved equation A'}]});
  const asset={svg:'<svg width="100px" height="22px"><defs><path id="one" d="M 0 0 H 1"/></defs><use href="#one"/></svg>',width:100,height:22};
  for(const width of [400,1000]){
    const svg=render(f,{width,axisMath:{x:asset,y:asset}});
    assert(!svg.includes('data-chart-equation'));
    for(const axis of ['x','y'])assert(svg.includes('data-math-axis="'+axis+'"'));
    assert.equal(new Set([...svg.matchAll(/<use href="#(fixture-(?:x|y)-math-0)"/g)].map(m=>m[1])).size,2);
  }
  assert(!render(f,{axisMath:{x:{...asset,width:2000}}}).includes('data-math-axis="x"'));
});
test('crowded charts preserve points and move the legend below the axes',()=>{
  const styles=Array.from({length:4},(_,i)=>'Equation E'+i);
  const f=figure({geometry:'line',reference:null,rows:Array.from({length:100},(_,i)=>({
    x:i%10,y:Math.floor(i/10),series:String(i%4),series_label:styles[i%4],plotted:true}))});
  const svg=render(f,{width:400});
  assert(legendBounds(svg)[1]>plotBounds(svg)[3]);
  assert.equal((svg.match(/data-row=/g)||[]).length,100);
});
test('saved interval parity retains endpoints and source positions',()=>{
  const f=figure({collection:'request',rows:[{x:1,y:2,y_lower:1,y_upper:4,series:'a',plotted:true}]});
  const svg=render(f);
  assert(svg.includes('data-prediction-interval="true"'));
  assert(svg.includes('data-lower="1" data-upper="4"'));
});
test('coincident points preserve all original row IDs',()=>{
  const f=figure({rows:Array.from({length:20},(_,i)=>({x:i%10,y:i%10,series:'a',plotted:true}))});
  const svg=render(f);
  assert.equal((svg.match(/data-point-overlap="2"/g)||[]).length,20);
  assert.equal((svg.match(/data-row=/g)||[]).length,20);
  assert(svg.includes('data-source-rows="[0,10]"'));
});
test('coincident series use transparent layered marks at exactly the saved coordinate',()=>{
  const f=figure({geometry:'line',reference:null,rows:[
    {x:1,y:2,series:'a',plotted:true},{x:1,y:2,series:'b',plotted:true}]});
  const svg=render(f);
  assert(svg.match(/<circle[^>]+fill="#005A9C"[^>]+data-row="0"[^>]+data-source-rows="\[0,1\]"/));
  assert(svg.match(/<rect[^>]+fill="none" stroke="#B84A00"[^>]+data-row="1"[^>]+data-source-rows="\[0,1\]"/));
  const centers=[...svg.matchAll(/data-center-x="([^"]+)" data-center-y="([^"]+)"[^>]+ data-row="[01]"/g)];
  assert(centers.length===2&&centers[0][1]===centers[1][1]&&centers[0][2]===centers[1][2]);
});
test('selecting one scientific request retains only its direct saved partners',()=>{
  const index={common:[],subjects:{a:[0,3],b:[1,3,4],c:[2,4]},groups:[['a','b'],['b','c']],paired:[3,4],scope:null};
  const selection=renderer.selectRows(index,5,['a']);
  assert.equal(JSON.stringify(selection.indices),'[0,1,3]');
  assert.equal(JSON.stringify(selection.subject_ids),'["a","b"]');
});
test('only title, axes, and legend need visible glyphs from saved context',()=>{
  const f=figure({coefficient_role:'凍結係数点',models:[{candidate_id:'a',display_name:'β',source:{unused_native:'\u{10ffff}'}}],
    inference_conditions:['Exact model and likelihood assumptions'],rows:[
      {x:1,y:0,candidate_id:'a',series:'a',plotted:true},
      {x:2,y:null,candidate_id:'a',series:'a',plotted:false,invalid_reason:'λ条件'}]});
  const chars=renderer.collectGlyphs([f]),svg=render(f,{width:400});
  assert(chars.includes('β')&&!chars.includes('凍')&&!chars.includes('λ'));
  assert(!visible(svg).includes('Exact model and likelihood assumptions'));
  assert(svg.includes('Exact model and likelihood assumptions'));
  assert(svg.includes('data-layout="narrow"'));
});
test('both viewport widths show zero on mixed linear-log scales and preserve offsets',()=>{
  const mixed=figure({kind:'selection_tradeoff',reference:null,rows:[{x:1,y:0,series:'a',plotted:true},{x:2,y:0.001,series:'a',plotted:true},{x:3,y:1e9,series:'a',plotted:true}]});
  const offset=figure({rows:[{x:1e12,y:1e12+.01,series:'a',plotted:true},{x:1e12+.02,y:1e12+.03,series:'a',plotted:true}]});
  for(const width of [400,1000]){
    const log=render(mixed,{width}),zoomed=render(offset,{width});
    assert(log.includes('data-y-scale="symlog"')&&log.includes('data-tick="0"'));
    assert(visible(log).includes('log above'));
    const comparison=render({...mixed,collection:'comparison'},{width});
    assert(comparison.includes('data-y-scale="symlog"')&&comparison.includes('data-tick="0"'));
    assert(!comparison.includes('data-pareto-front'));
    assert(zoomed.includes('data-x-offset="1000000000000"'));
    assert(visible(zoomed).includes('Ticks + 1000000000000'));
    assert(!log.includes('NaN')&&!zoomed.includes('NaN'));
  }
});
test('comparison points preserve cohort axis ranges and equation markers across separate figures',()=>{
  const comparison=figure({collection:'comparison',series_order:['a','b'],
    series_labels:{a:'E1',b:'E2'},axis_ranges:{x:[0,10],y:[0,10]}});
  const points=(series,end)=>[{x:1,y:1,series,plotted:true},{x:end,y:end,series,plotted:true}];
  const point=svg=>svg.match(/<[^<>]+ data-center-x="([^"]+)" data-center-y="([^"]+)"[^<>]+ data-row="0"[^<>]+>/);
  for(const width of [400,1000]){
    const a=point(render({...comparison,rows:points('a',2)},{width}));
    const b=point(render({...comparison,rows:points('b',10)},{width,rowIndices:[0]}));
    assert.deepEqual(a.slice(1),b.slice(1));
    assert.match(a[0],/^<circle.*fill="#005A9C"/);
    assert.match(b[0],/^<rect.*fill="#B84A00"/);
  }
  assert.throws(()=>render({...comparison,rows:points('a',11)}),/axis range does not contain/);
});
test('report equation symbols survive a subset, reversed operands and axis order',()=>{
  const equation_symbols={a:2,b:14}, options={equationIds:['b','a']};
  const individual=figure({title:'Candidate diagnostic',subject_ids:['b'],title_subject_ids:['b'],equation_symbols:{b:14},
    models:[{candidate_id:'b',label:'Saved B'}], rows:[{x:1,y:2,series:'b',plotted:true}]});
  const diagnostic=render(individual,{equationIds:['b']});
  assert(visible(diagnostic).includes('Candidate diagnostic · f14'));
  const renamed=render({...individual,rows:[{...individual.rows[0],series:'Saved B',candidate_id:'b'}]},{equationIds:['b']});
  const style=svg=>svg.match(/<[^<>]+ data-row="0"[^<>]+>/)[0].match(/^<\w+|\b(?:fill|stroke|data-marker-shape)="[^"]+"/g);
  assert.deepEqual(style(diagnostic),style(renamed));
  const overlay=figure({title:'Observed vs predicted change',subject_ids:['a','b'],title_subject_ids:['a','b'],equation_symbols,
    models:individual.models,rows:[{x:1,y:2,series:'b',plotted:true},{x:2,y:1,series:'Baseline',series_label:'Baseline',candidate_id:'b',plotted:true}]});
  const overlaySVG=render(overlay,options);
  assert(visible(overlaySVG).includes('Observed vs predicted change · f2, f14'));
  assert(visible(overlaySVG).includes('Baseline'));
  assert.deepEqual(style(diagnostic),style(overlaySVG));
  const reversed=figure({kind:'selection_pair_difference',collection:'comparison',reference:'zero',
    title:'Prediction difference',subject_ids:['b','a'],title_subject_ids:['b','a'],equation_symbols,
    rows:[{x:1,y:2,series:'difference',plotted:true}]});
  assert(visible(render(reversed,options)).includes('Prediction difference · f14 − f2'));
  const matrix=figure({kind:'prediction_distance_matrix',collection:'comparison',reference:null,geometry:'grid',
    subject_ids:['a','b'],equation_symbols,
    x_ticks:[{value:1,label:'Saved A',subject_id:'a'},{value:2,label:'Saved B',subject_id:'b'}],
    y_ticks:[{value:1,label:'Saved B',subject_id:'b'},{value:2,label:'Saved A',subject_id:'a'}],
    rows:[{x:1,y:1,z:.1,plotted:true},{x:1,y:2,z:0,plotted:true},
      {x:2,y:1,z:0,plotted:true},{x:2,y:2,z:.1,plotted:true}]});
  const grid=render(matrix,options);
  assert(visible(grid).includes('f2')&&visible(grid).includes('f14')&&!visible(grid).includes('Saved A'));
  assert.match(grid,/&quot;equation_symbols&quot;:\{&quot;a&quot;:2,&quot;b&quot;:14\}/);
});
test('saved figure contexts retain signed zero and do not change the caller data',()=>{
  const f=figure({models:[{candidate_id:'a',parameters:[{name:'p',value:-0},{name:'q',value:0}]}]});
  const svg=render(f),raw=svg.match(/<metadata[^>]*>(.*?)<\/metadata>/s)[1]
    .replace(/&quot;/g,'"').replace(/&amp;/g,'&').replace(/&lt;/g,'<').replace(/&gt;/g,'>');
  const context=JSON.parse(raw);
  assert(Object.is(context.models[0].parameters[0].value,-0));
  assert(!Object.is(context.models[0].parameters[1].value,-0));
  assert(Object.is(f.models[0].parameters[0].value,-0));
});
test('axis supports extreme finite coordinates',()=>{
  renderer.axis([.2,9]).ticks.forEach((v,i)=>assert(Math.abs(v-[0,2,4,6,8][i])<1e-12));
  for(const values of [[-Number.MAX_VALUE,Number.MAX_VALUE],[-1.78e-15,8.88e-16],[1e12,1e12+.01]]){
    const result=renderer.axis(values);
    assert(Number.isFinite(result.lo)&&Number.isFinite(result.hi));
    assert(result.ticks.every(Number.isFinite));
  }
});
console.log(passed+' shared geometry checks passed');
