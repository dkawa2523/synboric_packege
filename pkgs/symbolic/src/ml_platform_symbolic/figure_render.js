/* Saved-value geometry shared verbatim by Node and offline HTML. No model execution. */
(function (root) {
  'use strict';
  const finite = v => typeof v === 'number' && Number.isFinite(v);
  const esc = v => (typeof v==='number'&&Object.is(v,-0)?'-0.0':String(v ?? '')).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const attrs = obj => Object.entries(obj).filter(([,v]) => v !== undefined && v !== null).map(([k,v]) => ` ${k}="${esc(v)}"`).join('');
  function savedContextJSON(value){
    // SVG context is already JSON data. Preserve its IEEE zero sign without
    // sentinel strings or changing the canonical scientific storage owner.
    if(value===null)return 'null';
    if(typeof value==='number')return Object.is(value,-0)?'-0.0':JSON.stringify(value);
    if(typeof value==='string'||typeof value==='boolean')return JSON.stringify(value);
    if(Array.isArray(value))return '['+value.map(item=>item===undefined?'null':savedContextJSON(item)).join(',')+']';
    if(value&&typeof value==='object')return '{'+Object.entries(value).filter(([,item])=>item!==undefined).map(([key,item])=>JSON.stringify(key)+':'+savedContextJSON(item)).join(',')+'}';
    throw Error('Saved SVG context requires JSON values');
  }
  function tick(v) {
    const rounded=v.toPrecision(Math.abs(v)<.001 || Math.abs(v)>=100000 ? 3 : 6);
    return finite(Number(rounded))?Number(rounded).toString():rounded;
  }
  const blue = '#005A9C', orange = '#B84A00', teal = '#006D60', purple = '#6C4C9A';
  const ink = '#152532', axisColor = '#34434F', referenceColor = '#596C78', gridColor = '#DCE3EB';
  const colors = [blue, orange, teal, purple, '#79502F', '#365877'];
  const methodNames={mean:'Mean',linear:'Linear',dictionary:'Dictionary',pysr:'PySR',physo:'PhySO',torchsisso:'TorchSISSO',parfam:'ParFam',e2e:'E2E'};
  const visibleMethod = method => Object.hasOwn(methodNames,method)?methodNames[method]:method||'';
  const fields = ['candidate_id','subject_id','fit_subject_id','left','right','left_fit_subject_id','right_fit_subject_id','rival','saved_candidate_id'];
  const shapes = ['circle','square','triangle','diamond','pentagon','down'];
  const trainRangeStyle={label:'Train range',fill:'#dce3eb'}, candidateRangeStyle={label:'Candidate range',fill:'#b8d5e7'};
  const minimum = values => values.reduce((a,b)=>Math.min(a,b),Infinity);
  const maximum = values => values.reduce((a,b)=>Math.max(a,b),-Infinity);
  function axis(values, integer=false, nonnegative=false) {
    let low=minimum(values), high=maximum(values), scale=Math.max(Math.abs(low),Math.abs(high))||1;
    let lo=low/scale, hi=high/scale, pad=lo===hi?.05:(hi-lo)*.05, limit=Number.MAX_VALUE/scale;
    lo=Math.max(lo-pad,-limit);hi=Math.min(hi+pad,limit);if(nonnegative)lo=Math.max(0,lo);
    const log=Math.log10((hi-lo)/5)+Math.log10(scale), exponent=Math.floor(log), fraction=10**(log-exponent);
    let step=[1,2,5,10].find(v=>v>=fraction-1e-12)*10**(exponent-Math.log10(scale));
    if(integer){step=Math.max(step,1/scale);if(step*scale<Number.MAX_VALUE)step=Math.ceil(step*scale-1e-12*Math.max(step*scale,1))/scale;}
    const ticks=[];for(let i=Math.ceil(lo/step),end=Math.floor(hi/step);i<=end && ticks.length<100;i++){const v=i*step*scale;if(finite(v)&&!ticks.includes(v))ticks.push(v);}
    return {lo,hi,scale,ticks};
  }
  function offset(values){const lo=minimum(values), span=maximum(values)-lo;return finite(span)&&span>0&&Math.abs(lo)/span>=100?lo:0;}
  function selectRows(index,rowCount,subjects){
    const all=subjects===null;
    let focus=new Set(subjects||[]);if(index.scope)focus=new Set([...focus].filter(id=>index.scope.includes(id)));
    const related=new Set(),selected=new Set(all?Array.from({length:rowCount},(_,i)=>i):!index.scope||focus.size?index.common:[]),paired=new Set(index.paired);
    for(const group of index.groups)if(all||group.some(id=>focus.has(id)))for(const id of group)related.add(id);
    if(!all){for(const id of focus)for(const i of index.subjects[id]||[])selected.add(i);for(const id of related)if(!focus.has(id))for(const i of index.subjects[id]||[])if(!paired.has(i))selected.add(i);}
    if(index.scope)for(const id of all?index.scope:focus)related.add(id);
    for(const [id,positions]of Object.entries(index.subjects))if(positions.some(i=>selected.has(i)))related.add(id);
    return {indices:[...selected].sort((a,b)=>a-b),subject_ids:[...related].sort(),available:selected.size>0};
  }
  function makeText(font, prefix) {
    if(!font || !font.glyphs || !font.upem)throw Error('The fixed figure glyph atlas is missing');
    const used=new Set();
    function measure(value,size){let advance=0;for(const c of String(value)){if(font.collect&&!font.glyphs[c])font.glyphs[c]={advance:600,bounds:[0,-100,600,800],path:''};const g=font.glyphs[c];if(!g)throw Error('Missing original figure glyph U+'+c.codePointAt(0).toString(16));advance+=g.advance;}return advance*size/font.upem;}
    function bounds(value,size){measure(value,size);let advance=0,box=null;for(const c of String(value)){const g=font.glyphs[c],b=g.bounds;if(b){const current=[advance+b[0],-b[3],advance+b[2],-b[1]];box=box?[Math.min(box[0],current[0]),Math.min(box[1],current[1]),Math.max(box[2],current[2]),Math.max(box[3],current[3])]:current;}advance+=g.advance;}return (box||[0,0,0,0]).map(v=>v*size/font.upem);}
    function wrap(value,size,limit) {
      const lines=[];
      let line='';
      function fits(text) {
        const ink=bounds(text,size);
        return Math.max(measure(text,size),ink[2]-ink[0])<=limit;
      }
      for(const word of String(value).trim().split(/\s+/)){
        const together=line?line+' '+word:word;
        if(fits(together)){line=together;continue;}
        if(line){lines.push(line);line='';}
        if(fits(word)){line=word;continue;}
        for(const character of word){
          if(line&&!fits(line+character)){lines.push(line);line='';}
          line+=character;
        }
      }
      if(line)lines.push(line);
      return lines.length?lines:[''];
    }
    function text(x,y,value,size=16,extra={}){
      const label=String(value), anchor=extra['text-anchor']||'start', width=measure(label,size), start=anchor==='middle'?-width/2:anchor==='end'?-width:0;
      let advance=0,body='';for(const c of label){const g=font.glyphs[c];used.add(c);if(g.path)body+=`<use href="#${prefix}g${c.codePointAt(0).toString(16)}" transform="translate(${start+advance*size/font.upem},0) scale(${size/font.upem},${-size/font.upem})"/>`;advance+=g.advance;}
      const transform=extra.transform;delete extra.transform;delete extra['text-anchor'];
      return `<g${attrs({...extra,'data-text':label,'font-size':size,'data-text-x':x,'data-text-y':y,'data-text-size':size,'data-text-anchor':anchor,'data-text-rotation':transform,'aria-label':label,transform:(transform?transform+' ':'')+`translate(${x},${y})`})}><title>${esc(label)}</title>${body}</g>`;
    }
    const defs=()=>'<defs>'+[...used].map(c=>`<path id="${prefix}g${c.codePointAt(0).toString(16)}" d="${esc(font.glyphs[c].path)}"/>`).join('')+'</defs>';
    return {measure,bounds,wrap,text,defs};
  }
  function marker(x, y, style, data={}, tip='') {
    const {shape='circle', color=blue, radius=6, hollow=false, markerDash} = style;
    let tag = 'circle', geometry = {cx:x, cy:y, r:radius};
    if (shape === 'square') {
      tag = 'rect';
      geometry = {x:x-radius,y:y-radius,width:radius*2,height:radius*2};
    }
    if (shape === 'triangle' || shape === 'down') {
      const direction = shape === 'triangle' ? 1 : -1;
      tag = 'path';
      geometry = {d:`M ${x} ${y-direction*radius*1.3} L ${x-radius*1.18} ${y+direction*radius} L ${x+radius*1.18} ${y+direction*radius} Z`};
    }
    if (shape === 'diamond') {
      tag = 'path';
      geometry = {d:`M ${x} ${y-radius*1.25} L ${x+radius*1.25} ${y} L ${x} ${y+radius*1.25} L ${x-radius*1.25} ${y} Z`};
    }
    if (shape === 'cross') {
      tag = 'path';
      geometry = {d:`M ${x-radius} ${y-radius} l ${2*radius} ${2*radius} M ${x-radius} ${y+radius} l ${2*radius} ${-2*radius}`};
    }
    if (shape === 'pentagon' || shape === 'star') {
      tag = 'polygon';
      const count = shape === 'star' ? 10 : 5;
      geometry = {points:Array.from({length:count}, (_,i) => {
        const angle = -Math.PI/2+i*2*Math.PI/count, length = radius*((i%2 && count===10)?.52:1.25);
        return [x+Math.cos(angle)*length,y+Math.sin(angle)*length].join(',');
      }).join(' ')};
    }
    const outline = shape === 'cross' || hollow;
    return `<${tag}${attrs({...geometry,'data-marker-radius':radius,'data-marker-shape':shape,'data-center-x':x,'data-center-y':y,
      fill:shape==='cross'?'none':hollow?'white':color,stroke:outline?color:'white','stroke-width':outline?2.3:1.2,
      'stroke-dasharray':markerDash,...data})}>${tip?'<title>'+esc(tip)+'</title>':''}</${tag}>`;
  }
  const methodStyles = {
    candidate:{label:'Other eligible',shape:'circle',color:teal,radius:7},
    unknown:{label:'Eligibility unknown',shape:'square',color:referenceColor,hollow:true},
    pareto:{label:'Pareto front',shape:'circle',color:blue,radius:5,hollow:true,line:true},
    representative:{label:'Fixed representative',shape:'diamond',color:purple,radius:8},
    ineligible:{label:'Ineligible',shape:'cross',color:orange,radius:7}
  };
  const methodLayer = ['pareto','representative','candidate','unknown','ineligible'];
  const overlapStyle = {label:'Coincident candidates',shape:'circle',color:referenceColor,hollow:true,markerDash:'2 2'};
  const pairStyles = {
    positive:{label:'Left > right',shape:'triangle',color:blue},
    negative:{label:'Left < right',shape:'down',color:orange},
    equal:{label:'Equal predictions',shape:'circle',color:referenceColor,hollow:true}
  };
  const identityStyle = {label:'Observed = predicted',color:referenceColor,dash:'7 5',line:true,onlyLine:true};
  const profileStyles = {
    profile:{label:'Saved profile points',shape:'circle',color:blue,line:true},
    fit:{label:'Reference fit',shape:'star',color:ink,radius:8},
    endpoint:{label:'Accepted endpoint',shape:'diamond',color:orange,radius:8},
    threshold:{label:'Saved threshold',color:referenceColor,dash:'7 5',line:true,onlyLine:true}
  };
  function profileEvidence(f, rows) {
    const fit=finite(f.optimum_value)?f.optimum_value:null, endpoints=[];
    for(const side of ['left','right']){
      const value=f.accepted_endpoints?.[side];
      if(!finite(value))continue;
      const archived=f.endpoint_validation?.delta_nll?.[side], saved=rows.find(([,r])=>r.plotted&&r.x===value);
      const delta=f.profile_endpoint_y?.[side]??archived??saved?.[1].y;
      if(finite(delta))endpoints.push({side,value,delta,archived:archived??delta,row:saved?.[0],evidence:finite(archived)?'endpoint_validation.delta_nll.'+side:'saved_point'});
    }
    return {fit,endpoints};
  }
  function axisValues(f, key, values) {
    const range=f.axis_ranges?.[key];
    if(range===undefined)return values;
    if(!Array.isArray(range)||range.length!==2||!range.every(finite)||range[0]>range[1]
       ||values.some(value=>value<range[0]||value>range[1])){
      throw Error('The saved '+key+' axis range does not contain the plotted values');
    }
    return range;
  }
  function coordinates(f, valid, width, evidence, hints) {
    const tradeoff = f.kind === 'selection_tradeoff';
    let xs = valid.flatMap(([,r])=>[r.x,r.x_end].filter(finite)).concat(hints.x),
        ys = valid.flatMap(([,r])=>[r.y,r.y_lower,r.y_upper].filter(finite)).concat(hints.y);
    if (f.reference === 'zero') ys.push(0);
    if (finite(f.threshold)) ys.push(f.threshold);
    if (finite(evidence?.fit)) {xs.push(evidence.fit);ys.push(0);}
    for (const {value,delta} of evidence?.endpoints||[]) {xs.push(value);ys.push(delta);}
    xs=axisValues(f,'x',xs);
    ys=axisValues(f,'y',ys);
    if(f.reference==='identity')xs=ys=xs.concat(ys);
    const xLog=f.x_scale==='log';
    if(xLog&&xs.some(v=>v<=0))throw Error('A log x axis requires positive saved coordinates');
    const xOffset = xLog?0:offset(xs);
    const positive = ys.filter(v => v > 0);
    const spread = positive.length ? Math.log10(maximum(positive))-Math.log10(minimum(positive)) : 0;
    const scale = tradeoff && f.y_scale!=='linear' && minimum(ys)>=0 && positive.length &&
      (f.y_scale==='log'||spread>=(minimum(ys)>0?.5:2))
      ? (minimum(ys)>0 ? 'log' : 'symlog') : 'linear';
    const knee = scale === 'linear' ? null : minimum(positive);
    const yOffset = scale === 'linear' ? offset(ys) : 0;
    const xTransform = xLog?Math.log10:v=>v-xOffset;
    const yTransform = v => scale==='linear' ? v-yOffset : scale==='symlog' && v<=knee ? v/knee : Math.log10(v)-Math.log10(knee)+(scale==='symlog'?1:0);
    const integerX=tradeoff||f.axes?.x?.quantity==='row_index';
    const xa = axis(xs.map(xTransform),!xLog&&integerX,!xLog&&integerX&&!xOffset);
    let ya = axis(ys.map(yTransform),false,tradeoff&&scale!=='log'&&!yOffset);
    let yTicks = ya.ticks.map(v => v+yOffset);
    if (scale !== 'linear') {
      const first = Math.floor(Math.log10(knee)), last = Math.ceil(Math.log10(maximum(positive)));
      const step = Math.max(1,Math.ceil((last-first)/4)), powers=[];
      for (let p=first; p<=last; p+=step) if (p>=-323 && p<=308) powers.push(10**p);
      if (last<=308 && !powers.includes(10**last)) powers.push(10**last);
      if (scale==='symlog') yTicks=[0,knee,...powers.filter(v=>Math.log10(v)-Math.log10(knee)>=.5)];
      else if (spread >= 2) {
        yTicks=powers;
        ya=axis(ys.concat(yTicks).map(yTransform));
      } else {
        const top=maximum(positive), nice=[];
        for(let p=first;p<=last;p++)for(const multiple of [1,2,3,5,7]){
          const value=multiple*10**p;
          if(value>=knee&&value<=top)nice.push(value);
        }
        yTicks=nice.length>1?nice:ya.ticks.map(value=>10**(value+Math.log10(knee))).filter(value=>finite(value)&&value>0);
      }
    }
    let xTicks = xa.ticks.map(v=>v+xOffset);
    if(xLog){
      const first=Math.ceil(Math.log10(minimum(xs))), last=Math.floor(Math.log10(maximum(xs)));
      const step=Math.max(1,Math.ceil((last-first)/5)), powers=[];
      for(let exponent=first;exponent<=last;exponent+=step)powers.push(10**exponent);
      xTicks=(powers.length>1?powers:xTicks.map(exponent=>10**exponent)).filter(v=>finite(v)&&v>0);
    }
    if (width<=480 && xTicks.length>4) xTicks=[xTicks[0],xTicks[Math.floor(xTicks.length/2)],xTicks.at(-1)];
    xTicks=root.SymbolicFigureDetail?.ticks(f,'x',xTicks)??xTicks;
    yTicks=root.SymbolicFigureDetail?.ticks(f,'y',yTicks)??yTicks;
    return {xa,ya,xTicks,yTicks,xOffset,yOffset,knee,scale,xLog,xTransform,yTransform};
  }
  function path(d, extra={}) {
    return `<path${attrs({d,stroke:axisColor,'stroke-width':1.4,fill:'none',...extra})}/>`;
  }
  function fitMath(asset, width, height) {
    if (!asset || !finite(asset.width) || !finite(asset.height) || asset.width<=0 || asset.height<=0) return null;
    const scale=Math.min(1,width/asset.width,height/asset.height);
    return scale>=.8 ? {...asset,scale,width:asset.width*scale,height:asset.height*scale} : null;
  }
  function placeMath(asset,x,y,prefix,data={}) {
    // Frozen, validated MathJax art. Remap each local ID so repeated placements
    // cannot bind each other's glyphs. Offline HTML may share its own glyph atlas.
    const ids=new Map([...asset.svg.matchAll(/\bid="([^"]+)"/g)].map((m,i)=>[m[1],`${prefix}-math-${i}`]));
    const svg=asset.svg.replace(/\bid="([^"]+)"/g,(_,v)=>'id="'+ids.get(v)+'"')
      .replace(/\bhref="#([^"]+)"/g,(_,v)=>'href="#'+(ids.get(v)||v)+'"')
      .replace(/\baria-labelledby="([^"]+)"/g,(_,v)=>'aria-labelledby="'+v.split(' ').map(id=>ids.get(id)||id).join(' ')+'"');
    return `<g${attrs({...data,transform:`translate(${x},${y}) scale(${asset.scale})`})}>${svg}</g>`;
  }
  function equationLabels(f){
    if(f.kind==='selection_tradeoff'&&f.collection==='method')return new Map();
    const ids=new Set(f.formula_subject_ids||f.subject_ids||[]);
    const ordered=[...new Set([...(f.series_order||[]),...ids])];
    if(f.equation_symbols)return new Map(ordered.filter(id=>ids.has(id)&&Object.hasOwn(f.equation_symbols,id))
      .map(id=>[id,'f'+f.equation_symbols[id]]));
    return new Map(ordered.map((id,i)=>[id,'f'+(i+1)]).filter(([id])=>ids.has(id)));
  }
  function replacedLabels(f,labels){
    const result=new Map(),models=new Map((f.models||[]).map(model=>[model.candidate_id,model]));
    for(const [id,label]of labels)for(const previous of [f.series_labels?.[id],models.get(id)?.label])if(previous)result.set(previous,label);
    return result;
  }
  function equationTitle(f,labels){
    const related=(f.title_subject_ids||[]).map(id=>labels.get(id));
    const difference=related.length===2&&(f.kind==='selection_pair_difference'||
      ['path_difference','path_partial_difference','surface_difference'].includes(f.detail_kind));
    return related.length&&related.every(Boolean)?`${f.title} · ${related.join(difference?' − ':', ')}`:f.title;
  }
  function legendSample(item,x,y){
    if(item.fill)return `<rect${attrs({x,y:y-5,width:20,height:10,fill:item.fill,stroke:gridColor})}/>`;
    let body=item.line?path(`M ${x} ${y} h 22`,{stroke:item.color,'stroke-width':2.1,'stroke-dasharray':item.dash}):'';
    if(!item.onlyLine)body+=marker(x+11,y,{...item,radius:5},{'data-legend-marker':'true'});
    return body;
  }
  function legendLayout(T, items, width, inline=false) {
    if (!items.length) return null;
    const padding=11, fontSize=13, lineHeight=19;
    const singleColumnSpace=width-2*padding-43;
    const entries=items.map(item=>{
      if(!item.reference)return item;
      const nameWidth=T.measure(item.name,fontSize);
      const space=Math.min(inline?190:36,singleColumnSpace-nameWidth-8);
      const formula=(inline&&fitMath(item.inline,space,24))||fitMath(item.reference,space,19);
      return formula?{...item,formula,nameWidth}:item;
    });
    const longest = maximum(entries.map(item=>item.formula
      ?item.nameWidth+(item.name?8:0)+item.formula.width:T.measure(item.label,fontSize)));
    const columns=width>2*(longest+45)+18 && items.length>2?2:1;
    const colWidth=Math.min(longest+38,(width-2*padding-8)/columns);
    const measured=entries.map(item=>({...item,lines:item.formula?[]:T.wrap(item.label,fontSize,colWidth-35)}));
    const rowCount=Math.ceil(measured.length/columns);
    const rowHeights=Array.from({length:rowCount},(_,r)=>Math.max(...measured.slice(r*columns,(r+1)*columns)
      .map(item=>item.formula?Math.max(lineHeight,item.formula.height+5):item.lines.length*lineHeight)));
    return {padding,fontSize,lineHeight,columns,colWidth,entries:measured,rowHeights,width:2*padding+columns*colWidth,height:rowHeights.reduce((a,b)=>a+b,2*padding-5)};
  }
  function clearBox(marks,x,y,width,height) {
    return !marks.some(([mx,my])=>mx>x-15&&mx<x+width+15&&my>y-15&&my<y+height+15);
  }
  function legendSpot(layout,bounds,marks) {
    const {left,right,top,bottom}=bounds, {width,height}=layout;
    if(width>right-left-8||height>bottom-top-8)return null;
    for (const xf of [.98,.02,.5]) for (const yf of [.02,.98,.5]) {
      const x=left+(right-left-width)*xf, y=top+(bottom-top-height)*yf;
      if(clearBox(marks,x,y,width,height))return {x,y};
    }
    return null;
  }
  function legend(T, layout, spot, prefix) {
    const {x,y}=spot,{padding,fontSize,lineHeight,columns,colWidth,entries,rowHeights,width,height}=layout;
    let body=`<g data-legend="true"><rect${attrs({x,y,width,height,fill:'white',stroke:gridColor})}/>`;
    entries.forEach((item,i)=>{
      const ex=x+padding+(i%columns)*colWidth, slot=Math.floor(i/columns);
      const rowTop=y+padding+rowHeights.slice(0,slot).reduce((a,b)=>a+b,0);
      const ey=rowTop+(item.formula?(rowHeights[slot]-5)/2:6);
      body+=legendSample(item,ex,ey);
      if(item.formula){
        if(item.name)body+=T.text(ex+28,ey+4,item.name,fontSize,{fill:ink});
        body+=placeMath(item.formula,ex+28+item.nameWidth+(item.name?8:0),ey-item.formula.height/2,prefix+'legend-'+i,
          {'data-legend-equation':item.label,'aria-label':item.label});
      }
      item.lines.forEach((label,k)=>body+=T.text(ex+28,ey+4+k*lineHeight,label,fontSize,{fill:ink}));
    });
    return body+'</g>';
  }
  function pointLabels(T,points,styles,px,py,bounds,marks,prefix) {
    const {left,right,top,bottom}=bounds, labels=[], boxes=[];
    for(const [i,row]of points){
      const {label,name,reference}=styles.get(row.series);
      const formula=fitMath(reference,36,17);
      const nameWidth=formula&&name?T.measure(name,13)+7:0;
      const width=formula?nameWidth+formula.width:T.measure(label,13);
      const height=formula?Math.max(15,formula.height):15;
      const cx=px(row.x),cy=py(row.y);
      for(const [x,y]of [[cx+18,cy-6],[cx-width-18,cy-6],[cx-width/2,cy-36],[cx-width/2,cy+18]]){
        if(x<left+2||x+width>right-2||y<top+2||y+height>bottom-2||!clearBox(marks,x,y,width,height))continue;
        if(boxes.some(([lx,ly,lw,lh])=>x<lx+lw+4&&lx<x+width+4&&y<ly+lh+3&&ly<y+height+3))continue;
        if(formula){
          if(name)labels.push(T.text(x,y+12,name,13,{fill:ink}));
          labels.push(placeMath(formula,x+nameWidth,y+(height-formula.height)/2,prefix+'point-'+i,
            {'data-direct-series':row.series,'aria-label':label}));
        }else labels.push(T.text(x,y+12,label,13,{'data-direct-series':row.series,fill:ink}));
        boxes.push([x,y,width,height]);
        break;
      }
    }
    return labels.join('');
  }
  function lineSeries(indexed, draw, span) {
    const previous=new Map();
    for(const [i,row] of indexed){
      if(!draw(row)) {previous.delete(row.series);continue;}
      if(finite(row.x_end)){
        span(row.series,row.x,row.y,row.x_end,row.y,i);
        previous.delete(row.series);
        continue;
      }
      const from=previous.get(row.series);
      if(from)span(row.series,from.x,from.y,row.x,row.y,i);
      previous.set(row.series,row);
    }
  }
  function plotObstacles(valid,px,py,lines) {
    const marks=[];
    function segment(x1,y1,x2,y2){
      const steps=Math.max(1,Math.ceil(Math.max(Math.abs(x2-x1),Math.abs(y2-y1))/15));
      for(let i=0;i<=steps;i++)marks.push([x1+(x2-x1)*i/steps,y1+(y2-y1)*i/steps]);
    }
    for(const [,r] of valid){
      const x=px(r.x);
      marks.push([x,py(r.y)]);
      if(finite(r.y_lower)&&finite(r.y_upper))segment(x,py(r.y_lower),x,py(r.y_upper));
    }
    for(const [,x1,y1,x2,y2] of lines)segment(px(x1),py(y1),px(x2),py(y2));
    return marks;
  }
  function candidateBands(indexed){
    const runs=[];
    let run=[];
    for(const [,row]of indexed){
      if(!Object.hasOwn(row,'band_valid'))continue;
      if(row.band_valid&&[row.x,row.band_lower,row.band_upper].every(finite)&&row.band_lower<=row.band_upper){
        run.push(row);
      }else if(run.length){runs.push(run);run=[];}
    }
    if(run.length)runs.push(run);
    return runs;
  }
  function bandAreas(runs,px,py){
    return runs.map(rows=>{
      if(rows.length===1){
        const row=rows[0],x=px(row.x);
        return path(`M ${x} ${py(row.band_lower)} V ${py(row.band_upper)}`,{'data-candidate-range':'true',stroke:candidateRangeStyle.fill,'stroke-width':2});
      }
      const upper=rows.map(row=>`${px(row.x)} ${py(row.band_upper)}`), lower=rows.slice().reverse().map(row=>`${px(row.x)} ${py(row.band_lower)}`);
      return path('M '+upper.concat(lower).join(' L ')+' Z',{'data-candidate-range':'true',fill:candidateRangeStyle.fill,'fill-opacity':.64,stroke:'none'});
    }).join('');
  }
  function renderFigure(f, font, options={}) {
    const width=options.width||1000;
    if(width<360)throw Error('Figure viewport must be at least 360 pixels');
    const narrow=width<=480, kind=f.kind, prefix=(options.instanceId||f.id||'figure').replace(/[^\w-]/g,'_')+'-';
    const T=makeText(font,prefix), models=new Map((f.models||[]).map(m=>[m.candidate_id,m]));
    const rows=f.rows||[], positions=options.rowIndices||rows.map((_,i)=>i), requested=new Set(f.visible_subject_ids||[]);
    const indexed=positions.map(i=>[i,rows[i]]).filter(([,r])=>{
      if(!r)return false;
      if(!requested.size)return true;
      const own=fields.map(k=>r[k]).filter(id=>models.has(id));
      return !own.length || (models.has(r.left)&&models.has(r.right)?own.every(id=>requested.has(id)):own.some(id=>requested.has(id)));
    });
    const drawable=r=>r.plotted&&r.supported!==false&&finite(r.x)&&finite(r.y);
    const valid=indexed.filter(([,r])=>drawable(r));
    const cross=f.candidate_scope==='cross_method'&&kind==='selection_tradeoff';
    const grouped=(f.collection==='method'&&kind==='selection_tradeoff')||cross, paired=kind==='selection_pair_difference', profile=kind==='profile';
    const grid=f.geometry==='grid', bars=f.geometry==='category'&&['x','y'].includes(f.bar_axis), line=profile||f.geometry==='line';
    const comparison=f.collection==='comparison', math=options.axisMath||{};
    const symbols=f.equation_symbols, labels=equationLabels(f), active=new Set(options.equationIds||[]);
    for(const id of labels.keys())if(!active.has(id))labels.delete(id);
    const previousLabels=replacedLabels(f,labels), chartTitle=equationTitle(f,labels);
    if(f.x_ticks||f.y_ticks){
      const ids=f.subject_ids||[], matrix=f.kind==='prediction_distance_matrix';
      f={...f};
      for(const axis of ['x','y'])if(f[axis+'_ticks'])f[axis+'_ticks']=f[axis+'_ticks'].map((entry,i)=>({...entry,
        label:labels.get(entry.subject_id||(matrix?(axis==='x'?ids[i]:ids.at(-1-i)):null))||previousLabels.get(entry.label)||entry.label}));
    }
    const seriesRows=new Map();
    for(const [,row]of valid)if(!seriesRows.has(row.series))seriesRows.set(row.series,row);
    const seriesOrder=[...new Set([...(f.series_order||[]),...rows.map(row=>row.series)])];
    const styles=new Map();
    for(const [index,s]of seriesOrder.entries()){
      const row=seriesRows.get(s);
      if(!row)continue;
      const model=models.get(s)||models.get(row.candidate_id);
      const aliases=f.series_labels||{};
      const subject=symbols&&Object.hasOwn(symbols,s)?s:
        symbols&&Object.hasOwn(symbols,row.candidate_id)&&!row.series_label&&
          (s===model?.label||s===aliases[row.candidate_id])?row.candidate_id:null;
      const title=cross?visibleMethod(s):(Object.hasOwn(aliases,s)&&aliases[s])||row.series_label||
        ((subject!=null||!symbols)&&(model?.label||model?.display_name))||String(s??'Saved values');
      const styleIndex=subject==null?index:symbols[subject]-1;
      const color=f.series_colors?.[s]||colors[(styleIndex+Math.floor(styleIndex/shapes.length))%colors.length];
      const label=labels.get(subject)||labels.get(s)||(!symbols&&previousLabels.get(title))||title;
      const name=comparison?visibleMethod(model?.method||row.method):'';
      styles.set(s,{label,shape:shapes[styleIndex%shapes.length],color,line,dash:[null,'8 5','3 4','12 5 2 5'][styleIndex%4],
        reference:math['ref:'+label],inline:math['inline:'+label],name});
    }
    const role = r => grouped ? r.eligible===false?'ineligible':r.representative?'representative':r.pareto?'pareto':r.eligible===true?'candidate':'unknown'
      : paired ? r.y>0?'positive':r.y<0?'negative':'equal' : null;
    const evidence=profile?profileEvidence(f,indexed):null;
    const hints=root.SymbolicFigureDetail?.hints(f,indexed)??{x:[],y:[]};
    if(f.geometry==='line')for(const [,r]of indexed)hints.x.push(...[r.x,r.x_end].filter(v=>finite(v)&&(f.x_scale!=='log'||v>0)));
    const bands=candidateBands(indexed);
    for(const run of bands)for(const row of run){hints.x.push(row.x);hints.y.push(row.band_lower,row.band_upper);}
    const C=valid.length||hints.x.length&&hints.y.length?coordinates(f,valid,width,evidence,hints):null;
    const yscale=C?.scale==='log'?'log scale':C?.scale==='symlog'?'linear to '+tick(C.knee)+', log above':'';
    const xOffset=C?.xOffset?'Ticks + '+String(C.xOffset):'';
    const yOffset=C?.yOffset?'Ticks + '+String(C.yOffset):'';
    const xtitle=f.x_label||'', ytitle=f.y_label||'', heading=T.wrap(chartTitle,narrow?19:24,width-30);
    const axisSpan=narrow?235:360, yMath=fitMath(options.axisMath?.y,axisSpan,34);
    const yLines=[...(yMath?[]:T.wrap(ytitle,16,axisSpan)),...[yscale,yOffset].filter(Boolean).flatMap(s=>T.wrap(s,14,axisSpan))].filter(Boolean);
    const axisTick=(name,value,offset)=>root.SymbolicFigureDetail?.tickLabel(f,name,value,tick(value-offset))??tick(value-offset);
    const matrix=grid&&['x_ticks','y_ticks'].some(axis=>(f[axis]||[]).some(entry=>entry.subject_id));
    function tickAsset(label,space,height){
      return (f.subject_ids?.length<=5&&fitMath(math['inline:'+label],space,height))||fitMath(math['ref:'+label],space,height);
    }
    const yTicksMath=new Map(matrix&&C?C.yTicks.map(v=>[v,tickAsset(axisTick('y',v,C.yOffset),narrow?41:83,19)]):[]);
    const widestTick=C?Math.max(0,...C.yTicks.map(v=>yTicksMath.get(v)?.width??T.measure(axisTick('y',v,C.yOffset),13))):0;
    const colorKey=grid?root.SymbolicFigureDetail?.colorKey(f,indexed,T,tick):null;
    const right=width-(colorKey?colorKey.margin:(narrow?20:30));
    const minLeft=f.panel_layout==='vertical'?(narrow?150:182):(narrow?82:103);
    const left=Math.min(right-90,Math.max(minLeft,widestTick+26+yLines.length*19+(yMath?yMath.height+6:0)));
    const titleEnd=Math.max(heading.length,f.panel_heading_lines||0)*25+16, equationHeader=options.equationHeader||0;
    const top=titleEnd+12+equationHeader;
    const ph=f.reference==='identity'?right-left:Math.max(narrow?288:410,Math.min(950,(f.y_ticks?.length||0)*20));
    const bottom=top+ph, midY=(top+bottom)/2, bounds={left,right,top,bottom};
    const px=v=>left+(C.xTransform(v)/C.xa.scale-C.xa.lo)/(C.xa.hi-C.xa.lo)*(right-left);
    const py=v=>bottom-(C.yTransform(v)/C.ya.scale-C.ya.lo)/(C.ya.hi-C.ya.lo)*ph;
    const xTicksMath=new Map();
    if(matrix&&C){
      const ticks=[...C.xTicks].sort((a,b)=>a-b), positions=ticks.map(px);
      ticks.forEach((v,i)=>{
        const at=positions[i], leftGap=i?at-positions[i-1]:2*at, rightGap=i+1<ticks.length?positions[i+1]-at:2*(width-at);
        xTicksMath.set(v,tickAsset(axisTick('x',v,C.xOffset),Math.min(leftGap,rightGap)-8,19));
      });
    }
    const range=f.reference_x_range;
    const train=C&&Array.isArray(range)&&range.length===2&&range.every(finite)&&range[0]<range[1]
      ?[C.xLog&&range[0]<=0?left:Math.max(left,px(range[0])),C.xLog&&range[1]<=0?left:Math.min(right,px(range[1]))]:null;
    const lines=[];
    if(line)lineSeries(indexed,drawable,(...segment)=>lines.push(segment));
    const overlaps=new Map();
    for(const [i,r]of valid){
      const key=r.x+'|'+r.y;
      if(!overlaps.has(key))overlaps.set(key,[]);
      overlaps.get(key).push(i);
    }
    const front=grouped?valid.filter(([,r])=>r.pareto&&r.eligible!==false).sort((a,b)=>a[1].x-b[1].x||a[1].y-b[1].y||a[0]-b[0]):[];
    let items=[];
    if(grouped){
      items=Object.entries(methodStyles).filter(([key])=>valid.some(([,r])=>role(r)===key||key==='pareto'&&r.pareto)).map(([,style])=>style);
      if(cross)items=[...[...styles.values()].map(style=>({...style,shape:'circle',name:''})),...items.map(style=>({...style,color:ink}))];
      if([...overlaps.values()].some(indices=>indices.length>1))items.push(overlapStyle);
    }
    else if(paired)items=Object.entries(pairStyles).filter(([key])=>valid.some(([,r])=>role(r)===key)).map(([,style])=>style);
    else if(profile)items=Object.entries(profileStyles).filter(([key])=>key==='profile'||key==='fit'&&finite(evidence.fit)||key==='threshold'&&finite(f.threshold)||key==='endpoint'&&evidence.endpoints.length).map(([,style])=>style);
    else if(!grid&&(!bars||f.bar_axis==='y')){
      if(styles.size>1||line||[...styles.values()].some(style=>style.reference))items=[...styles.values()];
      if(f.reference==='identity')items.push(identityStyle);
    }
    if(train&&train[1]>train[0])items.push(trainRangeStyle);
    if(bands.length)items.push(candidateRangeStyle);
    let box=C?legendLayout(T,items,right-left):null;
    const frontLines=front.slice(1).flatMap(([,r],i)=>[
      [null,front[i][1].x,front[i][1].y,r.x,front[i][1].y],[null,r.x,front[i][1].y,r.x,r.y]]);
    const obstacles=box&&!cross?plotObstacles(valid,px,py,lines.concat(frontLines)):[];
    if(box&&!cross){
      const baseline=finite(f.threshold)?f.threshold:f.reference==='zero'?0:null;
      for(let x=left;x<=right;x+=14){
        if(f.reference==='identity')obstacles.push([x,bottom-(x-left)]);
        if(finite(baseline))obstacles.push([x,py(baseline)]);
      }
    }
    if(box&&profile){
      if(finite(evidence.fit))obstacles.push([px(evidence.fit),py(0)]);
      for(const {value,delta} of evidence.endpoints)obstacles.push([px(value),py(delta)]);
    }
    let spot=box&&!cross?legendSpot(box,bounds,obstacles):null;
    if(box&&styles.size<=5&&items.some(item=>item.inline)){
      const wide=legendLayout(T,items,right-left,true), alternate=legendSpot(wide,bounds,obstacles);
      if(alternate){
        box=wide;
        spot=alternate;
      }
    }
    const outside=box&&!spot;
    const midX=(left+right)/2,xWidth=2*Math.min(midX-8,width-midX-8), xMath=fitMath(options.axisMath?.x,xWidth,38);
    const xLines=[...(xMath?[]:T.wrap(xtitle,16,xWidth)),...[xOffset,C?.xLog?'log scale':''].filter(Boolean).flatMap(text=>T.wrap(text,14,xWidth))].filter(Boolean);
    const customTicks=C&&f.x_ticks?.length?C.xTicks.map(value=>[px(value),xTicksMath.get(value)?.width??T.measure(axisTick('x',value,C.xOffset),13)]).sort((a,b)=>a[0]-b[0]):[];
    const rotateX=customTicks.some(([x,w],i)=>i>0&&x-w/2<customTicks[i-1][0]+customTicks[i-1][1]/2+5);
    const extraTicks=rotateX?Math.max(0,maximum(customTicks.map(([,w])=>w))-5):0;
    const axisHeight=Math.ceil(bottom+extraTicks+45+21*xLines.length+(xMath?xMath.height+6:0));
    const height=outside?axisHeight+box.height+12:axisHeight;
    let body='<rect width="100%" height="100%" fill="white"/>';
    heading.forEach((label,i)=>body+=T.text(16,26+i*25,label,narrow?19:24,{'data-context-line':i,fill:ink}));
    if(C){
      const {xTicks,yTicks}=C;
      const reference={stroke:referenceColor,'stroke-width':1.6,'stroke-dasharray':'7 5'};
      body+=`<g${attrs({'data-x-offset':C.xOffset,'data-y-offset':C.yOffset,'data-x-scale':C.xLog?'log':'linear','data-y-scale':C.scale,'data-y-linear-threshold':C.knee,
        'data-plot-left':left,'data-plot-right':right,'data-plot-top':top,'data-plot-bottom':bottom})}>`;
      if(train&&train[1]>train[0])body+=`<rect${attrs({x:train[0],y:top,width:train[1]-train[0],height:ph,fill:trainRangeStyle.fill,'fill-opacity':.64,'data-train-range':'true'})}/>`;
      body+=bandAreas(bands,px,py);
      let lastLabelRight=-Infinity;
      for(const v of [...xTicks].sort((a,b)=>a-b)){
        const x=px(v);
        if(x<left-.01||x>right+.01)continue;
        body+=path(`M ${x} ${top} V ${bottom}`,{stroke:gridColor});
        const label=axisTick('x',v,C.xOffset), art=rotateX?null:xTicksMath.get(v), halfWidth=(art?.width??T.measure(label,13))/2;
        const labelX=Math.max(halfWidth+3,Math.min(x,width-halfWidth-3));
        body+=path(`M ${x} ${bottom} v 5`);
        if(rotateX&&x-7>=lastLabelRight+3){
          body+=T.text(x+4,bottom+11,label,13,{'text-anchor':'end','data-axis':'x','data-tick':v,fill:axisColor,
            transform:`rotate(-90 ${x+4} ${bottom+11})`});
          lastLabelRight=x+4;
        }else if(!rotateX&&labelX-halfWidth>=lastLabelRight+5){
          const data={'data-axis':'x','data-tick':v,fill:axisColor};
          if(art)body+=placeMath(art,labelX-halfWidth,bottom+10,prefix+'tick-x-'+v,{...data,'data-math-tick':'true','aria-label':label});
          else body+=T.text(labelX,bottom+23,label,13,{'text-anchor':'middle',...data});
          lastLabelRight=labelX+halfWidth;
        }
      }
      let lastLabelY=Infinity;
      for(const v of [...yTicks].sort((a,b)=>a-b)){
        const y=py(v);
        if(y<top-.01||y>bottom+.01)continue;
        body+=path(`M ${left} ${y} H ${right}`,{stroke:gridColor});
        body+=path(`M ${left-5} ${y} h 5`);
        const art=yTicksMath.get(v), label=axisTick('y',v,C.yOffset), halfHeight=Math.max(7,(art?.height||0)/2);
        if(lastLabelY-y>=halfHeight+2){
          const data={'data-axis':'y','data-tick':v,fill:axisColor};
          if(art)body+=placeMath(art,left-9-art.width,y-art.height/2,prefix+'tick-y-'+v,{...data,'data-math-tick':'true','aria-label':label});
          else body+=T.text(left-9,y+4,label,13,{'text-anchor':'end',...data});
          lastLabelY=y-halfHeight;
        }
      }
      if(f.reference==='identity')body+=path(`M ${left} ${bottom} L ${right} ${top}`,{'data-reference':'identity',...reference});
      if(f.reference==='zero')body+=path(`M ${left} ${py(0)} H ${right}`,{'data-reference':'zero',...reference});
      if(finite(f.threshold))body+=path(`M ${left} ${py(f.threshold)} H ${right}`,{'data-reference':'threshold',...reference});
      if(front.length>1)body+=path(front.map(([,r],i)=>i?`H ${px(r.x)} V ${py(r.y)}`:`M ${px(r.x)} ${py(r.y)}`).join(' '),
        {'data-pareto-front':'true',stroke:cross?ink:blue,'stroke-width':2.2});
      const colorMath=fitMath(math.color,bottom-top-16,20);
      if(grid||bars)body+=root.SymbolicFigureDetail?.draw(f,indexed,{px,py,left,right,top,bottom,T,attrs,path,prefix,styles,tick,colorKey,colorMath,placeMath})||'';
      for(const [series,x1,y1,x2,y2,i] of lines){
        const style=profile?profileStyles.profile:styles.get(series);
        body+=path(`M ${px(x1)} ${py(y1)} L ${px(x2)} ${py(y2)}`,{
          'data-segment':'true','data-source-row':i,stroke:style.color,'stroke-width':2.2,'stroke-dasharray':style.dash});
      }
      const points=grid||bars?[]:grouped?[...valid].sort(([,a],[,b])=>methodLayer.indexOf(role(a))-methodLayer.indexOf(role(b))):valid;
      if(grouped)for(const sourceRows of overlaps.values()){
        if(sourceRows.length<2)continue;
        const source=rows[sourceRows[0]];
        body+=marker(px(source.x),py(source.y),{...overlapStyle,radius:14},{fill:'none',
          'data-source-row':sourceRows[0],'data-source-rows':JSON.stringify(sourceRows),'data-coincident-candidates':sourceRows.length},
          `${sourceRows.length} coincident saved candidates`);
      }
      const firstLayer=new Map();
      const pointSeries=new Map();
      const compactPoints=line&&!profile&&valid.length>32*styles.size;
      for(const [i,r]of points){
        const x=px(r.x),y=py(r.y),key=r.x+'|'+r.y,sourceRows=overlaps.get(key);
        const roleName=role(r);
        let style=grouped?methodStyles[roleName]:paired?pairStyles[roleName]:profile?profileStyles.profile:styles.get(r.series);
        if(cross)style={...style,color:styles.get(r.series).color};
        if(compactPoints)style={...style,radius:2.4};
        const layer=grouped?methodLayer.indexOf(roleName):0;
        const lowerExact=grouped&&firstLayer.has(key)&&firstLayer.get(key)<layer;
        if(grouped&&!firstLayer.has(key))firstLayer.set(key,layer);
        if(lowerExact)style={...style,radius:roleName==='ineligible'?13:11,hollow:true};
        let overlappingSeries=false;
        if(!grouped&&sourceRows.length>1){
          if(!pointSeries.has(key))pointSeries.set(key,new Map());
          const ordering=pointSeries.get(key);
          if(!ordering.has(r.series))ordering.set(r.series,ordering.size);
          const order=ordering.get(r.series);
          overlappingSeries=order>0;
          if(overlappingSeries)style={...style,radius:(style.radius||6)+Math.min(3+2*(order-1),10),hollow:true};
        }
        const data={'data-row':i,'data-series':r.series,'data-x':r.x,'data-y':r.y,
          'data-mark-role':roleName,'data-requirement-state':r.eligible===false?'not_met':undefined,
          ...(lowerExact||overlappingSeries?{fill:'none'}:{}),
          ...(sourceRows.length>1?{'data-point-overlap':sourceRows.length}:{}),
          ...(!grouped&&sourceRows.length>1?{'data-source-rows':JSON.stringify(sourceRows)}:{})};
        if(finite(r.y_lower)&&finite(r.y_upper))body+=path(`M ${x} ${py(r.y_lower)} V ${py(r.y_upper)} M ${x-4} ${py(r.y_lower)} h 8 M ${x-4} ${py(r.y_upper)} h 8`,{
          'data-prediction-interval':'true','data-source-row':i,'data-lower':r.y_lower,'data-upper':r.y_upper,stroke:style.color,'stroke-width':1.8});
        const tip=grouped&&sourceRows.length>1?`${r.candidate_id||r.series} · ${sourceRows.length} coincident saved candidates\n${savedContextJSON(r)}`:savedContextJSON(r);
        body+=marker(x,y,style,data,tip);
        if(grouped&&r.pareto&&roleName==='representative')body+=marker(x,y,
          {...methodStyles.pareto,color:cross?style.color:blue,radius:13},
          {fill:'none','data-pareto-highlight':'true','data-source-row':i});
        if(r.constant_feature_changed||r.outside_marginal_range){
          const changed=r.constant_feature_changed;
          const d=changed?`M ${x} ${y-12} L ${x-11} ${y+9} L ${x+11} ${y+9} Z`:`M ${x} ${y-12} L ${x+12} ${y} L ${x} ${y+12} L ${x-12} ${y} Z`;
          body+=path(d,{'data-input-range':changed?'constant_changed':'outside_marginal','data-source-row':i});
        }
      }
      if(profile){
        if(finite(evidence.fit)){
          body+=marker(px(evidence.fit),py(0),profileStyles.fit,{'data-reference':'profile-fit','data-value':evidence.fit});
        }
        for(const {side,value,delta,archived,row,evidence:source} of evidence.endpoints){
          body+=marker(px(value),py(delta),profileStyles.endpoint,{
            'data-profile-endpoint':side,'data-value':value,'data-delta-nll':archived,'data-profile-y':delta,'data-endpoint-kind':f.endpoint_kinds?.[side],
            'data-evidence':source,'data-source-row':row});
        }
      }
      if(spot)body+=legend(T,box,spot,prefix);
      else if(!outside&&kind==='selection_tradeoff'&&comparison&&!cross)body+=pointLabels(T,valid,styles,px,py,bounds,obstacles,prefix);
      body+='</g>';
    }else{
      body+=`<g data-empty-state="true" data-saved-rows="${indexed.length}" data-plotted-rows="0">`+T.text(midX,midY,'No drawable saved points',16,{'text-anchor':'middle',fill:ink})+'</g>';
    }
    body+=path(`M ${left} ${top} V ${bottom} H ${right}`,{'data-axis-frame':'true'});
    if(xMath)body+=placeMath(xMath,midX-xMath.width/2,bottom+extraTicks+34,prefix+'x',{'data-math-axis':'x'});
    const xBaseline=bottom+extraTicks+(xMath?48+xMath.height:47);
    xLines.forEach((label,i)=>body+=T.text(midX,xBaseline+i*20,label,16,{'text-anchor':'middle','data-axis-label':'x',fill:axisColor}));
    let yBaseline=17;
    if(yMath){
      const center=8+yMath.height/2;
      body+=`<g transform="rotate(-90 ${center} ${midY})">`+
        placeMath(yMath,center-yMath.width/2,midY-yMath.height/2,prefix+'y',{'data-math-axis':'y'})+'</g>';
      yBaseline=8+yMath.height+17;
    }
    yLines.forEach((label,i)=>{
      const x=yBaseline+i*19;
      body+=T.text(x,midY,label,16,{'text-anchor':'middle',transform:`rotate(-90 ${x} ${midY})`,'data-axis-label':'y',fill:axisColor});
    });
    if(outside)body+=legend(T,box,{x:left+(right-left-box.width)/2,y:axisHeight},prefix);
    const context={font:font.identity};
    for(const key of ['diagnostic','diagnostic_source','source_table','candidate_id','conditions','part_conditions','comparison_domain','comparison_domain_summary','input_domain_label','input_domain_summary','input_domain_coordinates','formula_input_coordinates','coefficient_role','analysis_sources','inference_conditions','inference_contexts','interval_context','observation_role','observation_history','subject_ids','method_group_id','axes','axis_ranges','series_order','series_labels','equation_symbols'])if(f[key]!==undefined)context[key]=f[key];
    context.models=(f.models||[]).map(m=>{
      const out={};
      for(const key of ['candidate_id','label','parameters','guard_coordinates','conditions','condition_ids','part_conditions','input_domains','input_domain_coordinates','input_domain_summary','input_domain_label','declared_input_domain','execution_domain','execution_domain_summary','execution_domain_label','execution_domain_relation','execution_domain_coordinates','formula_input_coordinates','formula_input_summary','target_domain','target_domain_coordinates'])if(m[key]!==undefined)out[key]=m[key];
      return out;
    });
    return `<svg${attrs({xmlns:'http://www.w3.org/2000/svg',width,height,viewBox:`0 0 ${width} ${height}`,'data-layout':narrow?'narrow':'wide',role:'img',
      'aria-labelledby':prefix+'title '+prefix+'desc','data-kind':kind,'data-collection':f.collection,'data-partition':f.partition||'declared_path','data-figure-id':f.id,
      'data-equation-header-top':equationHeader?titleEnd:undefined,
      'data-candidate-table-indices':f.diagnostic_source?JSON.stringify(indexed.map(([i])=>i+f.diagnostic.start)):undefined,
      'data-source-csv':options.csv||'','data-source-sha256':options.sha||'','data-source-row-indices':JSON.stringify(indexed.map(([i])=>i))})}><title id="${prefix}title">${esc(chartTitle)}</title><desc id="${prefix}desc">${esc(f.scope||'')}</desc><metadata data-saved-context="true">${esc(savedContextJSON(context))}</metadata>${T.defs()}${body}</svg>`;
  }
  function collectGlyphs(figures) {
    const chars=new Set('0123456789eEf+-.−·Ticks log scale linear to , above No drawable saved points × Saved values /');
    function add(label) {if(typeof label==='string')for(const c of label.replace(/\s+/g,' '))chars.add(c);}
    for(const style of [...Object.values({...methodStyles,...pairStyles,...profileStyles}),overlapStyle,identityStyle,trainRangeStyle,candidateRangeStyle])add(style.label);
    for(const figure of figures){
      const comparison=figure.collection==='comparison';
      for(const label of [figure.title,figure.x_label,figure.y_label])add(label);
      for(const model of figure.models||[]){
        for(const label of [model.display_name,model.label,model.candidate_id])add(label);
        if(comparison)add(visibleMethod(model.method));
      }
      for(const label of Object.values(figure.series_labels||{}))add(label);
      for(const row of figure.rows||[]){
        add(row.series_label||row.series);
        if(comparison)add(visibleMethod(row.method));
      }
      for(const label of root.SymbolicFigureDetail?.labels(figure)||[])add(label);
    }
    return [...chars].join('');
  }
  root.SymbolicFigures={renderFigure,selectRows,equationLabels,equationTitle,collectGlyphs,axis,tick,makeText};
})(typeof globalThis === 'undefined' ? this : globalThis);
