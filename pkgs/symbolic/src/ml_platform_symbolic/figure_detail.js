/* Geometry for request-bound grids and category bars. Coordinates and values come from saved rows. */
(function (root) {
  'use strict';
  const finite = Number.isFinite;
  const sequence = ['#edf4fb', '#c7dcef', '#90bbdc', '#548fbe', '#216ca6', '#004274'];
  const diverge = ['#004274', '#367db1', '#a7cae5', '#f7f8f8', '#edbc9c', '#cf7539', '#913300'];

  function tickMap(f, axis) {
    return f[axis + '_ticks'] || [];
  }

  function ticks(f, axis, defaults) {
    const entries = tickMap(f, axis);
    return entries.length ? entries.map(entry => entry.value) : defaults;
  }

  function tickLabel(f, axis, value, formatted) {
    return tickMap(f, axis).find(entry => entry.value === value)?.label ?? formatted;
  }

  function labels(f) {
    return [f.value_label, '×', 'No value', ...tickMap(f, 'x').map(entry => entry.label), ...tickMap(f, 'y').map(entry => entry.label)];
  }

  function cellBounds(indexed, key) {
    const values = [...new Set(indexed.map(([, row]) => row[key]).filter(finite))].sort((a, b) => a - b);
    if (!values.length) return new Map();
    const limits = [];
    const bounded = value => Math.max(-Number.MAX_VALUE, Math.min(Number.MAX_VALUE, value));
    const mid = (a, b) => a / 2 + b / 2;
    if (values.length === 1) {
      const center = values[0], half = Math.max(0.5, Math.abs(center) * 0.04);
      limits.push(bounded(center - half), bounded(center + half));
    } else {
      limits.push(bounded(values[0] + (values[0] - mid(values[0], values[1]))));
      for (let i = 1; i < values.length; i++) limits.push(mid(values[i - 1], values[i]));
      limits.push(bounded(values.at(-1) + (values.at(-1) - mid(values.at(-2), values.at(-1)))));
    }
    return new Map(values.map((value, i) => [value, [limits[i], limits[i + 1]]]));
  }

  function hints(f, indexed) {
    if (f.geometry === 'grid') return {x: [...cellBounds(indexed, 'x').values()].flat(), y: [...cellBounds(indexed, 'y').values()].flat()};
    if (f.geometry === 'category') {
      if (f.bar_axis === 'y') {
        const slots = [...indexed, ...tickMap(f, 'x').map(entry => [null, {x:entry.value}])];
        return {x:[...cellBounds(slots, 'x').values()].flat(), y:[0]};
      }
      const slots = [...indexed, ...tickMap(f, 'y').map(entry => [null, {y:entry.value}])];
      return {x: f.bar_axis === 'x' ? [0] : [], y: [...cellBounds(slots, 'y').values()].flat()};
    }
    return {x: [], y: []};
  }

  function drawable(row, key) { return row.plotted && row.supported !== false && finite(row[key]); }

  function colorScale(f, indexed) {
    const values = indexed.filter(([, row]) => drawable(row, 'z')).map(([, row]) => row.z);
    if (!values.length) return null;
    if (f.binary_cells)
      return {palette:['#e6edf2','#00558a'], fraction:value=>value, valueAt:value=>value, constant:false, center:null, binary:true};
    const center = finite(f.color_center) ? f.color_center : null;
    let lo = Infinity, hi = -Infinity;
    for (const value of values) { lo = Math.min(lo, value); hi = Math.max(hi, value); }
    const scale = Math.max(1, Math.abs(lo), Math.abs(hi), Math.abs(center || 0));
    let lower = lo / scale, upper = hi / scale;
    if (center !== null) {
      const midpoint = center / scale;
      const delta = Math.max(midpoint - lower, upper - midpoint);
      lower = midpoint - delta;
      upper = midpoint + delta;
    }
    const palette = center !== null ? diverge : sequence;
    const fraction = value => upper === lower ? 0.5 : (value / scale - lower) / (upper - lower);
    const valueAt = part => Math.max(-Number.MAX_VALUE, Math.min(Number.MAX_VALUE, (lower * (1 - part) + upper * part) * scale));
    return {palette, fraction, valueAt, constant: lower === upper, center};
  }

  function colorKey(f, indexed, T, tick) {
    const scale = colorScale(f, indexed);
    const levels = scale ? (scale.binary ? [0, 1] : scale.constant ? [0.5] : [0, 0.5, 1]).map(level => ({level,
      label:tick(level === 0.5 && scale.center !== null ? scale.center : scale.valueAt(level))})) : [];
    const widest = Math.max(0, ...levels.map(({label}) => T.measure(label, 11)));
    const titleOffset = 29 + widest + 13;
    const margin = Math.ceil(Math.max(32 + T.measure('No value',11), titleOffset + 26));
    return {scale, levels, titleOffset, margin};
  }

  function zeroGuide(indexed, xs, ys, px, py, path) {
    const key = (x, y) => x + '|' + y;
    const values = new Map(indexed.filter(([,row])=>drawable(row,'z')).map(([,row])=>[key(row.x,row.y),row.z]));
    let body = '';
    for (let j=1;j<ys.length;j++) for (let i=1;i<xs.length;i++) {
      const corners = [[xs[i-1],ys[j-1]],[xs[i],ys[j-1]],[xs[i],ys[j]],[xs[i-1],ys[j]]];
      const z = corners.map(([x,y])=>values.get(key(x,y)));
      if (z.some(value=>!finite(value)) || z.every(value=>value===0)) continue;
      const hits = new Map();
      for (let first=0;first<4;first++) {
        const second=(first+1)%4, a=z[first], b=z[second];
        if (a===0) hits.set(key(...corners[first]),corners[first]);
        if (a===0||b===0||Math.sign(a)===Math.sign(b)) continue;
        const scale=Math.max(Math.abs(a),Math.abs(b)), fraction=Math.abs(a/scale)/(Math.abs(a/scale)+Math.abs(b/scale));
        const cross=corners[first].map((value,axis)=>(1-fraction)*value+fraction*corners[second][axis]);
        hits.set(key(...cross),cross);
      }
      if (hits.size!==2) continue;
      const [[x,y],[u,v]]=[...hits.values()];
      body+=path(`M ${px(x)} ${py(y)} L ${px(u)} ${py(v)}`,
        {stroke:'#263947','stroke-width':1.4,'stroke-dasharray':'4 3','data-grid-zero-guide':'linear between neighboring saved samples'});
    }
    return body;
  }

  function grid(f, indexed, layout) {
    const {px, py, attrs, path, T, tick, right, top, bottom, colorKey} = layout;
    const xs = cellBounds(indexed, 'x'), ys = cellBounds(indexed, 'y');
    const {scale, levels, titleOffset} = colorKey, missing = '#e3e8ec', dark = '#152532';
    let body = '<g data-grid="true">';
    const occupied = new Set();
    let hasMissing = false;
    for (const [index, row] of indexed) {
      if (!xs.has(row.x) || !ys.has(row.y)) continue;
      const [xl, xr] = xs.get(row.x), [yl, yr] = ys.get(row.y);
      const x = px(xl), y = py(yr), width = px(xr) - x, height = py(yl) - y;
      const valid = drawable(row, 'z');
      if (!valid) hasMissing = true;
      const role = valid ? Math.max(0, Math.min(scale.palette.length - 1, Math.floor(scale.fraction(row.z) * scale.palette.length))) : null;
      const cell = row.x + '|' + row.y;
      if (occupied.has(cell)) throw Error('A saved grid must have one value per cell');
      occupied.add(cell);
      const data = {'data-row':index, 'data-x':row.x, 'data-y':row.y, 'data-z':valid?row.z:undefined,
        'data-grid-valid':String(Boolean(valid))};
      body += `<g${attrs(data)}><rect${attrs({x,y,width,height,fill:valid?scale.palette[role]:missing,stroke:'white','stroke-width':1})}/>`;
      if (!valid && width >= 12 && height >= 12) {
        body += T.text(x + width / 2, y + height / 2 + 4, '×', 13, {'text-anchor':'middle',fill:'#596c78'});
      } else if (valid && f.label_cells) {
        const label = tick(row.z);
        const lightText = scale.binary ? role === 1
          : scale.center === null ? role >= scale.palette.length - 2 : role < 2 || role === scale.palette.length - 1;
        const foreground = lightText ? 'white' : dark;
        if (T.measure(label,12) + 5 <= width && height >= 14)
          body += T.text(x + width / 2,y + height / 2 + 4,label,12,{'text-anchor':'middle',fill:foreground});
      }
      body += '</g>';
    }
    if (f.zero_guide) body += zeroGuide(indexed,[...xs.keys()],[...ys.keys()],px,py,path);
    if (scale) {
      const {palette, constant} = scale, x = right + 13, barWidth = 12, barHeight = (bottom-top)*0.78;
      const y = top + (bottom-top-barHeight)/2;
      const colors = constant ? [palette[Math.floor(palette.length/2)]] : palette;
      colors.forEach((fill,i)=>{body+=`<rect${attrs({x,y:y+barHeight-(i+1)*barHeight/colors.length,width:barWidth,height:barHeight/colors.length,fill})}/>`;});
      for (const {level, label} of levels) {
        body += T.text(x+barWidth+4, y+barHeight*(1-level)+4,label,11,{fill:dark,'data-colorbar-tick':level});
      }
      const middle = (top + bottom) / 2;
      const lines = T.wrap(f.value_label || '', 13, bottom - top - 16);
      lines.slice(0, 2).forEach((label, i) => {
        const offset = right + titleOffset + 13 * i;
        body += T.text(offset, middle, label, 13, {'text-anchor':'middle',fill:dark,
          transform:`rotate(-90 ${offset} ${middle})`,'data-colorbar-label':'true'});
      });
    }
    if (hasMissing) {
      const x = right + 13, y = bottom - 13;
      body += `<rect${attrs({x,y,width:12,height:12,fill:missing})}/>`;
      body += T.text(x+6,y+10,'×',11,{'text-anchor':'middle',fill:dark});
      body += T.text(x+16,y+10,'No value',11,{fill:dark,'data-grid-missing-key':'true'});
    }
    return body+'</g>';
  }

  function bars(f, indexed, {px, py, attrs, styles}) {
    const cells = cellBounds(indexed, 'y');
    return '<g data-category-bars="true">' + indexed.filter(([,row])=>drawable(row,'x')&&cells.has(row.y)).map(([index,row])=>{
      const origin=px(0), end=px(row.x), [lower,upper]=cells.get(row.y);
      const height=(py(lower)-py(upper))*0.58;
      return `<rect${attrs({x:Math.min(origin,end),y:py(row.y)-height/2,width:Math.max(1,Math.abs(end-origin)),height,
        fill:styles.get(row.series)?.color||'#005a9c','data-row':index,'data-x':row.x,'data-y':row.y})}/>`;
    }).join('') + '</g>';
  }

  function groupedBars(f, indexed, {px, py, attrs, styles}) {
    const cells = cellBounds(indexed, 'x'), series = f.series_order || [...styles.keys()];
    return '<g data-category-bars="true">' + indexed.filter(([,row])=>drawable(row,'y')&&cells.has(row.x)).map(([index,row])=>{
      const [lo, hi] = cells.get(row.x), slot = series.indexOf(row.series);
      const width = (px(hi)-px(lo))*0.7/series.length;
      const x = px(row.x)+width*(slot-series.length/2), origin=py(0), end=py(row.y);
      return `<rect${attrs({x:x+1,y:Math.min(origin,end),width:Math.max(1,width-2),height:Math.max(1,Math.abs(end-origin)),
        fill:styles.get(row.series)?.color||'#005a9c','data-row':index,'data-x':row.x,'data-y':row.y})}/>`;
    }).join('') + '</g>';
  }

  function draw(f, indexed, layout) {
    if (f.geometry === 'grid') return grid(f, indexed, layout);
    if (f.geometry === 'category' && f.bar_axis === 'x') return bars(f, indexed, layout);
    if (f.geometry === 'category' && f.bar_axis === 'y') return groupedBars(f, indexed, layout);
    return '';
  }

  root.SymbolicFigureDetail = {colorKey, draw, hints, labels, tickLabel, ticks};
})(typeof globalThis === 'undefined' ? this : globalThis);
