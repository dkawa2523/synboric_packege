'use strict';
// The report chooses saved answers and rows; shared geometry has its own checks.
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const template=fs.readFileSync(process.argv[2]||path.join(__dirname,'../pkgs/symbolic/src/ml_platform_symbolic/report_template.html'),'utf8');
const script=template.slice(template.indexOf('const report=JSON.parse'),template.lastIndexOf('</script>'));
let passed=0;function test(name,run){run();passed++;console.log('PASS '+name);}
function subject(id,name=id){return {id,label:'state-'+id,display_name:name,state_role:'保存した式',kind:'explicit',parameters:[],conditions:[id+' > 0'],guard_coordinates:'working',equation_output:{public_display_text:'y='+id+'*x'}};}
function fixture(){return {question:'指定した数量への答え',purpose:'quantity',display_ids:['a'],subjects:[subject('a','対象の式'),subject('b','比較相手の式'),subject('c','無関係な式')],sections:[{id:'quantity',title:'数量の比較',subject_ids:['a','b'],tables:[{id:'Q',title:'指定した数量',role:'answer',columns:[{key:'subject_id',label:'対象'},{key:'quantity_name',label:'数量'},{key:'value',label:'値'},{key:'condition_summary',label:'成立条件'},{key:'reason',label:'完全な理由'}],primary_columns:['subject_id','quantity_name','value','condition_summary'],rows:[{subject_id:'a',quantity_name:'初期勾配',value:2,condition_summary:'有限点での値',reason:'full-reason'},{subject_id:'b',quantity_name:'初期勾配',value:3,condition_summary:'有限点での値'}]}],answer_items:[{id:'q-answer',title:'同じ数量を比較',request_item:'quantity',request_items:['quantities/Q'],target_subject_ids:['a','b'],subject_ids:['a','b'],comparison_subject_ids:['a','b'],answer_refs:[{table_id:'Q',row_indices:[0,1]}],detail_refs:[],figure_ids:['curve'],condition_table_ids:[]}],figure_ids:['curve'],evidence_ids:['owner'],request_ids:['request']}],reading_order:['quantity'],plots:{models:{ma:{candidate_id:'a',subject_fields:{conditions:['conditions']}},mb:{candidate_id:'b',subject_fields:{conditions:['conditions']}}},figures:[{id:'curve',kind:'observed_prediction',collection:'request',title:'Observed vs predicted',x_label:'x [m]',y_label:'y [m]',scope:'保存した条件と点のみ',condition_label:'z=0.2 [m]',section_id:'quantity',model_ids:['ma','mb'],comparison_groups:[{subject_ids:['a','b']}],rows:[{x:0,y:2,series:'a',candidate_id:'a',plotted:true},{x:0,y:3,series:'b',candidate_id:'b',plotted:true}]}]},presentation:{figures:{curve:{csv:'embedded:curve',sha:'saved',row_count:2,selection:{common:[],subjects:{a:[0],b:[1]},groups:[['a','b']],paired:[],scope:null}}},reuse_available_aliases:[]},requests:[{id:'request',subject_ids:['a','b'],request:{quantities:{Q:{definition:'saved-Q'}}},tables:[]}],attachments:[{id:'owner',title:'元の保存根拠',subject_ids:['a','b'],result:{ast:'not-visible-at-start'}}],context:{target:{column:'y',unit:'m'}},hypotheses:{contexts:[],records:[]}};}
function embedRows(owner,get,identifier=owner.id){
  if(Object.hasOwn(owner,'rows')){
    const rows=owner.rows,keys=[...new Set(rows.flatMap(Object.keys))],chunks=[];
    for(let offset=0;offset<rows.length;offset+=512){
      const values=[],cells=rows.slice(offset,offset+512).map(row=>keys.map(key=>Object.hasOwn(row,key)?values.push(row[key])-1:-1));
      chunks.push({offset,count:cells.length,rows:cells,values});
    }
    owner.row_storage={keys,chunks,row_count:rows.length};
    delete owner.rows;
  }
  const storage=owner.row_storage;
  if(!storage)return;
  storage.schema_version=2;
  storage.schema_sha256='test-schema-'+identifier;
  storage.chunks=storage.chunks.map((chunk,index)=>{
    if(chunk.embedded_element)return chunk;
    const id=`test-${owner.id}-chunk-${index}`;
    get(id).textContent=JSON.stringify({...chunk,table_id:identifier,schema_sha256:storage.schema_sha256});
    return {embedded_element:id};
  });
}
function open(declaration,setup){
  const elements=new Map(),report=JSON.parse(JSON.stringify(declaration));
  const get=id=>{
    if(!elements.has(id))elements.set(id,{innerHTML:'',textContent:'',value:'',dataset:{},addEventListener(){},querySelectorAll(){return[];}});
    return elements.get(id);
  };
  report.equation_display??={};
  for(const kind of ['parameters','symbols','conditions','texts'])report.equation_display[kind]??=[];
  for(const owner of [...report.sections.flatMap(section=>section.tables),...report.requests.flatMap(request=>request.tables||[])])embedRows(owner,get);
  for(const figure of report.plots.figures)embedRows(figure,get,'figure_'+figure.id);
  get('report-data').textContent=JSON.stringify(report);
  const context={document:{getElementById:get,addEventListener(){},querySelectorAll(){return[];}},console};
  if(setup)setup(get,context);
  vm.createContext(context);
  vm.runInContext(fs.readFileSync(path.join(__dirname,'../pkgs/symbolic/src/ml_platform_symbolic/figure_render.js'),'utf8'),context);
  vm.runInContext(script,context);
  return {get,context,elements,report};
}
const evaluate=(o,expression)=>vm.runInContext(expression,o.context);
const answerDetails=o=>evaluate(o,'Array.from(deferredContent.values()).map(builder=>builder()).join(\'\')');
function focus(o,id){o.get('subject-filter').value=id;evaluate(o,'render()');}
function operation(id,changes={}){return {id,title:id,input_kind:'csv',required_columns:[],input_meaning:'この操作へ渡す入力',identifier:{column:'sample_id',required:false,meaning:'行の対応'},guard_summary:'saved-guard',guard_coordinates:'public',condition_refs:[],domain_meaning:'宣言域は精度保証ではない',selection_meaning:'閲覧と採用は別',invalid_meaning:'凍結式の有限実行のみ',output_meaning:'saved-quantity',support_meaning:'新入力の精度は未評価',missing_parameters:[],next_action:'execute-saved-state',...changes};}
test('main answers use explicit references and defer shared geometry to visible plots',()=>{const o=open(fixture()),html=o.get('answers').innerHTML;assert(html.includes('初期勾配'));assert(html.includes('data-lazy-plot="curve"'));assert(answerDetails(o).includes('z=0.2 [m]'));assert(!html.includes('<svg'));assert(!script.includes('.variants'));assert(!script.includes('function localParameterHtml'));});
test('focus keeps the direct partner, answer, condition and anchor',()=>{const o=open(fixture());focus(o,'subject:a');const html=o.get('answers').innerHTML;assert(html.includes('比較相手の式'));assert(html.includes('href="#subject-b"'));assert(o.get('subject-list').innerHTML.includes('id="subject-b"'));assert(o.get('condition-list').innerHTML.includes('b &gt; 0'));assert.equal(JSON.stringify(evaluate(o,'figureView(report.plots.figures[0],["a"]).subject_ids')),JSON.stringify(['a','b']));assert(!o.get('condition-list').innerHTML.includes('c &gt; 0'));});
test('focus does not pull another pair transitively into a comparison',()=>{const r=fixture();r.plots.figures[0].rows.push({candidate_id:'c',series:'c',x:0,y:4,plotted:true});r.presentation.figures.curve.row_count=3;r.presentation.figures.curve.selection.subjects.c=[2];r.presentation.figures.curve.selection.groups.push(['b','c']);const o=open(r);focus(o,'subject:a');assert.equal(JSON.stringify(evaluate(o,'figureView(report.plots.figures[0],["a"]).indices')),JSON.stringify([0,1]));});
test('all-subject control is distinct from a legal subject named __all',()=>{const r=fixture();r.subjects.push(subject('__all'));const o=open(r);focus(o,'subject:__all');assert.equal(JSON.stringify(evaluate(o,'activeIds()')),JSON.stringify(['__all']));focus(o,'__all');assert.equal(evaluate(o,'activeIds().length'),4);assert(o.get('subject-list').innerHTML.includes('data-lazy-subject="__all"'));});
test('symbolic and unbound answers do not fabricate numerical success',()=>{const r=fixture();Object.assign(r.sections[0].tables[0].rows[0],{value:null,value_display:'係数未指定',reason:'aの明示bindが必要'});r.sections[0].tables[0].primary_columns.push('value_display');const o=open(r);assert(o.get('answers').innerHTML.includes('係数未指定'));assert(answerDetails(o).includes('aの明示bindが必要'));assert(!o.get('answers').innerHTML.includes('式は不成立'));});
test('unanswered requested quantities stay beside available answers',()=>{const r=fixture();r.sections[0].tables[0].rows.push({subject_id:'a',quantity_name:'次の数量',value:null,reason:'第二項目の保存回答なし'});r.sections[0].answer_items[0].answer_refs[0].row_indices.push(2);const o=open(r);assert(o.get('answers').innerHTML.includes('次の数量'));assert(answerDetails(o).includes('第二項目の保存回答なし'));});
test('raw evidence and hypothesis records parse only on request',()=>{const r=fixture();r.attachments[0].result={embedded_element:'owner-chunk'};r.hypotheses.records=[{embedded_element:'record-chunk'}];const o=open(r);o.get('owner-chunk').textContent=JSON.stringify({ast:'saved-tree'});o.get('record-chunk').textContent=JSON.stringify({context:0,record:{id:'a'}});assert(!o.get('evidence').innerHTML.includes('saved-tree'));o.context.element={dataset:{evidence:'owner'},nextElementSibling:{textContent:''}};evaluate(o,'loadEvidence(element)');assert(o.context.element.nextElementSibling.textContent.includes('saved-tree'));o.context.element={dataset:{record:'0'},nextElementSibling:{textContent:''}};evaluate(o,'loadRecord(element)');assert(o.context.element.nextElementSibling.textContent.includes('"context_index": 0'));});
test('request snapshots restore their checked frozen owner only when evidence is opened',()=>{const r=fixture();r.attachments[0].result={embedded_element:'request-owner'};r.attachments[0].request_subject_refs={a:{record_index:0,record_sha256:'checked-state'}};r.hypotheses.records=[{embedded_element:'request-record'}];r.hypotheses.contexts=[{embedded_element:'request-context'}];const o=open(r);o.get('request-owner').textContent='{"meaning":"same saved request"}';o.get('request-record').textContent='{"context":0,"record":{"id":"a","equation":{"parameters":{"a":{"value":2}}}},"sha256":"checked-state"}';o.get('request-context').textContent='{"origin":{"all_native_outputs":[1,2,3]}}';assert.equal(evaluate(o,'evidenceValue(report.attachments[0]).request_subjects.a.equation.parameters.a.value'),2);evaluate(o,'evidenceValue(report.attachments[0]).request_subjects.a.equation.parameters.a.value=7');assert.equal(evaluate(o,'ownerValue(report.hypotheses.records[0]).record.equation.parameters.a.value'),2);assert.equal(evaluate(o,'evidenceValue(report.attachments[0]).request_subjects.a.origin.all_native_outputs.length'),3);});
test('packed rows preserve null, missing keys and original order for tables and their figures',()=>{
  const r=fixture(),t=r.sections[0].tables[0],figure=r.plots.figures[0];
  delete t.rows;
  t.row_storage={keys:['subject_id','quantity_name','value','reason'],row_count:2,
    chunks:[{offset:0,count:2,values:['a','初期勾配',null,7],rows:[[0,1,2,-1],[0,1,3,-1]]}]};
  delete figure.rows;
  figure.source_table=t.id;
  const o=open(r);
  assert.equal(evaluate(o,'byTable.get("Q").rows[0].value'),null);
  assert.equal(evaluate(o,'byTable.get("Q").rows[1].value'),7);
  assert(!evaluate(o,'Object.hasOwn(byTable.get("Q").rows[0],"reason")'));
  assert(evaluate(o,'plotById.get("curve").rows===byTable.get("Q").rows'));
});
test('closed supporting tables do not parse their values during the primary readout',()=>{const r=fixture();r.sections.push({id:'deep',title:'補助解析',tables:[{id:'deep-values',columns:[],row_storage:{keys:['value'],chunks:[{embedded_element:'deep-rows-json'}],row_count:1}}],answer_items:[],figure_ids:[]});const o=open(r);assert(o.get('supporting-sections').innerHTML.includes('補助解析'));assert(!o.elements.has('deep-rows-json'));o.get('deep-rows-json').textContent='{"table_id":"deep-values","schema_sha256":"test-schema-deep-values","offset":0,"count":1,"values":["深い値"],"rows":[[0]]}';assert.equal(evaluate(o,'byTable.get("deep-values").rowsAt([0])[0].value'),'深い値');});
test('the selected answer opens its row block without decoding other blocks in the same table',()=>{
  const r=fixture(),section=r.sections[0],table=section.tables[0];
  table.rows=Array.from({length:1025},(_,i)=>({subject_id:'a',quantity_name:'quantity '+i,value:i}));
  section.answer_items[0].answer_refs[0].row_indices=[512];
  const parsed=[];
  const o=open(r,get=>{for(let i=0;i<3;i++){const el=get('test-Q-chunk-'+i),data=el.textContent;
    Object.defineProperty(el,'textContent',{get(){parsed.push(i);return data;}});}});
  assert(o.get('answers').innerHTML.includes('quantity 512'));
  assert.deepEqual(parsed,[1]);
  assert.equal(evaluate(o,'byTable.get("Q").rowsAt([512])[0].value'),512);
  assert.deepEqual(parsed,[1]);
});
test('diagnostic selection opens the shared observations and only the selected candidate block',()=>{
  const r=fixture(), subject='b', observations='saved-observations', values='saved-candidates';
  const keys=['candidate_id','partition','observation_table','point_index','predicted','residual','residual_valid','residual_plotted','residual_reason','working_prediction_valid'];
  const block=(id,offset)=>({offset,count:1,values:[id,'Selection',observations,0,7,-2,true,false,'excluded',true],rows:[keys.map((_,i)=>i)]});
  r.sections.push({id:'diagnostic-data',title:'Saved columns',answer_items:[],figure_ids:[],tables:[
    {id:observations,columns:[],rows:[{point_index:0,sample_id:'obs-1',observed:5}]},
    {id:values,columns:[],row_storage:{keys,row_count:2,starts:[0,1],chunks:[block('a',0),block('b',1)]}}]});
  r.plots.figures.push({id:'saved-residual',kind:'residual',collection:'individual',candidate_id:subject,
    partition:'Selection',subject_ids:[subject],model_ids:[],source_table:values,diagnostic:{observations,start:1,count:1,ordinate:'residual'}});
  r.presentation.figures['saved-residual']={row_count:1};
  const o=open(r,get=>Object.defineProperty(get('test-'+values+'-chunk-0'),'textContent',{get(){throw Error('unrelated candidate');}}));
  const row=evaluate(o,'plotById.get("saved-residual").rows[0]');
  assert.deepEqual([row.sample_id,row.x,row.y,row.valid,row.plotted,row.plot_reason],['obs-1',7,-2,true,false,'excluded']);
});
test('cross-table owner restores observed values without replacing a saved null',()=>{
  const r=fixture();
  r.shared_table_values=[{embedded_element:'saved-common-values'}];
  const sharedTable=id=>({id,columns:[],row_storage:{
    keys:['observation','masked','missing'],
    chunks:[{offset:0,count:1,values:[null,null],shared_values:[[0,0]],rows:[[0,1,-1]]}],row_count:1
  }});
  r.sections.push({id:'observation-owners',title:'Saved observations',
    tables:[sharedTable('parity-evidence'),sharedTable('residual-evidence')],answer_items:[],figure_ids:[]});
  const o=open(r);
  assert(!o.elements.has('saved-common-values'));
  o.get('saved-common-values').textContent='{"id":"row-7","x":-0.0}';
  for(const id of ['parity-evidence','residual-evidence']){
    const expression='byTable.get("'+id+'").rows[0]';
    assert.equal(evaluate(o,expression+'.observation.id'),'row-7');
    assert(evaluate(o,'Object.is('+expression+'.observation.x,-0)'));
    assert.equal(evaluate(o,expression+'.masked'),null);
    assert(!evaluate(o,'Object.hasOwn('+expression+',"missing")'));
  }

});
test('unselected equation components resolve once with private mutable coefficients',()=>{const r=fixture();r.equation_display={texts:{embedded_element:'equation-texts'},parameters:[{name:'a',value:-0,bounds:[-1,1]}]};for(const card of r.subjects.slice(1))card.equation_output={display_fields:{public_display_text:0},parameters_refs:[0]};const o=open(r);o.get('equation-texts').textContent='[{"value":"y=a*x"}]';assert.equal(evaluate(o,'byId.get("b").equation_output.public_display_text'),'y=a*x');evaluate(o,'byId.get("b").equation_output.parameters[0].bounds[0]=-7');assert.equal(evaluate(o,'byId.get("c").equation_output.parameters[0].bounds[0]'),-1);assert.equal(evaluate(o,'byId.get("b").equation_output.parameters[0].bounds[0]'),-7);});
test('ordered equation lines and native admission resolve their exact saved owners',()=>{const r=fixture();r.equation_display={texts:[{value:'first line'},{value:'second line'}]};Object.assign(r.subjects[1],{record_index:0,record_sha256:'state',native_result:{native_output_id:'native',native_snapshot_sha256:'snapshot',admission_output_ref:0},equation_output:{readable:{display_fields:{symbolic_lines:[1,0,1]}}}});r.hypotheses.records=[{record:{id:'b'},context:0,sha256:'state'}];r.hypotheses.contexts=[{origin:{summary:{native_outputs:[{native_output_id:'native',native_snapshot_sha256:'snapshot',admission:{status:'rejected',details:{signed:-0}}}]}}}];const o=open(r);assert.equal(JSON.stringify(evaluate(o,'byId.get("b").equation_output.readable.symbolic_lines')),JSON.stringify(['second line','first line','second line']));assert.equal(evaluate(o,'byId.get("b").native_result.admission.status'),'rejected');evaluate(o,'byId.get("b").native_result.admission.details.signed=7');assert.equal(evaluate(o,'report.hypotheses.contexts[0].origin.summary.native_outputs[0].admission.details.signed'),0);});
test('unselected equations stay folded without rendering every formula',()=>{const o=open(fixture());assert(o.get('subject-list').innerHTML.includes('data-lazy-subject="b"'));assert(o.get('subject-list').innerHTML.includes('元ID: b'));assert(!o.get('subject-list').innerHTML.includes('y=b*x'));assert(o.get('purpose').innerHTML.includes('y=a*x'));});
test('shared panels keep each fixed symbol and explain a saved change to the original equation',()=>{
  const r=fixture(),f=r.plots.figures[0];
  f.panel_group='response';f.subject_ids=['a'];f.equation_symbols={a:2};
  r.plots.figures.push({...f,id:'derived',subject_ids:['b'],equation_symbols:{b:14}});
  r.presentation.figures.derived={...r.presentation.figures.curve};
  r.plots.equation_symbols={a:2,b:14};
  r.subjects[0].equation_output.public_display_text='y=a*x-log(x)';
  r.subjects[0].equation_output.readable={exact_text:'a*x-log(x)',subexpressions:[
    {symbol:'s1',ast_path:[1],parent_operator:'sub',argument_role:'right operand'}],parts:[
    {id:'first',role:'additive_term',symbol:'A1'},{id:'removed',role:'additive_term',symbol:'A2',public_formula:'-log(x)'}]};
  r.subjects[1].figure_origin={subject_id:'a',removed_parts:[{id:'removed',ast_path:[1],name:'term2',formula:'-log(x)'}]};
  const o=open(r);
  const panels=evaluate(o,'figurePanels(report.plots.figures,["a","b"])');
  assert(panels.includes('data-panel-equations="[[&quot;a&quot;,&quot;f2&quot;],[&quot;b&quot;,&quot;f14&quot;]]"'));
  const derived=evaluate(o,'figureEquationKey(figureEquationLabels(plotById.get("derived"),["b"]),false)');
  for(const value of ['data-equation-symbol="f14"','y=b*x','y=a*x-log(x)','Original equation','A1 + A2','Removed A2 = -log(x)',
                      'working AST path 1','s1 · right operand of sub · display AST path 1'])assert(derived.includes(value),value);
});
test('equation details link to fitted slots in their archived coordinates',()=>{
  const r=fixture(), table={id:'subject_structure',title:'Saved fitted slots',role:'evidence',
    columns:['subject_id','coordinates','formula','arguments','parameters'].map(key=>({key,label:key})),
    rows:[{subject_id:'a',coordinates:'canonical working',formula:'c*u',arguments:[{name:'u',unit:'m'}],parameters:[{name:'c',value:2,unit:'1/m',role:'free'}]}]};
  r.sections.push({id:'conditions_and_rows',title:'Saved evidence',tables:[table],answer_items:[],figure_ids:[],subject_ids:['a']});
  const o=open(r);
  assert(o.get('subject-list').innerHTML.includes('href="#condition-table-subject_structure"'));
  const key='deferredTargets.get("condition-table-subject_structure")';
  evaluate(o,'deferredContent.get('+key+')()');
  const evidence=evaluate(o,'deferredContent.get('+key+')()');
  for(const value of ['id="condition-table-subject_structure"','canonical working','c*u','&quot;u&quot;','1/m','free'])assert(evidence.includes(value));
});
test('HTML labels, formulas, conditions and IDs are escaped',()=>{const r=fixture();r.sections[0].tables[0].rows[0].quantity_name='<img onerror="bad()">';r.subjects[0].equation_output.public_display_text='<script>bad()</script>';const o=open(r);assert(o.get('answers').innerHTML.includes('&lt;img'));assert(!o.get('answers').innerHTML.includes('<img'));assert(!o.get('purpose').innerHTML.includes('<script>bad'));});
test('an implicit relation does not gain an invented predictor',()=>{const r=fixture();r.subjects[0]={...subject('a'),kind:'implicit',equation_output:undefined,residual:{equation_output:{public_display_text:'R(x,y)=0'},prediction_unavailable_reason:'明示枝なし'}};const o=open(r);assert(o.get('subject-list').innerHTML.includes('R(x,y)=0'));assert(o.get('subject-list').innerHTML.includes('target予測誤差とは別'));assert(o.get('subject-list').innerHTML.includes('明示枝なし'));});
test('native original admission and current mathematical/numerical states stay separate',()=>{
 const r=fixture(),[original,derived]=r.subjects;
 Object.assign(original,{native_admission:{status:'accepted',stage:'original-check'},numerical_availability:{available:false,reason:'outside comparison pool'},native_state:{id:'original-point'},mathematical_state:{id:'changed-point',same_as_native:false}});
 Object.assign(derived,{native_fidelity:'derived fit evidence',discovery_fit:{solver_converged:false,finite_point_feasible:true},discovery_parent_subject_id:original.id});
 r.display_ids=[original.id,derived.id];
 const html=open(r).get('subject-list').innerHTML;
 for(const value of ['元nativeで実施した数値検査','この保存状態での数値実行・比較pool','original-check','outside comparison pool','original-point','changed-point','derived fit evidence','solver_converged','finite_point_feasible','親候補の式と条件',`data-subject="${original.id}"`])assert(html.includes(value));
});
test('an ensemble retains zero-weight members and their original guards',()=>{const r=fixture();r.subjects[0]={...subject('a'),kind:'ensemble',equation_output:undefined,execution_view:{name:'mixture'},members:[{index:0,weight:0,conditions:['x != 0'],guard_coordinates:'public',equation_output:{public_display_text:'1/x'}}]};const o=open(r),html=o.get('subject-list').innerHTML;assert(html.includes('保存重み 0'));assert(html.includes('1/x'));assert(html.includes('x != 0'));assert(html.includes('mixture'));});
test('reuse names actual files and operation-specific input meaning',()=>{const r=fixture();r.reuse={scope:'同梱は採用ではない',next_action:'load_result',operations:{point:'CSV入力'},subjects:{a:{source_id:'a',file:'subjects/a.json',kind:'explicit',operations:[operation('point_prediction')]}}};r.presentation.reuse_available_aliases=['a'];const o=open(r),html=o.get('reuse-state').innerHTML;assert(html.includes('download href="subjects/a.json"'));assert(html.includes('この操作へ渡す入力'));assert(html.includes('新入力の精度は未評価'));assert(html.includes('同梱は採用ではない'));});
test('an interval-only result links its calibration, prediction and observation history',()=>{const r=fixture();r.reuse={subjects:{},interval_artifact:{subject_id:'a',file:'interval/interval.json',prediction_file:'interval/prediction.json',coverage_observations_file:'interval/coverage_observations.json',operation:operation('observation_interval',{calibration:{alpha:.1}})}};r.presentation.reuse_interval_available=true;const html=open(r).get('reuse-state').innerHTML;assert(html.includes('href="interval/interval.json"'));assert(html.includes('href="interval/prediction.json"'));assert(html.includes('href="interval/coverage_observations.json"'));assert(html.includes('組で使います'));});
test('method and ordered-pair views do not reuse subject focus or each other',()=>{
  const r=fixture(), f={id:'tradeoff',title:'Method X · Selection',kind:'selection_tradeoff',collection:'method',subject_ids:['a','b'],supplementary:true,
    model_ids:['ma','mb'],x_label:'AST nodes',y_label:'Selection RMSE [m]',
    rows:[{candidate_id:'a',x:1,y:2,eligible:true,pareto:true,plotted:true},{candidate_id:'b',x:3,y:1,eligible:true,representative:true,pareto:false,plotted:true}]};
  const candidate={id:'b-fit',title:'Residuals · B · Selection',kind:'residual',collection:'method',subject_ids:['b'],model_ids:['mb'],
    rows:[{candidate_id:'b',x:1,y:-1,plotted:true}]};
  const pair={id:'pair-ba',title:'Prediction difference · B − A · Selection',kind:'selection_pair_difference',collection:'comparison',
    subject_ids:['b','a'],model_ids:['mb','ma'],rows:[{left:'b',right:'a',x:1,y:4,plotted:true}]};
  const observed={id:'b-comparison',title:'Observed vs predicted · B · Selection',kind:'observed_prediction',collection:'comparison',
    subject_ids:['b'],model_ids:['mb'],rows:[{candidate_id:'b',x:1,y:2,plotted:true}]};
  r.plots.figures.push(f,candidate,pair,observed);
  r.display_ids=['b'];
  r.subjects[1].parameters=[{name:'b1',value:2.5,unit:'m',role:'free'}];
  r.plots.method_groups=[
    {id:'method_1',method:'Method X',seed:7,candidate_ids:['a','b'],representative_id:'a',figure_id:'tradeoff',
     n_eligible:2,n_plotted:2,n_pareto_plotted:1,n_other_plotted:1,
     condition_sha256:'abcdef1234567',execution_states:[{status:'ok',native_execution_status:'completed'}],evaluation:{comparison_risk:{loss:'squared_error',aggregation:'rows'}}},
    {id:'method_2',method:'Method Y',seed:8,candidate_ids:[],status:'No candidate',reason:'No accepted equation'}];
  r.plots.comparison={active:true,subject_ids:['a','b'],overview_figure_ids:[],labels:{a:'A',b:'B'},
    partitions:[{partition:'Selection',role:'Selection observations',diagnostics:[{subject_id:'b',observed_prediction_id:'b-comparison'}]},
      {partition:'Final',role:'Final audit',history:'known_exposed',diagnostics:[]}],
    pairs:[{left:'b',right:'a',partition:'Selection',figure_id:'pair-ba',summary:{n_difference_valid:1,prediction_rms_difference:4,target_unit:'m'},detail_figure_ids:['curve']},
      {left:'b',right:'a',partition:'Final',figure_id:null,reason:'No joint finite audit rows'}]};
  for(const figure of [f,candidate,pair,observed])r.presentation.figures[figure.id]={row_count:figure.rows.length};
  r.presentation.figures.tradeoff.files={svg:'figures/method_x.svg',csv:'tables/method_x.csv'};
  const o=open(r);
  const method=o.get('method-readout').innerHTML,comparison=o.get('comparison-readout').innerHTML;
  assert(method.includes('data-lazy-plot="tradeoff"')&&method.includes('data-lazy-plot="b-fit"'));
  assert(method.includes('<details open class="figure-block" id="figure-tradeoff"'));
  for(const value of ['abcdef1234','Eligible 2','Execution · completed','Equal weight per row'])assert(method.includes(value));
  assert(method.includes('download>SVG')&&method.includes('download>CSV'));
  assert(!method.includes('pair-ba')&&comparison.includes('pair-ba')&&!comparison.includes('tradeoff'));
  assert(comparison.includes('B − A · Selection'));
  for(const value of ['Left · B','Right · A','b1','y=b*x','y=a*x','b &gt; 0','a &gt; 0','RMS prediction difference','b-comparison','href="#item-q-answer"'])assert(comparison.includes(value),value);
  assert(!comparison.includes('data-lazy-plot="curve"'));
  assert(!comparison.includes('Equation key'));
  assert(!o.get('answers').innerHTML.includes('pair-ba'));
  evaluate(o,'selectGraph("partition","Final")');
  const final=o.get('comparison-readout').innerHTML;
  for(const value of ['Left · B','Right · A','known_exposed','No joint finite audit rows'])assert(final.includes(value),value);
  assert(!final.includes('pair-ba'));
  assert.equal(o.get('method-readout').innerHTML,method);
  focus(o,'subject:a');
  assert.equal(JSON.stringify(evaluate(o,'figureView(plotById.get("tradeoff"),["a"]).indices')),'[0,1]');
  assert.equal(JSON.stringify(evaluate(o,'figureView(plotById.get("pair-ba"),["a"]).subject_ids')),'["b","a"]');
  assert(o.get('comparison-readout').innerHTML.includes('No joint finite audit rows'));
  const marks=[{row:'1',centerX:'110',centerY:'100'},{row:'0',centerX:'100',centerY:'100'}].map(dataset=>({dataset}));
  const chart={dataset:{figureId:'tradeoff'},querySelectorAll:()=>marks};
  const inspection={};
  o.context.mockElement={querySelector:()=>inspection};
  o.context.mockEvent={target:{closest:()=>({...marks[0],closest:()=>chart})}};
  evaluate(o,'inspectPoint(mockElement,mockEvent)');
  assert(inspection.innerHTML.includes('Selected saved rows · 2'));
  assert(inspection.innerHTML.indexOf('href="#subject-a"')<inspection.innerHTML.indexOf('href="#subject-b"'));
  marks[1].dataset.centerX='40';
  evaluate(o,'inspectPoint(mockElement,mockEvent)');
  assert(inspection.innerHTML.includes('Selected saved rows · 1'));
  evaluate(o,'selectGraph("method","method_2")');
  assert(o.get('method-readout').innerHTML.includes('No accepted equation'));
  assert(!o.get('method-readout').innerHTML.includes('data-lazy-plot'));
  assert(o.get('comparison-readout').innerHTML.includes('No joint finite audit rows'));
});
test('fixed comparison with no representatives retains its saved failure',()=>{
  const r=fixture();
  r.plots.comparison={active:true,subject_ids:[],overview_figure_ids:[],labels:{},partitions:[{partition:'Selection',diagnostics:[]}],
    pairs:[],metrics_table_ids:['observation_summary']};
  r.sections[0].tables.push({id:'observation_summary',title:'Saved run outcomes',columns:[{key:'method',label:'Method'},{key:'reason',label:'Reason'}],
    rows:[{subject_id:null,method:'PySR',reason:'No eligible result'}]});
  const o=open(r),comparison=o.get('comparison-readout').innerHTML;
  assert(!o.get('comparison-link').hidden);
  assert(comparison.includes('No eligible result'));
  assert(comparison.includes('No fixed equation'));
  assert(!comparison.includes('data-lazy-plot'));
});
test('fixed audit renders the saved relative criterion separately from absolute RMSE',()=>{
  const r=fixture();
  r.plots.comparison={active:true,subject_ids:['a','b'],overview_figure_ids:[],labels:{a:'A',b:'B'},
    partitions:[{partition:'External',diagnostics:[]}],pairs:[],metrics_table_ids:['audit_metrics','audit_prediction_comparison']};
  r.sections[0].tables.push(
    {id:'audit_metrics',title:'Absolute RMSE',columns:[{key:'prediction_support',label:'Absolute check'}],
      rows:[{subject_id:'a',partition:'External',prediction_support:true}]},
    {id:'audit_prediction_comparison',title:'Minimum improvement',primary_columns:['reference_id','region','status'],
      columns:[{key:'reference_id',label:'Reference'},{key:'region',label:'Region'},{key:'status',label:'Relative check'}],
      rows:[{subject_id:'a',reference_id:'b',partition:'External',region:'planned',status:'threshold_not_met'}]});
  const comparison=open(r).get('comparison-readout').innerHTML;
  for(const value of ['Absolute RMSE','Minimum improvement','Reference','planned','threshold_not_met'])assert(comparison.includes(value),value);
});
test('mathematical comparison keeps its exact saved pair and answer without observation plots',()=>{
  const r=fixture(),section=r.sections[0];
  section.tables.push({id:'math-pair',title:'Guard-aware equality',primary_columns:['equality_status_display'],
    columns:[{key:'equality_status_display',label:'Saved proof status'}],
    rows:[{left:'a',right:'b',equality_status_display:'Proof unavailable on original guard'},
      {left:'b',right:'c',equality_status_display:'Unrelated comparison'}]});
  section.answer_items[0].detail_refs=[{table_id:'math-pair',row_indices:[0]}];
  r.plots.comparison={active:true,subject_ids:['a','b'],overview_figure_ids:[],labels:{a:'A',b:'B'},
    partitions:[],pairs:[{left:'a',right:'b',partition:null,figure_id:null,detail_table_ids:['math-pair']}]};
  const o=open(r),comparison=o.get('comparison-readout').innerHTML;
  assert(comparison.includes('Left · A')&&comparison.includes('Right · B'));
  assert(comparison.includes('Proof unavailable on original guard')&&comparison.includes('href="#item-q-answer"'));
  assert(!comparison.includes('Unrelated comparison')&&!comparison.includes('data-lazy-plot')&&!comparison.includes('Observed vs predicted'));
});
test('repeated presentation does not change the caller declaration',()=>{const r=fixture(),before=JSON.stringify(r),o=open(r);evaluate(o,'render();render()');assert.equal(JSON.stringify(r),before);});
async function compressedEvidence(){
  const {gzipSync}=require('node:zlib'),r=fixture();
  r.attachments[0].result={embedded_element:'cold-answer'};
  r.hypotheses.contexts=[{embedded_element:'cold-context'}];
  const decoded=[];
  const o=open(r,(get,context)=>{
    Object.assign(context,{Blob,DecompressionStream,Response,atob(value){decoded.push(value);return atob(value);}});
    Object.assign(get('cold-answer'),{id:'cold-answer',dataset:{savedEncoding:'gzip'},textContent:gzipSync(JSON.stringify({text:'saved value and reason'})).toString('base64')});
    Object.assign(get('cold-context'),{id:'cold-context',dataset:{savedEncoding:'gzip'},textContent:'corrupt'});
  });
  assert.equal(decoded.length,0);
  o.context.element={dataset:{evidence:'owner'},nextElementSibling:{textContent:''}};
  await Promise.all([evaluate(o,'loadEvidence(element)'),evaluate(o,'loadEvidence(element)')]);
  assert.equal(decoded.length,1);
  assert.match(o.context.element.nextElementSibling.textContent,/saved value and reason/);
  await evaluate(o,'loadEvidence(element)');
  assert.equal(decoded.length,1);
  o.context.element={dataset:{context:'0'},nextElementSibling:{textContent:''}};
  await evaluate(o,'loadContext(element)');
  assert.equal(decoded.length,2);
  assert.match(o.context.element.nextElementSibling.textContent,/保存した根拠を読み込めませんでした/);
  console.log('PASS compressed evidence loads once on demand and failure is local');
}
compressedEvidence().then(()=>console.log((passed+1)+' offline report behavior checks passed'),error=>{console.error(error);process.exitCode=1;});
