"""Source-coordinate budgets act before finite-pool truncation."""
import json

import numpy as np
from ml_platform_symbolic.expressions import parse_expression


def test_runner_finite_pool_uses_source_size_before_discard(tmp_path):
 from ml_platform_symbolic.engines.base import Candidate,DiscoveryRequest,DiscoveryContext,DiscoveryResult
 from ml_platform_symbolic.engines.runner import _persist_result
 variables=[{'id':f'x{i}','column':f'w{i}','unit':'1','domain':[-10,10]} for i in range(2)]
 source=[{'id':f'x{i}','column':f'u{i}','unit':'1'} for i in range(2)]
 geometry={'source_variables':source,'map':{'kind':'affine_chart','source_columns':['u0','u1'],'target_columns':['w0','w1'],'forward':{'matrix':[[2,0],[0,1]],'offset':[1,0]}}}
 request=DiscoveryRequest(np.array([[3.,1.5],[3.,1.5]]),np.array([3.,3.]),np.arange(2),variables,{'column':'y','unit':'1'},['add'],{'max_nodes':20,'require_units':False,'probes':[]},17,{})
 candidates=[Candidate(name,'dictionary',17,parse_expression(expr,variables,trainable=False),{'passed':True}) for name,expr in [('A','x0'),('B','x1+x1')]]
 job={'engine':'dictionary','seed':17,'candidate_pool_policy':'pareto_diverse','max_export_candidates':1}
 _persist_result(DiscoveryResult(candidates,'ok',{}),tmp_path/'job.json',job,request,DiscoveryContext(tmp_path,provenance={'input_geometry':geometry}),None,['add'])
 rows=[json.loads(line) for line in (tmp_path/'candidates.jsonl').read_text().splitlines()]
 assert [r['candidate_id'] for r in rows]==['B']
