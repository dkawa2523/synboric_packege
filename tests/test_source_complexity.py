"""Source-coordinate budgets act before finite-pool truncation."""
import json

import numpy as np
from ml_platform_symbolic.expressions import parse_expression


def test_runner_finite_pool_uses_source_size_before_discard(tmp_path, bounded_pool_job):
 from ml_platform_symbolic.engines.base import DiscoveryRequest,DiscoveryResult,checked_candidate
 from ml_platform_symbolic.engines.runner import _persist_result
 variables=[{'id':f'x{i}','column':f'w{i}','unit':'1','domain':[-10,10]} for i in range(2)]
 source=[{'id':f'x{i}','column':f'u{i}','unit':'1'} for i in range(2)]
 geometry={'source_variables':source,'map':{'kind':'affine_chart','source_columns':['u0','u1'],'target_columns':['w0','w1'],'forward':{'matrix':[[2,0],[0,1]],'offset':[1,0]}}}
 request=DiscoveryRequest(np.array([[3.,1.5],[3.,1.5]]),np.array([3.,3.]),np.arange(2),variables,{'column':'y','unit':'1'},['add'],{'max_nodes':20,'require_units':False,'probes':[]},17,{})
 candidates=[
  checked_candidate('A',parse_expression('x0',variables,trainable=False),request,lambda rows: rows[:,0],origin='constructed'),
  checked_candidate('B',parse_expression('x1+x1',variables,trainable=False),request,lambda rows: 2*rows[:,1],origin='constructed'),
 ]
 job=bounded_pool_job('dictionary', request)
 _persist_result(DiscoveryResult(candidates,'ok',{}),tmp_path/'job.json',job,request,{'input_geometry':geometry})
 rows=[json.loads(line) for line in (tmp_path/'candidates.jsonl').read_text().splitlines()]
 assert [r['candidate_id'] for r in rows]==['B']
