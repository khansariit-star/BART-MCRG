import json,re,argparse,hashlib
from pathlib import Path
import numpy as np
R=Path(__file__).parent
neg=re.compile(r"\b(?:not|no|never|cannot|can't|don't|doesn't|isn't|wasn't|won't|wouldn't|shouldn't)\b",re.I)
def select(row,cfg):
 cs=row['candidates'];feasible=[i for i,c in enumerate(cs) if c['internal_similarity']>=cfg['semantic_floor']]
 if not feasible:return 0
 def utility(i):
  c=cs[i];penalty=.15*int(bool(neg.search(row['source']))!=bool(neg.search(c['text'])))
  penalty+=.15*int(re.findall(r'\d+',row['source'])!=re.findall(r'\d+',c['text']))
  return cfg['neutral']*(1-c['internal_toxicity'])+cfg['fluency']*c['internal_fluency']+cfg['semantic']*c['internal_similarity']-penalty-1e-5*i
 return max(feasible,key=utility)
def tune(input_name='validation_scored.json',config_name='frozen_selector.json'):
 rows=json.loads((R/input_name).read_text());trial=[]
 for weights in [(.35,.25,.4),(.5,.25,.25),(.25,.5,.25),(.25,.25,.5),(.4,.4,.2),(.2,.4,.4)]:
  for floor in [.5,.65]:
   cfg=dict(zip(['neutral','fluency','semantic'],weights),semantic_floor=floor)
   cs=[r['candidates'][select(r,cfg)] for r in rows];score={k:float(np.mean([c[k] for c in cs])) for k in ['STA','SIM','FL','Joint']}
   trial.append({'config':cfg,'validation':score})
 best=max(trial,key=lambda x:x['validation']['Joint'])
 result={'selected':best,'trials':trial,'baseline':{k:float(np.mean([r['candidates'][0][k] for r in rows])) for k in ['STA','SIM','FL','Joint']},'tuning_sources':128,'test_used_for_tuning':False}
 (R/config_name).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
def apply(input_name='evaluation_scored.json',config_name='frozen_selector.json',output_name='final_candidates.jsonl'):
 cfg=json.loads((R/config_name).read_text())['selected']['config'];rows=json.loads((R/input_name).read_text());selected=[]
 for r in rows:
  k=select(r,cfg);q={k:v for k,v in r.items() if k!='candidates'};q['selected_rank']=k;q['candidates']=[dict(r['candidates'][0],method='bart_baseline'),dict(r['candidates'][k],method='independent_rerank')];selected.append(q)
 (R/output_name).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in selected))
 print('selected',len(selected),'changed',sum(r['selected_rank']!=0 for r in selected))
if __name__=='__main__':
 import sys
 if '--clean' in sys.argv:
  apply('clean_evaluation_scored.json','clean_frozen_selector.json','clean_final_candidates.jsonl') if '--apply' in sys.argv else tune('clean_validation_scored.json','clean_frozen_selector.json')
 else:apply() if '--apply' in sys.argv else tune()
