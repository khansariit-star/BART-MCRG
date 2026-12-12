import json,sys,argparse,time
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
from selector_policy import select
R=Path(__file__).parent;p=argparse.ArgumentParser();p.add_argument('--split',default='validation');p.add_argument('--input',default='');p.add_argument('--prefix',default='');p.add_argument('--selector-config',default='frozen_selector.json');a=p.parse_args();torch.set_num_threads(4)
cfg=json.loads((R/a.selector_config).read_text())['selected']['config']
if a.split=='validation':
 data=json.loads((R/(a.input or 'validation_scored.json')).read_text());inputs=[dict(r,chosen=select(r,cfg)) for r in data]
else:
 raw=(R/(a.input or 'final_candidates.jsonl')).read_text();data=json.loads(raw) if (a.input or '').endswith('.json') else [json.loads(s) for s in raw.splitlines()];inputs=[dict(r,chosen=1) for r in data]
 if a.input and a.input.endswith('_candidates.jsonl'):
  sibling=R/a.input.replace('_candidates.jsonl','_scored.json')
  if sibling.exists():
   cached=json.loads(sibling.read_text())
   assert [(r['source'],[c['text'] for c in r['candidates']]) for r in data]==[(r['source'],[c['text'] for c in r['candidates']]) for r in cached]
   inputs=[dict(r,chosen=1) for r in cached]
out=R/f'{a.prefix or ("grammar_"+a.split)}_candidates.jsonl';done=set()
if out.exists():done={json.loads(x)['source'] for x in out.read_text().splitlines()}
skip=[r for r in inputs if r['source'] not in done and r['candidates'][r['chosen']].get('internal_fluency',0)>=.95]
with out.open('a') as f:
 for r in skip:
  text=r['candidates'][r['chosen']]['text'];q={k:v for k,v in r.items() if k not in ['candidates','chosen']};q['candidates']=[dict(r['candidates'][r['chosen']],method='independent_rerank'),dict(r['candidates'][r['chosen']],method='grammar_candidate')];f.write(json.dumps(q,ensure_ascii=False)+'\n')
done.update(r['source'] for r in skip)
todo=[r for r in inputs if r['source'] not in done];todo.sort(key=lambda r:len(r['candidates'][r['chosen']]['text']))
tok=AutoTokenizer.from_pretrained(R/'grammar',local_files_only=True);m=AutoModelForSeq2SeqLM.from_pretrained(R/'grammar',local_files_only=True).eval().to("cuda");t=time.time()
with out.open('a') as f:
 for st in range(0,len(todo),8):
  group=todo[st:st+8];texts=[r['candidates'][r['chosen']]['text'] for r in group];b=tok(['grammar: '+x for x in texts],padding=True,return_tensors='pt').to('cuda')
  with torch.inference_mode():z=m.generate(**b,num_beams=4,max_new_tokens=min(128,b.input_ids.shape[1]*2+16),early_stopping=True)
  repairs=tok.batch_decode(z,skip_special_tokens=True)
  for r,text,repair in zip(group,texts,repairs):
   q={k:v for k,v in r.items() if k not in ['candidates','chosen']};q['candidates']=[dict(r['candidates'][r['chosen']],method='independent_rerank'),{'text':repair,'method':'grammar_candidate'}]
   f.write(json.dumps(q,ensure_ascii=False)+'\n')
  f.flush();print(a.split,'grammar',min(st+8,len(todo)),'/',len(todo),'seconds',round(time.time()-t,1),flush=True)
