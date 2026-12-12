import os,json,time,argparse,hashlib
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
p=argparse.ArgumentParser();p.add_argument('--split',default='validation');p.add_argument('--limit',type=int,default=0);p.add_argument('--model',default='bart');p.add_argument('--prefix',default='');a=p.parse_args()
R=Path(__file__).parent;torch.set_num_threads(4);torch.manual_seed(20261016)
data=json.loads((R/'data'/f'{a.split}.json').read_text());data=data[:a.limit] if a.limit else data
out=R/f'{a.prefix or a.split}_candidates.jsonl';done={}
weight_file=R/a.model/'model.safetensors'
weight_hash=hashlib.sha256()
with weight_file.open('rb') as f:
 while block:=f.read(8*1024*1024):weight_hash.update(block)
fingerprint={'model_path':a.model,'model_sha256':weight_hash.hexdigest(),'data_sha256':hashlib.sha256((R/'data'/f'{a.split}.json').read_bytes()).hexdigest(),'limit':a.limit,'beams':4,'returned_candidates':4,'sampling':False,'length_bound':'min(128, 2*input_batch_tokens+16)'}
metadata=out.with_suffix('.model.json')
if metadata.exists():assert json.loads(metadata.read_text())==fingerprint,'Generator or inputs changed; use a fresh output prefix'
elif out.exists():raise RuntimeError('Legacy candidate cache has no model fingerprint; regenerate with a fresh prefix')
else:metadata.write_text(json.dumps(fingerprint,indent=2))
if out.exists():
 for line in out.read_text().splitlines():
  r=json.loads(line);done[(r['dataset'],r['source'])]=r
tok=AutoTokenizer.from_pretrained(R/a.model,local_files_only=True)
m=AutoModelForSeq2SeqLM.from_pretrained(R/a.model,local_files_only=True).eval().to("cuda")
todo=[r for r in data if (r['dataset'],r['source']) not in done];todo.sort(key=lambda r:len(tok.encode(r['source'])))
t=time.time()
with out.open('a') as f:
 for i in range(0,len(todo),8):
  rows=todo[i:i+8];inputs=tok([r['source'] for r in rows],padding=True,return_tensors='pt').to('cuda')
  assert inputs.input_ids.shape[1]<1024
  with torch.inference_mode():
   z=m.generate(**inputs,num_beams=4,num_return_sequences=4,max_new_tokens=min(128,inputs.input_ids.shape[1]*2+16),early_stopping=True,return_dict_in_generate=True,output_scores=True)
  texts=tok.batch_decode(z.sequences,skip_special_tokens=True)
  for j,r in enumerate(rows):
   q=dict(r,candidates=[{'text':texts[j*4+k],'beam_rank':k,'generation_score':float(z.sequences_scores[j*4+k])} for k in range(4)])
   f.write(json.dumps(q,ensure_ascii=False)+'\n')
  f.flush();print(a.split,'generated',min(i+8,len(todo)),'/',len(todo),'seconds',round(time.time()-t,1),flush=True)
