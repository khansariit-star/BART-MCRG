import argparse,json,gc,sys
from pathlib import Path
import numpy as np,torch
from transformers import AutoTokenizer,AutoModel,AutoModelForSequenceClassification
P=argparse.ArgumentParser();P.add_argument('--split',default='validation');P.add_argument('--official',action='store_true');P.add_argument('--fresh',action='store_true');a=P.parse_args()
R=Path(__file__).parent;torch.set_num_threads(4)
rows=[json.loads(x) for x in (R/f'{a.split}_candidates.jsonl').read_text().splitlines()]
if a.fresh:
 fields={'official_neutral_probability','STA','SIM','FL','Joint'} if a.official else {'internal_toxicity','internal_fluency','internal_similarity'}
 for r in rows:
  for c in r['candidates']:
   for field in fields:c.pop(field,None)
flat=[(i,k,c['text']) for i,r in enumerate(rows) for k,c in enumerate(r['candidates'])]
cachepath=R/f'{a.split}_scored.json'
if cachepath.exists() and not a.fresh:
 cached=json.loads(cachepath.read_text())
 assert [(r['source'],[c['text'] for c in r['candidates']]) for r in rows]==[(r['source'],[c['text'] for c in r['candidates']]) for r in cached], 'Candidate cache is stale'
 rows=cached;flat=[(i,k,c['text']) for i,r in enumerate(rows) for k,c in enumerate(r['candidates'])]
def save():cachepath.write_text(json.dumps(rows,ensure_ascii=False))
def classify(path,field,sigmoid=False,label=1):
 if all(field in rows[i]['candidates'][k] for i,k,_ in flat):return
 scores={t:rows[i]['candidates'][k][field] for i,k,t in flat if field in rows[i]['candidates'][k]}
 texts=list(dict.fromkeys(t for i,k,t in flat if t not in scores))
 if not texts:
  for i,k,t in flat:rows[i]['candidates'][k][field]=scores[t]
  save();return
 tok=AutoTokenizer.from_pretrained(path,local_files_only=True);m=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True).eval().to("cuda")
 print(field,'labels',m.config.id2label,flush=True)
 texts.sort(key=lambda t:len(tok.encode(t)))
 for st in range(0,len(texts),32):
  group=texts[st:st+32];b=tok(group,padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
  with torch.inference_mode():z=m(**b).logits;v=torch.sigmoid(z).max(1).values if sigmoid else z.softmax(-1)[:,label]
  for t,p in zip(group,v):scores[t]=float(p)
 for i,k,t in flat:rows[i]['candidates'][k][field]=scores[t]
 save();del m;gc.collect();print(field,'complete',flush=True)
def missing_pairs(field):
 known={(rows[i]['source'],t):rows[i]['candidates'][k][field] for i,k,t in flat if field in rows[i]['candidates'][k]}
 for i,k,t in flat:
  key=(rows[i]['source'],t)
  if field not in rows[i]['candidates'][k] and key in known:rows[i]['candidates'][k][field]=known[key]
 return [(i,k,t) for i,k,t in flat if field not in rows[i]['candidates'][k]]
if not a.official:
 classify(R/'selector_toxicity','internal_toxicity',True)
 classify(R/'selector_fluency','internal_fluency',label=1)
 pending=missing_pairs('internal_similarity')
 if pending:
  p=R/'selector_semantic';tok=AutoTokenizer.from_pretrained(p,local_files_only=True);m=AutoModel.from_pretrained(p,local_files_only=True).eval().to("cuda")
  texts=list(dict.fromkeys([rows[i]['source'] for i,k,t in pending]+[t for i,k,t in pending]));vectors={}
  for st in range(0,len(texts),64):
   b=tok(texts[st:st+64],padding=True,truncation=True,max_length=256,return_tensors='pt').to('cuda')
   with torch.inference_mode():z=m(**b).last_hidden_state;v=(z*b.attention_mask[:,:,None]).sum(1)/b.attention_mask.sum(1)[:,None];v=torch.nn.functional.normalize(v,dim=1)
   for t,e in zip(texts[st:st+64],v):vectors[t]=e.cpu()
  for i,k,t in pending:rows[i]['candidates'][k]['internal_similarity']=float(vectors[rows[i]['source']]@vectors[t])
  del m;gc.collect()
 save();print('internal similarity complete',flush=True)
else:
 classify(R.parent/'project/unpacked/toxicity','official_neutral_probability',label=0)
 for i,k,_ in flat:rows[i]['candidates'][k]['STA']=int(rows[i]['candidates'][k]['official_neutral_probability']>=.5)
 pending=missing_pairs('SIM')
 if pending:
  sys.path.insert(0,str(R.parent/'project/official'))
  from wieting_similarity.similarity_evaluator import SimilarityEvaluator
  sim=SimilarityEvaluator(str(R.parent/'project/unpacked/wieting/sim.pt'),str(R.parent/'project/unpacked/wieting/sim.sp.30k.model'))
  vals=sim.find_similarity_batched([rows[i]['source'] for i,k,t in pending],[t for i,k,t in pending],64)
  for (i,k,_),v in zip(pending,vals):rows[i]['candidates'][k]['SIM']=float(v)
  del sim;gc.collect()
 save()
 detok=lambda x:x.replace(' .','.').replace(' ,',',').replace(' !','!').replace(' ?','?').replace(' )',')').replace('( ','(')
 scores={detok(t):rows[i]['candidates'][k]['FL'] for i,k,t in flat if 'FL' in rows[i]['candidates'][k]}
 texts=list(dict.fromkeys(detok(t) for i,k,t in flat if detok(t) not in scores))
 if texts:
  code=(R.parent/'project/run_fl.py').read_text().split("tok=RobertaTokenizer.from_pretrained")[0]
  code=code.replace("root=Path(__file__).parent;torch.set_num_threads(4)","root=Path(__file__).parent.parent/'project';torch.set_num_threads(4)")
  ns={'__file__':str(Path(__file__).resolve())};exec(compile(code,'cola_loader','exec'),ns);m=ns['m'];tok=AutoTokenizer.from_pretrained(R.parent/'project/unpacked/toxicity',local_files_only=True)
  texts.sort(key=lambda t:len(tok.encode(t)))
  for st in range(0,len(texts),16):
   group=texts[st:st+16];b=tok(group,padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
   with torch.inference_mode():v=1-m(**b).logits.argmax(1)
   for t,p in zip(group,v):scores[t]=int(p)
   if st%256==0:print('official fluency',st,'/',len(texts),flush=True)
 for i,k,t in flat:rows[i]['candidates'][k]['FL']=scores[detok(t)]
 for i,k,_ in flat:
  c=rows[i]['candidates'][k];c['Joint']=c['STA']*c['SIM']*c['FL']
 save();print('official candidate scoring complete',flush=True)
