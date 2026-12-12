import os,sys,json,hashlib,gc,time
from pathlib import Path
import numpy as np
import torch
from transformers import RobertaTokenizer,RobertaForSequenceClassification
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--input',default='fresh_outputs.jsonl');ap.add_argument('--output',default='stage03_official');cli=ap.parse_args()
ROOT=Path(__file__).resolve().parent
torch.set_num_threads(4)
torch.manual_seed(20261020)
O=ROOT/'checkpoints'/cli.output;O.mkdir(parents=True,exist_ok=True)
rows=[json.loads(x) for x in (ROOT/cli.input).read_text().splitlines()]
fingerprint=hashlib.sha256((ROOT/cli.input).read_bytes()).hexdigest()
meta=O/'input_sha256.txt'
if meta.exists():assert meta.read_text()==fingerprint
else:meta.write_text(fingerprint)
def save(name,obj):
 p=O/name;t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,ensure_ascii=False));t.replace(p)
def load(name):
 p=O/name;return json.loads(p.read_text()) if p.exists() else {}
texts=list(dict.fromkeys(r['output'] for r in rows))
tok=RobertaTokenizer.from_pretrained(ROOT/'models/toxicity',local_files_only=True)
sta=load('STA.json')
pending=[s for s in texts if s not in sta]
if pending:
 m=RobertaForSequenceClassification.from_pretrained(ROOT/'models/toxicity',local_files_only=True).eval()
 for i in range(0,len(pending),32):
  group=pending[i:i+32];b=tok(group,padding=True,return_tensors='pt')
  assert b.input_ids.shape[1]<=512
  with torch.inference_mode():v=1-m(**b).logits.argmax(1)
  sta.update(zip(group,v.tolist()));save('STA.json',sta)
  print('STA',i+len(group),'/',len(pending),flush=True)
 del m;gc.collect()
pairs=list(dict.fromkeys((r['source'],r['output']) for r in rows))
def pairkey(p):return json.dumps(p,ensure_ascii=False)
sim=load('SIM.json');pending=[p for p in pairs if pairkey(p) not in sim]
if pending:
 sys.path.insert(0,str(ROOT/'recovered/DSCL_Detox_verified_evaluation/code'))
 from wieting_cpu.similarity_evaluator import SimilarityEvaluator
 m=SimilarityEvaluator(str(ROOT/'verified_models/wieting/sim.pt'),str(ROOT/'verified_models/wieting/sim.sp.30k.model'))
 for i in range(0,len(pending),64):
  group=pending[i:i+64];v=m.find_similarity_batched([p[0] for p in group],[p[1] for p in group],64)
  sim.update((pairkey(p),float(x)) for p,x in zip(group,v));save('SIM.json',sim)
  print('SIM',i+len(group),'/',len(pending),flush=True)
 del m;gc.collect()
detok=lambda x:x.replace(' .','.').replace(' ,',',').replace(' !','!').replace(' ?','?').replace(' )',')').replace('( ','(')
fl=load('FL.json');pending=list(dict.fromkeys(detok(t) for t in texts if detok(t) not in fl))
if pending:
 np.float=float;np.int=int
 sys.path.insert(0,str(ROOT/'fairseq_source'))
 from fairseq import tasks
 from fairseq.data.data_utils import collate_tokens
 from fairseq.data.encoders.gpt2_bpe import GPT2BPE
 import types
 ck=torch.load(ROOT/'models/cola/checkpoint_best.pt',map_location='cpu',weights_only=False)
 args=ck['args'];args.data=str(ROOT/'models/cola_data/cola-bin')
 task=tasks.setup_task(args);m=task.build_model(args)
 result=m.load_state_dict(ck['model'],strict=True)
 assert not result.missing_keys and not result.unexpected_keys
 del ck;gc.collect();m.eval()
 bpe=GPT2BPE(types.SimpleNamespace(gpt2_encoder_json=str(ROOT/'models/gpt2_bpe/encoder.json'),gpt2_vocab_bpe=str(ROOT/'models/gpt2_bpe/vocab.bpe')))
 mismatches=0
 for t in list(dict.fromkeys(detok(t) for t in texts)):
  ids=task.source_dictionary.encode_line('<s> '+bpe.encode(t)+' </s>',append_eos=False,add_if_not_exist=False).long()
  mismatches+=int(ids.tolist()!=tok.encode(t))
 assert mismatches==0
 save('fairseq_verification.json',{'strict_load':True,'tokenization_mismatches':mismatches,'verified_unique_outputs':len(texts),'source_commit':'df2f84ce619edddb80e720a56abc74d5490fed99','label_rule':'FL = 1 - argmax(logits)'})
 for i in range(0,len(pending),8):
  group=pending[i:i+8]
  batch=collate_tokens([task.source_dictionary.encode_line('<s> '+bpe.encode(t)+' </s>',append_eos=False,add_if_not_exist=False).long() for t in group],pad_idx=1)[:,:512]
  with torch.inference_mode():logits,_=m(batch,features_only=True,classification_head_name='sentence_classification_head');v=1-logits.argmax(1)
  fl.update(zip(group,v.tolist()));save('FL.json',fl)
  print('FL',i+len(group),'/',len(pending),flush=True)
 del m;gc.collect()
import pandas as pd
for r in rows:
 r['STA']=sta[r['output']];r['SIM']=sim[pairkey((r['source'],r['output']))];r['FL']=fl[detok(r['output'])];r['Joint']=r['STA']*r['SIM']*r['FL']
df=pd.DataFrame(rows);assert np.isfinite(df[['STA','SIM','FL','Joint']].to_numpy()).all()
df.to_csv(O/'per_example.csv',index=False)
df.groupby(['split','dataset','method'])[['STA','SIM','FL','Joint']].agg(['mean','count']).to_csv(O/'metric_means.csv')
save('COMPLETE.json',{'fresh_official_evaluation':True,'rows':len(df),'input_sha256':fingerprint})
print('COMPLETE',len(df),flush=True)
