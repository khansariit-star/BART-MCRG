import os,sys,json,hashlib,gc,time
from pathlib import Path
import numpy as np
import torch
from transformers import RobertaTokenizer,RobertaForSequenceClassification
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--input',default='fresh_outputs.jsonl');ap.add_argument('--output',default='stage03_official');cli=ap.parse_args()
ROOT=Path('/kaggle/working/BART_MCRG')
torch.set_num_threads(4)
torch.manual_seed(20261020)
O=Path('/kaggle/working/completion/recent_baselines/standard_paradetox/official_evaluation');O.mkdir(parents=True,exist_ok=True)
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
 m=RobertaForSequenceClassification.from_pretrained(ROOT/'models/toxicity',local_files_only=True).eval().float().to("cuda")
 for i in range(0,len(pending),32):
  group=pending[i:i+32];b=tok(group,padding=True,return_tensors='pt').to("cuda")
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


assert set(sta) == set(texts)

assert set(sim) == {
    pairkey(p) for p in pairs
}

assert all(v in [0, 1] for v in sta.values())

assert np.isfinite(
    list(sim.values())
).all()

save("STA_SIM_COMPLETE.json", {
    "input_sha256": fingerprint,
    "STA_unique_outputs": len(sta),
    "SIM_unique_pairs": len(sim),
    "historical_cache_used": False,
    "STA_device": "cuda",
    "SIM_implementation": "original_wieting_cpu",
    "complete": True
})

print("\nSTA AND SIM COMPLETED", flush=True)
