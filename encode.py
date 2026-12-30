"""Generate cosine matrices. Requires PyTorch only for a new model run."""
from pathlib import Path
import gc
import hashlib
import json
import os
import platform
from urllib.request import urlopen
import numpy as np
from corpus import ROOT,LANGS,reconstruct

MODELS = {
    "LaBSE": ("sentence-transformers/LaBSE","836121a0533e5664b21c7aacc5d22951f2b8b25b"),
    "E5-base": ("intfloat/multilingual-e5-base","d128750597153bb5987e10b1c3493a34e5a4502a"),
    "MiniLM": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2","e8f8c211226b894fcb81acc59f3b34ba3efd5f42")
}
PAIRS = {"novel":[("ko","en"),("ru","en"),("ko","ru")],
         "kor":[("ko","en")],"rus":[("ru","en")]}
SEED=42
LIMIT=128
BASE_URL="https://raw.githubusercontent.com/facebookresearch/LASER/main/data/tatoeba/v1/"

def parallel(key, folder=None):
    checks=json.loads((ROOT/"data/tatoeba_sha256.json").read_text())
    out={}
    for lang in (key,"eng"):
        file=f"tatoeba.{key}-eng.{lang}"
        if folder:
            raw=(Path(folder)/file).read_bytes()
        else:
            with urlopen(BASE_URL+file,timeout=120) as conn:
                raw=conn.read()
        if hashlib.sha256(raw).hexdigest()!=checks[file]:
            raise ValueError(f"Tatoeba v1: проверьте версию файла {file}")
        lines=raw.decode("utf-8").splitlines()
        if len(set(lines))!=1000 or len(lines)!=1000:
            raise ValueError("Ожидалось 1000 разных строк")
        out[lang[:2]]=lines
    return out

def encode_one(model,sets,batch_size=48):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel,AutoTokenizer
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)
    if device=="cpu": torch.set_num_threads(min(6,os.cpu_count() or 1))
    repo,version=MODELS[model]
    local=os.getenv("HF_MODEL_DIR")
    source=str(Path(local)/repo) if local else repo
    kwargs={} if local else dict(revision=version)
    tok=AutoTokenizer.from_pretrained(source, **kwargs)
    net=AutoModel.from_pretrained(source,use_safetensors=True,**kwargs).to(device).eval()
    if model=="LaBSE":
        rel="2_Dense/model.safetensors"
        path=str(Path(source)/rel) if local else hf_hub_download(repo,rel,revision=version)
        dense=load_file(path,device=device)
    prefix="query: " if model=="E5-base" else ""
    diagnostics=[]
    @torch.inference_mode()
    def one(texts,key,lang):
        texts=[prefix+t for t in texts]
        lengths=[len(q) for q in tok(texts,truncation=False,verbose=False)["input_ids"]]
        diagnostics.append(dict(model=model,corpus=key,lang=lang,n=len(texts),
                         max_tokens=max(lengths),truncated=sum(n>LIMIT for n in lengths)))
        order=sorted(range(len(texts)),key=lambda i:len(texts[i]))
        batches=[]
        for start in range(0,len(order),batch_size):
            chunk=[texts[i] for i in order[start:start+batch_size]]
            inputs=tok(chunk,padding=True,truncation=True,max_length=LIMIT,return_tensors="pt").to(device)
            h=net(**inputs).last_hidden_state
            if model=="LaBSE":
                emb=torch.tanh(F.linear(h[:,0],dense["linear.weight"],dense["linear.bias"]))
            else:
                mask=inputs.attention_mask.unsqueeze(-1).to(h.dtype)
                emb=(mask*h).sum(1)/mask.sum(1).clamp(min=1)
            batches.append(F.normalize(emb.float(),dim=1).cpu().numpy())
        vectors=np.concatenate(batches)[np.argsort(order)]
        if not np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-5):
            raise ValueError("Проверьте нормировку векторов")
        print(model,key,lang,vectors.shape,flush=True)
        return vectors
    matrices={}
    for key,table in sets.items():
        vec={l:one(texts,key,l) for l,texts in table.items()}
        for s,t in PAIRS[key]:
            matrices[f"{key}_{s}_{t}"]=vec[s]@vec[t].T
    return matrices,diagnostics

def generate(folder,raw_dir=None,tt_dir=None,models=None,batch_size=48,with_controls=True):
    import torch, transformers, pandas as pd
    folder=Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    sets={}
    if raw_dir:
        df=reconstruct(raw_dir)
        sets['novel']={k:df[k].tolist() for k in LANGS}
    if with_controls:
        for k in ["kor","rus"]:sets[k]=parallel(k,tt_dir)
    if not sets:raise ValueError("Не указан корпус")
    models=list(models or MODELS)
    for model in models:
        matrices,diag=encode_one(model,sets,batch_size)
        for key in sets:
            subset={k:v for k,v in matrices.items() if k.startswith(key+"_")}
            np.savez_compressed(folder/f"{key}_{model}.npz",**subset)
            pd.DataFrame([r for r in diag if r['corpus']==key]).to_csv(folder/f"{key}_{model}.csv",index=False)
        del matrices
        gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    settings=dict(python=platform.python_version(),torch=torch.__version__,transformers=transformers.__version__,
                  numpy=np.__version__,pandas=pd.__version__,device="cuda" if torch.cuda.is_available() else "cpu",
                  batch_size=batch_size,seed=SEED,limit=LIMIT,models=MODELS,
                  alignment_sha256=hashlib.sha256((ROOT/"data/alignment.csv").read_bytes()).hexdigest() if raw_dir else None)
    (folder/"run.json").write_text(json.dumps(settings,indent=2),encoding="utf-8")
