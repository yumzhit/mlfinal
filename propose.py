"""Generate draft alignment candidates by position, punctuation and length.
These suggestions are not an evaluation set. See data/alignment.csv for the curated set.
"""
from corpus import segment, fragment, LANGS
from math import log
import argparse
from corpus import ROOT, index_table, digest
import pandas as pd

def align(a,b):
    # Monotone dynamic programming, no embeddings or learned scores.
    n,m=len(a),len(b)
    def lens(seq):
        r=[0]
        for x in seq:
            r.append(r[-1]+len(x['text'])+1)
        return r
    la,lb=lens(a),lens(b)
    scale=la[-1]/lb[-1]
    d={(0,0):0}
    prev={}
    for i in range(n+1):
        for j in range(max(0,round(i*m/n)-90), min(m,round(i*m/n)+90)+1):
            if (i,j) not in d: continue
            for u,v,penalty in [(1,1,0),(2,1,1.9),(1,2,1.9),(1,0,4),(0,1,4),(3,1,3.8),(1,3,3.8)]:
                x,y=i+u,j+v
                if x>n or y>m: continue
                ca,cb=la[x]-la[i],(lb[y]-lb[j])*scale
                if u*v:
                    cost=4.8*log((ca+5)/(cb+5))**2
                    cost+=0.95*(a[i]['first']!=b[j]['first'])+0.95*(a[x-1]['last']!=b[y-1]['last'])
                    cost+=1.6*(('?' in a[x-1]['text'])!=('?' in b[y-1]['text']))
                else:
                    cost=.035*(ca+cb)
                s=d[i,j]+cost+penalty
                if s<d.get((x,y),float('inf')):
                    d[x,y],prev[x,y]=s,(i,j)
    # Match shared boundaries between Korean and each translation.
    bounds={}
    i,j=n,m
    while i or j:
        bounds.setdefault(i,[]).append(j)
        i,j=prev[i,j]
    bounds.setdefault(0,[]).append(0)
    return bounds

def propose(raw):
    seg,_=segment(raw,check=False)
    rows=[]
    for part in [1,2,3]:
        ko=seg['ko',part]
        en,ru=[align(ko,seg[l,part]) for l in ['en','ru']]
        points=sorted(set(en)&set(ru))
        for i,j in zip(points,points[1:]):
            row={'part':part}
            for lang,x,y in [('ko',i,j),('en',max(en[i]),min(en[j])),('ru',max(ru[i]),min(ru[j]))]:
                if not 1<=y-x<=3: break
                row[lang+'_start']=x+1
                row[lang+'_n']=y-x
                row[lang]=fragment(seg,lang,part,x+1,y-x)
            else: rows.append(row)
    return pd.DataFrame(rows)

def check_selection(draft):
    # Recreate the set submitted for qualitative review, and replay frozen decisions.
    decisions=pd.read_csv(ROOT/"data/decisions.csv",keep_default_na=False)
    df=draft.copy()
    for lang in LANGS:
        df=df[df[lang].str.len().between(9 if lang=="ko" else 12,72 if lang=="ko" else 153)
              & ~df[lang].duplicated(False)]
    df=df[(df[["ko_n","ru_n","en_n"]]<=2).all(axis=1)]
    df=df[~df.en.str.contains(r"…|[a-z]I[A-Za-z]|\[[0-9]") & ~df.ru.str.contains(r"…|\[[0-9]") & ~df.ko.str.contains("…")]
    queue=[]
    for part,extra in [(1,0),(2,10),(3,11)]:
        sub=df[df.part==part]
        same=(sub[["ko_n","ru_n","en_n"]]==1).all(axis=1)
        singles=sub[same].sample(frac=1,random_state=42).index.tolist()
        other=sub[~same].sample(frac=1,random_state=42).index.tolist()
        queue.extend(sorted(singles[:99]+other[:31]))
        queue.extend(sorted(singles[99:149]+other[31:47])[:extra])
    assert decisions.candidate.tolist()==[i+1 for i in queue]
    a=index_table().set_index("id")
    keep=decisions[decisions.decision=="keep"]
    assert sorted(keep.id)==sorted(a.index)
    for row in keep.itertuples():
        r=draft.iloc[row.candidate-1]
        ref=a.loc[row.id]
        assert int(row.review)==ref.review and r.part==ref.part
        for lang in LANGS:
            assert digest(r[lang])==ref[lang+"_sha256"]
            for field in ["_start","_n"]:
                assert ref[lang+field]==r[lang+field]
    print(f"Кандидаты: {len(draft)}. Просмотрено: {len(queue)}. Отобрано: {len(a)}.")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--raw",required=True)
    p.add_argument("--out",help="Путь для локального CSV со всеми кандидатами")
    args=p.parse_args()
    draft=propose(args.raw)
    check_selection(draft)
    if args.out: draft.to_csv(args.out,index=False,encoding="utf-8-sig")
