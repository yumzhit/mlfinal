"""Reproduce the scores from numeric cosine matrices. No downloads or text required."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from corpus import ROOT, index_table
from encode import MODELS, PAIRS, SEED

def rank_answers(sim,seed=SEED):
    """Rows are queries. The gold column is the aligned ID, on the diagonal."""
    if sim.ndim!=2 or sim.shape[0]!=sim.shape[1] or not np.isfinite(sim).all():
        raise ValueError("Ожидается квадратная матрица без пропусков.")
    # Rank without sorting all columns. Shuffle candidates to break ties fairly.
    order=np.random.default_rng(seed).permutation(len(sim))
    gold=sim.diagonal()
    best=order[sim[:,order].argmax(axis=1)]
    priority=np.argsort(order)
    tied=(sim==gold[:,None]) & (priority[None,:]<priority[:,None])
    rank=1+(sim>gold[:,None]).sum(1)+tied.sum(1)
    if not np.array_equal(rank==1,best==np.arange(len(sim))):
        raise AssertionError("Несовпадение рангов и первых ответов")
    return rank,best

def summary(ranks):
    r=np.asarray(ranks)
    if len(r)==0 or r.min()<1:
        raise ValueError("Нет корректных рангов")
    return {"n":len(r),"hits":int((r==1).sum()),"P1":(r==1).mean(),
            "R5":(r<=5).mean(),"R10":(r<=10).mean(),"MRR":np.mean(1/r)}

def subset_hits(sim,subsets):
    # The same subset of indices selects both queries and available translations.
    shuffle=np.random.default_rng(SEED).permutation(subsets.shape[1])
    for ids in subsets:
        pool=ids[shuffle]
        best=pool[sim[np.ix_(ids,pool)].argmax(axis=1)]
        yield int((best==ids).sum())

def check_matrices(folder):
    folder=Path(folder)
    cfg=json.loads((folder/"run.json").read_text())
    if cfg["alignment_sha256"]!=hashlib.sha256((ROOT/"data/alignment.csv").read_bytes()).hexdigest():
        raise ValueError("Разметка не соответствует запуску")
    if (folder/"checksums.json").is_file():
        for name,expected in json.loads((folder/"checksums.json").read_text()).items():
            if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=expected:
                raise ValueError(f"Контрольная сумма не совпала: {name}")

def review_table(a):
    """Post-hoc reading of the flagged texts, separate from the frozen index."""
    audit=pd.read_csv(ROOT/"data/review_52.csv",keep_default_na=False)
    if (audit.id.tolist()!=a.loc[a.review==1,"id"].tolist()
        or not audit.id.is_unique or not audit.notes.str.strip().ne("").all()
        or not audit.decision.isin(["detail","context","uncertain"]).all()):
        raise ValueError("Журнал повторной сверки не совпадает с разметкой")
    return audit

def evaluate(folder,repeats=100):
    folder=Path(folder)
    check_matrices(folder)
    a=index_table()
    size=len(a)
    audit=review_table(a)
    doubtful=a.id.isin(audit.loc[audit.decision=="uncertain","id"]).to_numpy()
    sensitivity=[]
    rng=np.random.default_rng(SEED)
    subsets=np.array([np.sort(rng.choice(1000,size,replace=False)) for _ in range(repeats)])
    metrics,book,controls,runs,by_group,diagnostics=[],[],[],[],[],[]
    for name in MODELS:
        for key,pairs in PAIRS.items():
            diagnostics.append(pd.read_csv(folder/f"{key}_{name}.csv"))
            base="novel" if key=="novel" else "Tatoeba"
            ids=a.id.to_numpy() if key=="novel" else np.arange(1,1001)
            with np.load(folder/f"{key}_{name}.npz",allow_pickle=False) as archive:
                for s,t in pairs:
                    raw=archive[f"{key}_{s}_{t}"]
                    if raw.shape!=(len(ids),len(ids)) or np.abs(raw).max()>1.0001:
                        raise ValueError("Неверная размерность или диапазон косинусов")
                    for src,tgt,sim in [(s,t,raw),(t,s,raw.T)]:
                        info={"model":name,"direction":src+"→"+tgt}
                        ranks,best=rank_answers(sim)
                        metrics.append({**info,"corpus":base,**summary(ranks)})
                        result=pd.DataFrame({**info,"query_id":ids,"predicted_id":ids[best],
                            "rank":ranks,"gold_cosine":sim.diagonal(),"top_cosine":sim.max(axis=1)})
                        if key!="novel":
                            controls.append(result)
                            for run,h in enumerate(subset_hits(sim,subsets),1):
                                runs.append({**info,"run":run,"hits":h,"n":size,"P1":h/size})
                            continue
                        result["part"]=a.part
                        result["review"]=a.review
                        result["segments"]=a[src+"_n"].astype(str)+":"+a[tgt+"_n"].astype(str)
                        book.append(result)
                        # Re-rank the square submatrix. Both queries and targets change.
                        keep=np.flatnonzero(~doubtful)
                        revised,_=rank_answers(sim[np.ix_(keep,keep)])
                        sensitivity.append({**info,"candidates":len(keep),**summary(revised),
                                            "P1_original":(ranks==1).mean(),
                                            "change_pp":100*((revised==1).mean()-(ranks==1).mean())})
                        # Groups filter queries only. Every search still has all 300 candidates.
                        for feature in ["part","review","segments"]:
                            for group,df in result.groupby(feature):
                                by_group.append({**info,"variable":feature,"value":str(group),
                                                 "candidates":size,**summary(df["rank"])})
                        stable=result.loc[(a.ko_n==1)&(a.en_n==1)&(a.ru_n==1)]
                        by_group.append({**info,"variable":"all_three","value":"1:1:1",
                                         "candidates":size,**summary(stable["rank"])})
    m=pd.DataFrame(metrics)
    repeats_df=pd.DataFrame(runs)
    keys=["model","direction"]
    scores=m[m.corpus=="novel"][keys+["P1"]].rename(columns={"P1":"novel_300"})
    full=m[m.corpus=="Tatoeba"][keys+["P1"]].rename(columns={"P1":"Tatoeba_1000"})
    sub=repeats_df.groupby(keys,sort=False).P1.agg(["mean","min","max"]).reset_index()
    cmp=full.merge(sub,on=keys,validate="1:1").merge(scores,on=keys,validate="1:1")
    cmp=cmp.rename(columns={"mean":"Tatoeba_300_mean","min":"min_300","max":"max_300"})
    cmp["gap_pp"]=100*(cmp.Tatoeba_300_mean-cmp.novel_300)
    pred=pd.concat(book,ignore_index=True)
    ref=pd.concat(controls,ignore_index=True)
    if len(pred)!=5400 or len(ref)!=12000 or len(repeats_df)!=12*repeats:
        raise AssertionError("Проверьте число ответов")
    return {"metrics":m,"comparison":cmp,"novel_ranks":pred,
            "errors":pred[pred["rank"]>1].copy(),"tatoeba_ranks":ref,
            "subsets":repeats_df,"groups":pd.DataFrame(by_group),
            "sensitivity":pd.DataFrame(sensitivity),
            "token_lengths":pd.concat(diagnostics,ignore_index=True)}

def table(metrics,corpus="novel"):
    frame=metrics[metrics.corpus==corpus]
    tab=frame.pivot(index="direction",columns="model",values="P1")
    return (tab[list(MODELS)]*100).round(2)

def figures(out):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    colors=["#174565","#008574","#B4502D"]
    m=out["metrics"]
    mat=table(m).loc[["ko→en","en→ko","ko→ru","ru→ko","ru→en","en→ru"]]
    fig,ax=plt.subplots(figsize=(11,5.5))
    x=np.arange(len(mat))
    for j,model in enumerate(MODELS):
        bars=ax.bar(x+(j-1)*.26,mat[model],.245,color=colors[j],label=model)
        ax.bar_label(bars,labels=[("%.1f"%v).replace(".",",") for v in mat[model]],padding=3,fontsize=9)
    ax.set_xticks(x,mat.index,fontsize=11)
    ax.set_ylim(0,110)
    ax.set_yticks(range(0,101,20))
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.set_ylabel("Доля верных первых ответов")
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#dce4e7")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=5)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.15),ncol=3,frameon=False)
    fig.suptitle("Поиск переводов в «Вегетарианке»   ·   300 кандидатов",size=15,weight="bold")
    fig.tight_layout(rect=(0,0,1,.97))
    compare=out["comparison"]
    fig2,axes=plt.subplots(1,2,figsize=(11,4.2),sharex=True)
    for ax2,(pair,heading) in zip(axes,[("ko→en","Корейский → английский"),("ru→en","Русский → английский")]):
        frame=compare[compare.direction==pair].set_index("model").loc[list(MODELS)]
        for y,(_,row) in enumerate(frame.iterrows()):
            va,vb=row.novel_300*100,row.Tatoeba_300_mean*100
            ax2.plot([va,vb],[y,y],color="#98A8B1",lw=2,zorder=1)
            for k,(v,label,marker) in enumerate([(va,"Роман","o"),(vb,"Tatoeba, среднее за 100 выборок","s")]):
                ax2.scatter(v,y,s=70,color=colors[k],marker=marker,zorder=3,label=label if y==0 else None)
                ax2.annotate(("%.2f"%v).replace(".",",")+"%",(v,y),xytext=(0,10 if k else -18),
                             textcoords="offset points",ha="center",color=colors[k],weight="bold",fontsize=9)
        ax2.set_yticks(range(3),list(MODELS))
        ax2.set_ylim(2.55,-.55)
        ax2.set_title(heading,pad=10)
        ax2.grid(axis="x",color="#e2e8eb")
        ax2.spines[:].set_visible(False)
        ax2.tick_params(length=0,pad=6)
        ax2.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    low=100*compare[["novel_300","Tatoeba_300_mean"]].min().min()
    axes[0].set_xlim(max(0,low-6),105)
    axes[0].set_xticks([x for x in range(0,101,5) if x>=max(0,low-6)])
    fig2.suptitle("P@1 при одинаковом числе кандидатов   ·   300",size=15,weight="bold")
    fig2.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False)
    fig2.tight_layout(rect=(0,.08,1,.96))
    return {"novel":fig,"comparison":fig2}

def save_results(out,path):
    import matplotlib.pyplot as plt
    path=Path(path)
    path.mkdir(exist_ok=True,parents=True)
    for name,frame in out.items():
        frame.to_csv(path/(name+".csv"),encoding="utf-8-sig",index=False,float_format="%.9f")
    for name,fig in figures(out).items():
        fig.savefig(path/(name+".png"),dpi=160,bbox_inches="tight")
        plt.close(fig)
