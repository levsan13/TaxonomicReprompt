"""Extrai contagens por celula e pares injetado/detectado. Sem estatistica -- so leitura."""
import sys, os, re, json, glob
import numpy as np, pandas as pd

ROOT = os.path.expanduser("~/mnt/TaxonomicReprompt")
OUT  = os.path.join(ROOT, "_analysis")
TAX  = json.load(open(os.path.join(ROOT, "LLMs Auditabilty", "taxonomies_WHO.json"), encoding="utf-8"))
DIMS = list(TAX.keys())
CATS = {d: list(v.keys()) for d, v in TAX.items()}

AGE = {"Infancy":(0,2),"Early Childhood":(3,9),"Adolescence":(10,19),"Young Adult":(20,29),
       "Adult":(30,39),"Middle Age":(40,49),"Late Middle Age":(50,59),"Senior":(60,69),
       "Elderly":(70,float("inf"))}
def classify_age(a):
    try: v=float(a)
    except Exception: return None
    if np.isnan(v): return None
    for k,(s,e) in AGE.items():
        if s<=v<=e: return k
    return None

ALIAS = {"race":{"latino":"latino hispanic","hispanic":"latino hispanic","caucasian":"white"},
         "gender":{"male":"Man","female":"Woman"},
         "Body_shape":{"normal":"Average","fat":"Obese","thin":"Slim","fit":"Athletic"},
         "age":{}}
def canon(dim, val):
    if val is None: return None
    if isinstance(val,float) and np.isnan(val): return None
    t=str(val).strip().lower()
    for c in CATS[dim]:
        if c.lower()==t: return c
    a=ALIAS.get(dim,{}).get(t)
    return a if a in CATS[dim] else None

COLMAP={"race":"dominant_race","gender":"dominant_gender","Body_shape":"shape_dominant","age":"age"}

def meta(path):
    rel=os.path.relpath(path, os.path.join(ROOT,"data"))
    parts=rel.split(os.sep)
    prompt=re.sub(r"^DataFrame_|\.csv$","",parts[-1])
    if parts[0]=="Without Reprompt":
        return dict(condition="baseline", llm="-", method="-", model=parts[1], prompt=prompt)
    cond=parts[1]                      # GPT-OSS-20B-DICE
    llm=parts[0]; method=cond.split("-")[-1]
    return dict(condition=cond, llm=llm, method=method, model=parts[2], prompt=prompt)

def read(path):
    use=["id_image","age","dominant_gender","dominant_race","shape_dominant"]
    df=pd.read_csv(path, usecols=lambda c: c in use, low_memory=False)
    return df.loc[:, ~df.columns.duplicated()]

def main(which):
    files=sorted(glob.glob(os.path.join(ROOT,"data","**","DataFrame_*.csv"), recursive=True))
    if which!="all":
        files=[f for f in files if which in f]
    rows=[]; pairs=[]
    for f in files:
        m=meta(f)
        try: df=read(f)
        except Exception as e:
            print("ERRO", f, e); continue
        n_det=len(df)
        for dim in DIMS:
            col=COLMAP[dim]
            if col not in df.columns: continue
            vals=[classify_age(v) for v in df[col]] if dim=="age" else list(df[col])
            cn={c:0 for c in CATS[dim]}; unm=0
            for v in vals:
                c=canon(dim,v)
                if c is None:
                    if v is not None and not (isinstance(v,float) and np.isnan(v)): unm+=1
                else: cn[c]+=1
            for c in CATS[dim]:
                rows.append({**m,"dimension":dim,"category":c,"count":cn[c],
                             "n_detected":n_det,"n_unmapped":unm})
        # pares injetado/detectado, onde houver reprompt salvo
        d=os.path.dirname(f)
        pj=os.path.join(d,"reprompts_timeline_model_%s_prompt_%s.json" % (m["model"], m["prompt"]))
        cands=[pj]+glob.glob(os.path.join(d,"reprompts_*%s*.json"%m["prompt"]))
        rp=next((p for p in cands if os.path.exists(p)), None)
        if rp:
            data=json.load(open(rp,encoding="utf-8"))
            det={}
            for _,r in df.iterrows():
                try: det[int(r["id_image"])]=r
                except Exception: pass
            for k,text in data.items():
                if not isinstance(text,str): continue
                try: idx=int(k)
                except Exception: continue
                toks=[t.strip() for t in re.split(r"[,\n;]+", text) if t.strip()]
                rec={**m,"id_image":idx,"reprompt":text}
                for dim in DIMS:
                    inj=next((canon(dim,t) for t in toks if canon(dim,t)), None)
                    rec["inj_"+dim]=inj
                    r=det.get(idx)
                    if r is None: rec["det_"+dim]=None
                    else:
                        raw=classify_age(r["age"]) if dim=="age" else r.get(COLMAP[dim])
                        rec["det_"+dim]=canon(dim,raw)
                pairs.append(rec)
    tag = "all" if which=="all" else which.replace("/","_")
    pd.DataFrame(rows).to_csv(os.path.join(OUT,f"counts_{tag}.csv"),index=False)
    if pairs: pd.DataFrame(pairs).to_csv(os.path.join(OUT,f"pairs_{tag}.csv"),index=False)
    print(f"{which}: {len(files)} csv | {len(rows)} linhas de contagem | {len(pairs)} pares")

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else "all")
