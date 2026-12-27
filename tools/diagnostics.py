"""Paired comparisons and inverse budget diagnostics. Absolutely no parameter updates."""
import json, math, sys, statistics as st
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from parallel_planner import replay
from parallel_planner.config import normalize
from parallel_planner.search import prepare
from parallel_planner.cost import describe
DIR=ROOT/"reports/audit"

def read(p):
    return json.loads(p.read_bytes())
def pct(a):
    return f"{a:.1%}"
def med(a):
    return st.median(a)
def p90(a):
    return sorted(a)[math.ceil(.9*len(a))-1]
def write(p,obj):
    p.write_bytes((json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())

def diagnose():
    base,current=(read(DIR/(name+".json"))["nanotron"] for name in ("v01","validation"))
    assert base["cache_sha256"]==current["cache_sha256"]
    hist={row["id"]:row for row in base["rows"]}
    scenarios={name:read(DIR/(name+".json")) for name in ("device","no_checks","blocking","even","analytic")}
    points=[]
    for x in current["rows"]:
        key=x["id"]
        old=hist[key]
        assert old["observed"]==x["observed"] and old["group"]==x["group"]
        if x["observed"] is None or x.get("modeled_tps") is None: continue
        assert old["predicted"] and all(m[key]["tps"] for m in scenarios.values())
        ratios=dict(old=old["predicted"],new=x["modeled_tps"],**{k:v[key]["tps"] for k,v in scenarios.items()})
        points.append(dict(id=key,tp=x["strategy"]["tp"],mb=x["strategy"]["mbs"],pp=x["strategy"]["pp"],
            observed=x["observed"],admitted=x["feasible"],ratio={k:v/x["observed"] for k,v in ratios.items()}))
    modes=list(points[0]["ratio"])
    def group(rows):
        def stats(m):
            r=[x["ratio"][m] for x in rows]
            ape=[abs(a-1) for a in r]
            return dict(ape=med(ape),p90=p90(ape),ratio=med(r),step=med(abs(1/a-1) for a in r),within=sum(v<=.1 for v in ape))
        return dict(n=len(rows),improved=sum(abs(x["ratio"]["old"]-1)>abs(x["ratio"]["new"]-1) for x in rows),
                    **{m:stats(m) for m in modes})
    tps=sorted(set(x["tp"] for x in points))
    def sub(tp,mb=None): return [x for x in points if x["tp"]==tp and (mb is None or x["mb"]==mb)]
    bytp={tp:group(sub(tp)) for tp in tps}
    cells={tp:{mb:group(sub(tp,mb)) for mb in sorted(set(x["mb"] for x in sub(tp)))} for tp in tps}
    summary=group(points)
    print("fixed",summary["n"],"better",summary["improved"],"original / revised",summary['old'],summary['new'])
    for tp,y in list(bytp.items())+[(0,summary)]:
        print(tp,y["n"],*[pct(y[k]["ape"]) for k in modes],round(y["old"]["ratio"],2),round(y["new"]["ratio"],2))
    print("MB", [(a,b,cells[a][b]["n"],*[round(cells[a][b][k]["ratio"],2) for k in modes]) for a,b in [(8,1),(8,16),(16,16),(4,1)]])
    oom=[]
    for key,fn in [("v0.1",lambda r:hist[r["id"]]["feasible"]),("early",lambda r:r["optimistic_gb"]<=80),("nominal",lambda r:r["nominal_fits"]),("concurrent",lambda r:r["feasible"])]:
        misses=[];rejects=[];tp=tn=0
        for r in current["rows"]:
            if r.get("modeled_tps") is None:continue
            if r["observed"] is None:
                if fn(r):misses.append(r["id"])
                else:tp+=1
            elif not fn(r):rejects.append(r["id"])
            else:tn+=1
        oom.append(dict(policy=key,tp=tp,tn=tn,fn=misses,fp=rejects))
        print(key,tp,tn,len(misses),len(rejects))
    print("long tail",sorted([(round(x["ratio"]["new"],1),x["id"]) for x in points],reverse=True)[:5])
    h=read(ROOT/"reports/holdout/scores.json")
    inputs=read(ROOT/"tools/holdout/inputs.json")
    ep=[]
    for row,item in zip(h["rows"],inputs):
        if row["series"]!="bridge": continue
        assert row["id"]==item["id"]
        c=normalize(item["config"]);s=prepare(c)
        r=replay(item["config"],False)
        assert math.isclose(r["tps_gpu"],row["predicted"],rel_tol=1e-12)
        # Aggregate one PP rank's average per-step EP payload. No reverse-fitting of the engine.
        layers=describe(c,s)
        traffic=sum(2*x["ep_bytes"] for x in layers)*s["microbatches"]/s["pp"]
        residual=row["observed_step_s"]-row["predicted_step_s"]
        throughput=c["hardware"]["nvlink_gbps"]*1e9*c["hardware"]["bw_efficiency"]
        bw=traffic/(traffic/throughput+residual)
        mu=s["mbs"]*c["training"]["seq"]*c["model"]["topk"]/s["tp"]
        tail=math.log(s["ep"]/.05)
        # Union-Bernstein bound only under independent uniform expert assignment.
        extra=tail/3+math.sqrt((tail/3)**2+2*mu*tail)
        out=dict(id=row["id"],measured_s=row["observed_step_s"],prediction_s=r["time"],unexplained_s=residual,
                 average_rank_ep_gb=traffic/1e9,ep_only_gbps=bw/1e9,skew_bound=1+extra/mu)
        ep.append(out)
        print(row["id"],round(residual,3),round(traffic/1e9,2),round(bw/1e9,1),round(extra/mu,3))
    write(DIR/"paired.json",dict(summary=summary,by_tp=bytp,cells=cells,oom=oom,points=points,ep=ep))
if __name__=="__main__": diagnose()
