"""Run physics sensitivities without fitting any end-to-end times."""
import os, json, sys, argparse
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from parallel_planner import validation as v
from parallel_planner import replay

def run(case,method):
    cfg=v._config(case)
    h=cfg["hardware"]
    if method=="no_checks":
        h.update(collective_check_us=0,dp_check_us=0)
    elif method=="device":
        h.update(collective_check_us=0,dp_check_us=0,host_forward_us=0,host_backward_us=0)
    elif method=="blocking":
        h.update(issue_mode="serialized")
    elif method=="even":
        p=case["pp"]
        cfg["strategy"]["lengths"]=[(i+1)*case["layers"]//p-i*case["layers"]//p for i in range(p)]
    elif method=="analytic":
        h.update(use_curves=False)
    else: raise ValueError(method)
    try:
        result=replay(cfg,False)
        return dict(tps=result["tps_gpu"],ok=result["feasible"],violation=result["bound_violation"])
    except ValueError as e:
        return dict(tps=None,ok=None,reason=str(e))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["no_checks","device","blocking","even","analytic"])
    a=p.parse_args()
    cases=json.loads(Path(os.environ.get("PARALLEL_PLANNER_VALIDATION_CACHE", v.WORK/"nanotron_full.json")).read_bytes())
    out={r["id"]:run(r,a.mode) for r in cases["rows"]}
    (root/"reports/audit"/(a.mode+".json")).write_bytes(json.dumps(out,indent=1,allow_nan=False).encode())
