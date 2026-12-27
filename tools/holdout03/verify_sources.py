"""Optional post-score source audit. Fetches evidence into memory, never changes a frozen input."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import html
import io
import json
import re
from urllib.request import urlopen

from score import BASE, INPUT, LABELS, sha, verified


def need(value, name):
    if not value:
        raise ValueError("Source verification failed: " + str(name))


def fetch(record):
    url, digest = record
    for _ in range(3):
        try:
            with urlopen(url, timeout=60) as stream:
                data = stream.read()
            break
        except OSError:
            if _ == 2:
                raise
    need(sha(data) == digest, "source file changed: " + url)
    return data


def elements(data):
    for tag, body in re.findall(r"<(h[123456]|tr|p)\b[^>]*>(.*?)</\1>", data.decode(), re.S):
        yield tag, " ".join(html.unescape(re.sub("<.*?>", " ", body)).split())


def direct(data, cases, observations):
    checked = set()
    for gpu in ["B300", "B200"]:
        raw = data[f"benchmarks/mixtral_8x7b_8x{gpu}.csv"]
        for row in csv.DictReader(io.StringIO(raw.decode())):
            precision = {"fp8": "fp8_mx", "bf16": "bf16"}[row["precision"]]
            key = f"bio{gpu[1:]}-{precision}-ep{row['ep']}"
            c = cases[key]["config"]
            t, s = c["training"], c["strategy"]
            need(c["hardware"]["gpu"] == gpu and c["hardware"]["gpus"] == 8, key)
            need(8 == int(row["dp"]) * int(row["ep"]) and int(row["ep"]) == s["ep"], key)
            need(int(row["dp"]) == s.get("dense_shard_size", 1), key)
            need(t["seq"] * s["mbs"] == int(row.get("token_mb", 4096)), key)
            need(t["global_batch"] == 8 * s["mbs"] and t["precision"] == precision, key)
            need(row["rc"] == "0" and row["n_steady"] == "3", key)
            need({k: float(row[k]) for k in ("tokens_per_s_per_gpu", "step_time_s", "mem_gb")}
                 == observations[key], key)
            need(key not in checked, key)
            checked.add(key)
    gpu = None
    for tag, line in elements(data["nemo"]):
        if line.startswith("System: DGX-"):
            gpu = line.split("-")[-1]
        if tag != "tr" or not line.startswith("Mixtral-"):
            continue
        fields = line.split()
        key_model = {"Mixtral-8x7B":"m7", "Mixtral-8x22B":"m22"}[fields[0]]
        for precision, idx in (("fp8",12), ("fp8_mx",13)):
            if idx == 13 and not fields[idx].startswith("("):
                continue
            key = f"nemo-{gpu}-{key_model}-{precision}"
            c = cases[key]["config"]
            h, t, s = c["hardware"], c["training"], c["strategy"]
            need([h["gpus"],t["global_batch"],s["mbs"],t["seq"],0,s["tp"],s["pp"],s["cp"],
                  s["vp"],s["ep"],cases[key]["reported_ga"]] == list(map(int, fields[1:12])), key)
            need(h["gpu"] == gpu and t["precision"] == precision, key)
            need(int(fields[idx].strip("()")) == observations[key]["tokens_per_s_per_gpu"], key)
            need(key not in checked, key)
            checked.add(key)
    release, model = "", ""
    for tag, line in elements(data["bridge"]):
        if tag == "h2":
            release = line.split()[0]
        if tag == "h4":
            model = line
        if release == "26.06" and "Kimi_K2" in model and line.startswith("DGX-GB300 "):
            key = "bridge-GB300-k2-fp8_mx"
            c = cases[key]["config"]
            h, t, s = c["hardware"], c["training"], c["strategy"]
            need(line.split()[:12] == list(map(str, ["DGX-"+h["gpu"],h["gpus"],"MXFP8",
                 t["global_batch"],s["mbs"],t["seq"],s["tp"],s["pp"],s["cp"],s["vp"],s["ep"],
                 observations[key]["tokens_per_s_per_gpu"]])), key)
            need(key not in checked, key)
            checked.add(key)
    need(checked == {k for k, v in cases.items() if v["series"] != "eos"}, "direct coverage")
    print("27 throughput rows and all available step times checked")


def eos(pdf, cases, observations):
    try:
        from pypdf import PdfReader
    except ImportError as err:
        raise ImportError("Install pypdf for the optional paper audit") from err
    p = PdfReader(io.BytesIO(pdf))
    page = "\n".join(p.pages[i].extract_text() for i in (17, 18)).replace(",", ".")
    table3, table4 = page.split("Table 3:")[1].split("Table 4:")
    models = {"Mixtral-8x22B":"m22","Qwen2-57B-A14B":"q2","Mixtral-8x22B-G8T8":"g8"}
    methods = {"FSDP":"fsdp","FSDP + EP":"fsdp_ep","TP + EP + DP":"tp_ep",
               "MCore":"mcore","MCore w/ Folding":"fold"}
    checked, shards = set(), {}
    for table, lines in [(3,table3),(4,table4)]:
        for line in lines.splitlines():
            line = " ".join(line.split())
            if line.startswith("Llama3"):
                break
            if line.replace(" ","-") in models:
                model = models[line.replace(" ","-")]
            if line in methods:
                meth = methods[line]
            if not line.endswith("%"):
                continue
            if table == 3:
                method, raw = re.split(r" (?=\d)", line, 1)
                meth = methods[method]
                values = raw.split()
                n, cp, tp, *rest = map(int, values[:-1])
                value = values[-1][:-1]
                ep, pp, etp = (rest+[1,1,tp])[0], (rest+[1,1])[1], rest[2] if len(rest)==3 else tp
                shards[model,meth] = (cp,tp,ep,pp,etp)
            else:
                n, value = line[:-1].split()
            key = f"eos-t{table}-{model}-n{n}-{meth}"
            c = cases[key]["config"]
            s = c["strategy"]
            need(tuple(s[k] for k in ("cp","tp","ep","pp","etp")) == shards[model,meth], key)
            need(c["training"]["global_batch"] == (256 if table==3 else 1024), key)
            need(c["hardware"]["gpus"] == int(n), key)
            need(float(value) == observations[key]["mfu_pct"], key)
            need(key not in checked, key)
            checked.add(key)
    need(checked == {k for k in cases if k.startswith("eos-")}, "Eos coverage")
    print("67 Eos mappings and MFU labels checked")


def audit():
    inputs = verified(BASE / "inputs.json", INPUT)
    cases = {c["id"]:c for c in inputs}
    observations = verified(BASE / "sealed/observations.json", LABELS)
    source = json.loads((BASE / "sources.json").read_bytes())
    root = ("https://raw.githubusercontent.com/NVIDIA-BioNeMo/bionemo-recipes/"
            "76c5c68bd73ca4cd2eae973c0bd6ad24b8cc8db7/recipes/mixtral_native_te/")
    records = {**source["sources"], **{p:(root+p,h) for p,h in source["bio"].items()}}
    with ThreadPoolExecutor(5) as pool:
        data = dict(zip(records, pool.map(fetch, records.values())))
    direct(data, cases, observations)
    eos(data["eos"], cases, observations)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", required=True, help="Path to the already scored scores.json")
    args = p.parse_args()
    with open(args.scores, encoding="utf-8") as f:
        report = json.load(f)
    need(report["inputs_sha256"] == INPUT and report["labels_sha256"] == LABELS, "score manifest")
    audit()
