"""Capture token timing, IDs, cache counters and disk growth for one real request."""
import argparse, hashlib, json, math, re, time
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.error import HTTPError

p=argparse.ArgumentParser()
p.add_argument("--url", default="http://127.0.0.1:8000")
p.add_argument("--storage", type=Path, required=True)
p.add_argument("--input-dir", type=Path, required=True)
p.add_argument("--output-dir", type=Path, required=True)
p.add_argument("case")
p.add_argument("label")
p.add_argument("--max-new",type=int,default=24)
args=p.parse_args()
origin=args.url.rstrip("/")
trial=args.output_dir
trial.mkdir(exist_ok=True,parents=True)
source=json.loads((args.input_dir/(args.case+".json")).read_text())
metric_filter=re.compile(r"prefix_cache|kv_offload|offload|cache_usage")
def metrics():
    with urlopen(origin+"/metrics",timeout=15) as response:
        return {k:float(v) for line in response.read().decode().splitlines()
                if not line.startswith("#") and metric_filter.search(line) and "{" in line
                for k,v in [line.rsplit(" ",1)] if math.isfinite(float(v))}
def storage():
    files=[p.stat().st_size for p in args.storage.rglob("*.bin")]
    return {"files":len(files),"bytes":sum(files)}
before=metrics()
data={"model":"nemotron","prompt":source["tokens"],"max_tokens":args.max_new,"temperature":0,
      "stream":True,"return_token_ids":True,"stream_options":{"include_usage":True}}
request=Request(origin+"/v1/completions",data=json.dumps(data).encode(),headers={"Content-Type":"application/json"})
result={"label":args.label,"case":args.case,"prompt_tokens":len(source["tokens"]),"expected":source["expected_answer"],
        "storage_before":storage(),"output_ids":[],"text":"","usage":None}
t=time.monotonic()
try:
    with urlopen(request,timeout=1800) as response:
        result["status"]=response.status
        for line in response:
            if not line.startswith(b"data: "): continue
            raw=line[6:].strip()
            if raw==b"[DONE]": break
            chunk=json.loads(raw)
            if chunk.get("usage"): result["usage"]=chunk["usage"]
            for c in chunk.get("choices") or []:
                if c.get("token_ids") or c.get("text"):
                    if "ttft_sec" not in result: result["ttft_sec"]=time.monotonic()-t
                    result["output_ids"].extend(c.get("token_ids") or [])
                    result["text"]+=c.get("text") or ""
except HTTPError as exc:
    result.update(status=exc.code,error=exc.read(4000).decode())
except Exception as exc:
    result.update(error=repr(exc))
result["elapsed"]=time.monotonic()-t
after=metrics()
result["counter_changes"]={k:v-before.get(k,0) for k,v in after.items() if before.get(k,0)!=v}
result["storage_after"]=storage()
out=trial/(args.label+".json")
out.write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps({k:v for k,v in result.items() if k not in ["counter_changes","output_ids"]},ensure_ascii=False),flush=True)
