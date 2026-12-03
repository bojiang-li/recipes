"""Inspect a chosen token and its competing logits under controlled cache paths."""
import collections
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from urllib.request import Request, urlopen

trial,case,state=sys.argv[1:]
root=Path("/job")
origin="http://127.0.0.1:8120"
out=root/trial/f"quality-{case}-{state}.json"
if out.exists(): raise FileExistsError(out)
src=json.loads((root/"inputs"/f"{case}.json").read_text())
def meters():
    with urlopen(origin+"/metrics",timeout=10) as r:
        values=collections.Counter()
        for line in r.read().decode().splitlines():
            if line.startswith("#") or "{" not in line: continue
            name=line.split("{",1)[0]
            if name not in {"vllm:prefix_cache_hits_total","vllm:external_prefix_cache_hits_total","vllm:kv_offload_tiering_read_bytes_total","vllm:kv_offload_tiering_write_bytes_total"}: continue
            values[name]+=float(line.rsplit(" ",1)[1])
        return values
before=meters()
body={"model":"nemotron","prompt":src["tokens"],"temperature":0,"max_tokens":16,
      "cache_salt":f"quality-20261203-{case}","logprobs":8,"return_tokens_as_token_ids":True,
      "return_token_ids":True,"skip_special_tokens":False,"ignore_eos":True,"stream":False}
t=time.monotonic()
req=Request(origin+"/v1/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
with urlopen(req,timeout=240) as response:
    assert response.status==200
    reply=json.load(response)
elapsed=time.monotonic()-t
c=reply["choices"][0]
logs=c["logprobs"]
ids=c["token_ids"]
steps=[]
for token,lp,alts in zip(logs["tokens"],logs["token_logprobs"],logs["top_logprobs"],strict=True):
    if not token.startswith("token_id:"): raise ValueError(("token encoding",token))
    selected=int(token.removeprefix("token_id:"))
    ranked=[(int(k.removeprefix("token_id:")),v) for k,v in sorted(alts.items(),key=lambda kv:-kv[1])]
    assert all(math.isfinite(v) for _,v in ranked)
    steps.append({"selected":selected,"logprob":lp,"top":ranked,"margin":ranked[0][1]-ranked[1][1]})
assert [s["selected"] for s in steps]==ids and len(ids)==16
after=meters()
rows={"trial":trial,"case":case,"state":state,"input_sha256":hashlib.sha256(json.dumps(src["tokens"],separators=(",",":")).encode()).hexdigest(),
      "input_tokens":len(src["tokens"]),"usage":reply["usage"],"elapsed_seconds":elapsed,
      "contains_expected_digits":src["expected_answer"] in c["text"],
      "delta":{k:after[k]-before[k] for k in after.keys()|before.keys()},"ids":ids,"steps":steps}
out.write_text(json.dumps(rows,indent=2)+"\n")
print(json.dumps({k:rows[k] for k in ("trial","case","state","elapsed_seconds","delta","ids")}),flush=True)
