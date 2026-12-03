"""Compare exact token choices only while the preceding token histories still match."""
from itertools import combinations
import json
from pathlib import Path
import sys

root=Path(sys.argv[1])
output=Path(sys.argv[2])
stages={
    "fs_cold":("qualitywrite","cold"),"fs_warm":("qualitywrite","warm"),
    "fs_restored":("qualityread","restored"),"device_cold":("qualitydevice","cold"),
    "device_warm":("qualitydevice","warm"),
}
def compare(left,right):
    assert left["input_sha256"]==right["input_sha256"]
    assert len(left["ids"])==len(right["ids"])==16
    i=next((i for i,(a,b) in enumerate(zip(left["ids"],right["ids"],strict=True)) if a!=b),None)
    if i is None:
        return {"equal_ids":True,"shared_generated_prefix":16}
    l=left["steps"][i];r=right["steps"][i]
    other=lambda step,token:next(({"rank":n,"logprob":lp} for n,(t,lp) in enumerate(step["top"],1) if t==token),None)
    return {"equal_ids":False,"shared_generated_prefix":i,
            "left":{"selected":l["selected"],"top_margin":l["margin"],"other_choice":other(l,r["selected"])},
            "right":{"selected":r["selected"],"top_margin":r["margin"],"other_choice":other(r,l["selected"])}}
cases={}
for case in ("medium","boundary","longfit","aligned"):
    rows={label:json.loads((root/folder/f"quality-{case}-{state}.json").read_bytes()) for label,(folder,state) in stages.items()}
    assert len({r["input_sha256"] for r in rows.values()})==1
    case_data={"input_tokens":rows["fs_cold"]["input_tokens"],"digest":rows["fs_cold"]["input_sha256"],"observations":{},"pairs":{}}
    for label,row in rows.items():
        assert row["usage"]["completion_tokens"]==len(row["ids"])==16
        assert row["usage"]["prompt_tokens"]==case_data["input_tokens"]
        assert all(abs(step["logprob"]-step["top"][0][1])<1e-5 for step in row["steps"])
        case_data["observations"][label]={"answer_digits_found":row["contains_expected_digits"],
            "elapsed_s":row["elapsed_seconds"],"meter_delta":row["delta"],"generated_ids":row["ids"]}
    for a,b in combinations(stages,2):
        case_data["pairs"][a+"_vs_"+b]=compare(rows[a],rows[b])
    cases[case]=case_data
output.write_text(json.dumps({"generated_tokens_per_request":16,"top_logprobs":8,"cases":cases},indent=2)+"\n")
for case,data in cases.items():
    print(case,data["input_tokens"],[(key,data["pairs"][key]["shared_generated_prefix"]) for key in ("fs_cold_vs_device_cold","fs_warm_vs_fs_restored","fs_restored_vs_device_warm","device_cold_vs_device_warm")])
