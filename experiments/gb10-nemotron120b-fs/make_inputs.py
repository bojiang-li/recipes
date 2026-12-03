"""Produce fixed token inputs from distinct chapters of Dynamo's public manual."""
from pathlib import Path
import argparse, hashlib, json, random
from transformers import AutoTokenizer

parser=argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--docs", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args=parser.parse_args()
out=args.out
out.mkdir(exist_ok=True)
tok=AutoTokenizer.from_pretrained(args.model,trust_remote_code=True,local_files_only=True)
paths=sorted(p for p in args.docs.rglob("*.md") if p.name not in ("AGENTS.md","CLAUDE.md"))
manifest=[]
for name,length,seed,answer in (("short",4097,513,"4713"),("medium",16385,537,"8051"),
                                ("long",65537,589,"1642"),("aligned",50689,709,"3692"),
                                ("double",33793,719,"6142"),("within",54913,727,"5729"),
                                ("boundary",50688,733,"3847")):
    shuffled=paths.copy()
    random.Random(seed).shuffle(shuffled)
    start=tok.encode(f"Read the engineering handbook and answer the final question. The incident reference number for this case is {answer}.\n",add_special_tokens=False)
    ending=tok.encode("\nUsing only the incident reference above, return just its four digits. The incident reference number is",add_special_tokens=False)
    budget=length-len(start)-len(ending)
    content=[]
    used=[]
    for p in shuffled:
        payload=p.read_text(errors="replace")
        ids=tok.encode("\n"+payload+"\n",add_special_tokens=False)
        used.append(str(p.relative_to(args.docs)))
        content.extend(ids[:budget-len(content)])
        if len(content)==budget: break
    assert len(content)==budget,(name,len(content),budget)
    ids=start+content+ending
    assert len(ids)==length
    if name=="long":
        name="longfit"
        ids=ids[:61399]+ids[-42:]
        length=len(ids)
    data={"name":name,"expected_answer":answer,"tokens":ids}
    filename=out/(name+".json")
    filename.write_text(json.dumps(data,separators=(",",":"))+"\n")
    manifest.append({"name":name,"tokens":length,"files":used,"input_sha256":hashlib.sha256(filename.read_bytes()).hexdigest()})
(out/"manifest.json").write_text(json.dumps({"source":"ai-dynamo/dynamo@31f0897380bcf6d8406f1968d4f1ac4107505474","cases":manifest},indent=2)+"\n")
print([(r["name"],r["tokens"],len(r["files"])) for r in manifest])
