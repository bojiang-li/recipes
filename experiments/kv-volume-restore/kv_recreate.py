"""Store actual Qwen KV tensors with vLLM's native FS routines and restore them in a new container."""

import hashlib
import json
from pathlib import Path
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm.v1.kv_offload.base import make_offload_key
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.tiering.fs.io import batch_load_block, batch_store_block

mode = sys.argv[1]
assert mode in ("writer", "reader", "negative")
root = Path("/mnt/kv_cache")
job = Path("/validation")
if mode == "negative":
    assert not root.exists() or not list(root.rglob("*.bin"))
    print("A fresh container without the selected volume sees zero KV blocks.")
    sys.exit(0)
torch.set_num_threads(2)
model = AutoModelForCausalLM.from_pretrained(
    "/model", local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager"
).eval()
tokenizer = AutoTokenizer.from_pretrained("/model", local_files_only=True)
prompt = "Store a transformer prefix on disk and restore it on another process. Compare the output of the next token with the original sequence."
ids = tokenizer(prompt, return_tensors="pt").input_ids
with torch.inference_mode():
    prefix = model(input_ids=ids[:, :-1], use_cache=True)
    cache = prefix.past_key_values
    cells = [cell for layer in cache.layers for cell in (layer.keys, layer.values)]
    assert len(cells) == model.config.num_hidden_layers * 2
    width = cells[0].numel() * cells[0].element_size()
    assert all(
        float(t.abs().max()) > 0 and t.numel() * t.element_size() == width
        for t in cells
    )
    mapper = FileMapper(
        str(root),
        "Qwen/Qwen3-0.6B",
        tokens_per_hash=ids.shape[1] - 1,
        blocks_per_file=1,
        tp_size=1,
        pp_size=1,
        pcp_size=1,
        dcp_size=1,
        rank=0,
        dtype="bfloat16",
    )
    prefix_bytes = " ".join(str(t) for t in ids[0, :-1].tolist()).encode()
    keys = [
        make_offload_key(
            hashlib.sha256(prefix_bytes + b" " + str(i).encode()).digest(), 0
        )
        for i in range(len(cells))
    ]
    files = [mapper.get_file_name(key) for key in keys]
    reference = b"".join(
        t.contiguous().view(torch.uint8).numpy().tobytes() for t in cells
    )
    offsets = [i * width for i in range(len(cells))]
    if mode == "writer":
        assert not any(Path(f).exists() for f in files)
        count = batch_store_block(
            files, memoryview(reference), offsets, width, use_o_direct=False
        )
        assert count == len(cells)
    else:
        for cell in cells:
            cell.zero_()
        empty = bytearray(len(reference))
        batch_load_block(files, memoryview(empty), offsets, width, use_o_direct=False)
        assert bytes(empty) == reference
        for i, t in enumerate(cells):
            view = torch.frombuffer(
                empty, dtype=torch.bfloat16, count=t.numel(), offset=offsets[i]
            ).view_as(t)
            t.copy_(view)
    full = model(input_ids=ids, use_cache=False).logits[0, -1].float()
    resumed = (
        model(input_ids=ids[:, -1:], past_key_values=cache, use_cache=True)
        .logits[0, -1]
        .float()
    )
    result = {
        "mode": mode,
        "model": model.config.model_type,
        "layers": model.config.num_hidden_layers,
        "prefix_tokens": ids.shape[1] - 1,
        "block_count": len(files),
        "block_bytes": width,
        "total_bytes": len(reference),
        "cache_sha256": hashlib.sha256(reference).hexdigest(),
        "full_top_token": int(full.argmax()),
        "resumed_top_token": int(resumed.argmax()),
        "resumed_logits_sha256": hashlib.sha256(resumed.numpy().tobytes()).hexdigest(),
        "resumed_vs_full_max_abs": float((resumed - full).abs().max()),
    }
    assert result["full_top_token"] == result["resumed_top_token"]
    if mode == "reader":
        written = json.loads((job / "writer.json").read_text())
        assert all(written[k] == v for k, v in result.items() if k != "mode")
    (job / (mode + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
