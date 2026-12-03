# Filesystem KV reuse on a single DGX Spark with Nemotron 3 Super 120B

I compared two filesystem chunk sizes on one GB10 using the released NVFP4 checkpoint and vLLM 0.34.0. Each writer used an empty dedicated directory. I then stopped that engine, started a fresh process with the same settings and directory, and sent the same public handbook prompts. The fresh processes began with empty GPU and CPU caches.

| Prompt tokens | External tokens, four pages per chunk | External tokens, one page per chunk | First token in fresh process, four / one (seconds) |
| ---: | ---: | ---: | ---: |
| 4,097 | 0 | 0 | 2.56 / 2.56 |
| 16,385 | unmeasured | 12,672 | unmeasured / 2.45 |
| 33,793 | 33,792 | 33,792 | 0.19 / 0.17 |
| 50,688 | 0 | 46,464 | 35.33 / 3.22 |
| 50,689 | 50,688 | 50,688 | 0.28 / 0.19 |
| 54,913 | 0 | 54,912 | 38.37 / 0.18 |
| 61,441 | 0 | 59,136 | 43.55 / 2.05 |

The engine chose a 4,224 token page and Mamba's align cache mode. With four pages per chunk, the 54,913 token request read 207,618,048 filesystem bytes and recorded zero external prefix hits. With one page per chunk, it read 311,427,072 bytes and reused 54,912 tokens. Every measured reply contained the expected four digits. Greedy token sequences differed between the initial and restored runs for three of the seven one-page cases. Timings are individual requests. The JSON includes the generated IDs, text, cache counters and measured time for each case.

The separate attempt with the recipe's rendered default engine arguments loaded 69.59 GiB of weights and reported 48.55 GiB available for its GPU KV cache. A host-memory guard stopped the process during warmup after two samples below 12 GiB available. Docker did not record a cgroup OOM. That attempt used a 103 GiB cgroup cap, isolated 3 GiB shared memory and a loopback endpoint. It does not isolate the effect of the 32 GiB CPU staging setting.

## Reproduction

Use the model and ARM64 image revisions in [results.json](results.json). The 17 checkpoint shards contain 80,297,329,824 bytes. The four-digit prompts use Markdown from the public Dynamo manual at commit `31f0897380bcf6d8406f1968d4f1ac4107505474`. Generate them with the checkpoint tokenizer.

```bash
python3 make_inputs.py --model "$CHECKPOINT" \
  --docs "$DYNAMO/docs/fern/pages" --out inputs
```

Use a separate writable directory per chunk size. Set `PAGES=1` or `PAGES=4`, keep the same `KV_DIR` for a writer and its reader, and preserve the model path inside the container. The following command exposes the service on the loopback interface.

```bash
KV_CONFIG=$(python3 -c 'import json,sys; print(json.dumps({"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"spec_name":"TieringOffloadingSpec","cpu_bytes_to_use":2147483648,"blocks_per_chunk":int(sys.argv[1]),"eviction_policy":"lru","secondary_tiers":[{"type":"fs","root_dir":"/mnt/kv_cache","n_read_threads":32,"n_write_threads":16}]}}))' "$PAGES")
docker run --rm --gpus all --shm-size 3g --memory 103g --memory-swap 103g \
  -p 127.0.0.1:8120:8120 -e PYTHONHASHSEED=0 -e HF_HUB_OFFLINE=1 \
  -v "$CHECKPOINT:/model:ro" -v "$KV_DIR:/mnt/kv_cache" --entrypoint vllm \
  vllm/vllm-openai@sha256:e40eb98263fa13418dda684147d73e8ec4a2b0e056a37e955dc189cd1b11dd16 \
  serve /model --served-model-name nemotron --host 0.0.0.0 --port 8120 \
  --trust-remote-code --tensor-parallel-size 1 --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder --reasoning-parser nemotron_v3 \
  --max-model-len 65536 --max-num-seqs 2 --kv-cache-memory-bytes 3221225472 \
  --enforce-eager --moe-backend marlin --kv-cache-dtype fp8 \
  --mamba-ssm-cache-dtype float16 --kv-transfer-config "$KV_CONFIG"
```

Each input includes a different prompt and a reference answer. Run the writer cases, replace the serving process, and run the reader cases. `measure.py` reads Prometheus counters and the native streaming completion response. Use `--storage` for the volume's path visible to the measuring process.

```bash
python3 measure.py --url http://127.0.0.1:8120 --storage "$KV_DIR" \
  --input-dir inputs --output-dir measurements aligned writer-aligned
```

Four-page writer order was `short medium longfit aligned double within boundary`. Reader order was `aligned within double boundary longfit short`. The one-page writer and fresh reader both used `longfit within aligned boundary double medium short`. The prefix counter and the physical disk-read counter measure different things on this hybrid attention and recurrent-state model.
