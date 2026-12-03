# Restoring model KV tensors after container replacement

A Qwen3-0.6B CPU forward produced 56 BF16 key/value tensors across 28 layers for a 24-token prefix. A writer stored all 2,752,512 bytes with vLLM's native filesystem block writer. A fresh container without the volume found zero blocks. A third container attached the volume, cleared its in-memory cache, restored all 56 tensors through vLLM's native block reader and computed the next token. Every restored byte matched the independently computed tensors; the resumed logits matched both the writer's result and the full forward exactly.

The mounted path and Docker arguments came from the verified Llama 3.1 8B recipe in the candidate renderer. The physical round trip used the smaller Qwen checkpoint on an ARM64 CPU. It exercised the vLLM file mapper and buffered filesystem read/write routines directly. The test keys are derived deterministically from the prefix and tensor index; this diagnostic covers persistence and restored values. [Result and image/model hashes](results.json)

## Run

Start in this directory with `MODEL_DIR` set to the absolute directory of the downloaded Qwen3-0.6B checkpoint. Use a fresh named volume and an empty local work directory. The writer takes a read-only model mount. Only the experiment records and its data volume are writable.

```bash
image=vllm/vllm-openai-cpu@sha256:55e3a9470a5f3cc35505bba441bff8984ac605949a11b96790140160186ba455
workdir=$(mktemp -d)
volume=$(docker volume create)
cp kv_recreate.py "$workdir/"
for mode in writer negative reader; do
  mount_args=()
  if [[ "$mode" != negative ]]; then
    mount_args=(--mount "type=volume,src=$volume,dst=/mnt/kv_cache")
  fi
  docker run --rm --network none --entrypoint python3 \
    -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=2 -e PYTHONHASHSEED=0 \
    -v "$MODEL_DIR:/model:ro" -v "$workdir:/validation" \
    "${mount_args[@]}" "$image" /validation/kv_recreate.py "$mode" || break
done
```

The recipe's default volume is named `vllm-kv-cache`. The reproduction uses a fresh Docker-generated volume name so it can run independently of an existing deployment. [Patch](https://github.com/bojiang-li/recipes/commit/2f48b870b80306d162f7b077606b2a26ac24afbb)
