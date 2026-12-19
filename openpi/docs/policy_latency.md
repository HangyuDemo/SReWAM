# Piper 一步去噪延迟测量

在仓库根目录启动服务。每个服务都使用相同的 `--profile-latency` 计时边界，并用独立的 `--latency-log` 文件记录每次 action chunk 推理。比较同一张 GPU 上的结果时，依次运行三个服务，避免 GPU 竞争。

```bash
# π0.5
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python scripts/serve_policy.py \
  --port 8001 --num-steps 1 --ablation PI05 --profile-latency \
  --latency-log latency/pi05.jsonl \
  policy:checkpoint --policy.config pi05_piper_jepa_ttt_joint --policy.dir "$CKPT_DIR"

# π0.5 + JEPA
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python scripts/serve_policy.py \
  --port 8003 --num-steps 1 --ablation PI05_JEPA --profile-latency \
  --latency-log latency/pi05_jepa.jsonl \
  policy:checkpoint --policy.config pi05_piper_jepa_ttt_joint --policy.dir "$CKPT_DIR"

# π0.5 + JEPA + TTT
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python scripts/serve_policy.py \
  --port 8005 --num-steps 1 --ablation PI05_JEPA_TTT --profile-latency \
  --latency-log latency/pi05_jepa_ttt.jsonl \
  --vjepa-checkpoint "$VJEPA_WEIGHT" --vjepa-source-root "$VJEPA_SOURCE" \
  policy:checkpoint --policy.config pi05_piper_jepa_ttt_joint --policy.dir "$CKPT_DIR"
```

照常从评测客户端发送 observation。服务端对每个 action chunk 写入一条 JSONL；episode reset 不写入。完成三组评测后汇总：

```bash
.venv/bin/python scripts/summarize_policy_latency.py --warmup 10 \
  latency/pi05.jsonl latency/pi05_jepa.jsonl latency/pi05_jepa_ttt.jsonl
```

- `action_expert_ms`：视觉/语言 prefix 及其 KV cache 完成并同步后，到去噪动作和 TTT fast-weight 状态均完成并同步。包含 TTT memory retrieval/update；不包含 V-JEPA 编码、视觉编码和语言前向。
- `e2e_ms`：服务端 `Policy.infer` 收到已反序列化 observation 后，到 action chunk 完成输出变换。包含服务端输入变换、V-JEPA 在线编码（TTT 时）、视觉/语言前向、Action Expert、CPU/GPU 传输、memory 更新及输出变换。

当前三个 `--ablation` 模式都关闭推理时的 JEPA auxiliary loss，因此不会调用 future-target predictor。`PI05_JEPA` 使用已训练的 JEPA query 结构，不调用在线 V-JEPA encoder；在线 encoder 仅在 `PI05_JEPA_TTT` 模式用于当前帧 memory 特征。

计时采用同一套分段 JIT 和 GPU 同步点；`e2e_ms` 因此包含分段之间的同步开销。首批请求含 JIT 编译及缓存预热，汇总时用 `--warmup` 排除。重启服务时使用新日志文件名，避免追加到旧记录。三组比较要保持同一硬件、输入大小、observation 序列和评测客户端设置。

这些是服务端推理耗时，不含相机采集、机器人动作、环境 reset、模型加载、WebSocket 通信或客户端 observation 组装。远程服务部署时，应另记客户端请求往返耗时；它与服务端 `server_timing.infer_ms` 的差值包含通信、序列化和排队开销，不能解释为纯网络传输耗时。

可在评测客户端的 `client.infer(observation)` 调用外包一层计时：

```python
from time import perf_counter

start = perf_counter()
result = client.infer(observation)
roundtrip_ms = (perf_counter() - start) * 1000
server_ms = result["server_timing"]["infer_ms"]
communication_and_protocol_ms = roundtrip_ms - server_ms
```
