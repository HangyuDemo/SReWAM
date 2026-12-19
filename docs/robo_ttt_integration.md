# SReWAM TTT integration

The paper's training launcher adds SReWAM memory and register embeddings to the
pretrained JEPA-WAM policy. Older runs without memory can initialize TTT-only
training. Evaluation reconstructs the architecture saved in the trained run.

## Layer placement

The implementation exposes `ttt_architecture` so the previous inline design
and the RoboTTT-style wrapper design can coexist:

```text
inline:  every DiT block -> its own TTT layer -> next DiT operation
wrapper: attention -> TTT wrapper at blocks (3, 7, 11, 15), zero-based -> FFN
```

With an empty `ttt_layer_indices` configuration, `inline` selects all DiT
blocks, while `wrapper` selects only `(3, 7, 11, 15)`.  Explicit indices still
override these defaults.  The two architectures use separate fast-weight
state layouts: 16 states for the default 16-block inline path versus 4 states
for the default wrapper path.

Both architectures support three memory sources.

- `jepa_current`: normalized frozen V-JEPA patch tokens from the current
  observation (all configured camera views). This is the Round-4 explicit
  route.
- `jepa`: the legacy WAM-predicted future V-JEPA representation.
- `action_tokens`: the implicit post-attention DiT-token route.

## Placement

In the paper's `state_register_action` scope, `RoboTTTStyleActionWrapper`
uses the post-attention state, register, and action tokens for queries and
residual injection. The compatibility `legacy` scope applies the explicit
wrapper's readout to the action-token suffix. The block layout is:

```text
attention residual -> TTT write and gated read -> feed-forward network
```

Each selected wrapper owns one fast-weight state. Non-selected DiT blocks do
not receive a TTT state slot and remain part of the pretrained action expert.

Each DiT block consumes Qwen action-placeholder states through the existing
vision-language conditioning path. On the paper's explicit route, the current
observation supplies the memory writes:

```text
query:           selected post-attention state, register, and action tokens
memory K/V:      current RGB views -> frozen V-JEPA -> normalized patch tokens
```

Explicit keys apply RMSNorm and temporal RoPE to L2-normalized V-JEPA patches.
The values use the same normalized patches directly. For the paper's implicit
routes, `ttt_action_kv_scope=full_dit_tokens` derives keys and values from the
full post-attention DiT sequence. The paired future target supplies supervision
for the JEPA alignment loss.

The layer uses a fast two-layer GELU MLP in the V-JEPA dimension. At every
environment timestep it updates that MLP's fast weights from the selected
V-JEPA tokens and retrieves a residual for the post-attention DiT tokens. The
residual has a near-zero, learned tanh gate, preserving the pretrained DiT
behavior at initialization. Each enabled layer writes before it reads and
tracks a per-sample observation position.

## Training

`train_srewam_round4.sh` sets the paper recipe, including these `VLAConfig` fields.

```python
ttt_enabled = True
ttt_architecture = "wrapper"
ttt_memory_source = "jepa_current"
ttt_token_scope = "state_register_action"
ttt_num_register_tokens = 16
ttt_context_length = 16
ttt_observation_stride = 8
ttt_tbptt_step_size = 8
ttt_carry_between_segments = True
train_ttt_only = True
```

The RLDS adapter then emits past-to-current trajectory windows.  Action chunks
and flow times are independent per robot timestep (sequence action forcing).
Fast weights are propagated over the full window while their gradients are
detached every `ttt_tbptt_step_size` steps. The temporal window is packed as
`[B*T, ...]` for per-timestep DiT attention; each TTT layer restores `[B, T, ...]`
and updates its fast weights chronologically.

## Deployment

Call the action head with the state returned by the preceding observation:

```python
actions, fast_weights = action_head.predict_action(
    action_memory,
    proprio,
    memory_tokens=current_jepa_representation,
    prev_fast_weights=fast_weights,
    return_fast_weights=True,
)
```

Initialize `fast_weights` to `None` at the start of an episode and pass the
returned state to the next observation. With one flow-matching evaluation,
the single call writes and reads. With four, the first writes and reads and
the remaining three reuse the updated weights at the same RoPE position.
The persisted counter advances once. The `OpenVLA` wrapper manages state
between `predict_action` calls and clears it with `reset_ttt_memory()`.
