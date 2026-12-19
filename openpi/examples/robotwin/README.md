# RoboTwin 2.0 simulation evaluation

This adapter runs the installed RoboTwin 2.0 XPolicyLab evaluator and sends
policy requests to this repository's OpenPI websocket server. The evaluator
chooses task seeds and instructions, checks successes, and writes its standard
result file. The adapter maps its three RGB views and Aloha-Agilex 14D joint
state to the local Pi0.5 training inputs, then executes absolute joint targets
with RoboTwin's `joint`/`qpos` control.

Pass an external RoboTwin checkout containing `scripts/eval_policy_xpolicylab.py`.
The older
`script/eval_policy.py` API used by Motus is different and is not the evaluator
used here. RoboTwin and OpenPI may run in separate Python environments on the
same host.

## Start the trained policy server

From this repository's root, in the OpenPI environment:

```bash
uv run scripts/serve_policy.py \
  --port 8000 \
  policy:checkpoint \
  --policy.config pi05_robotwin2_clean20_vjepa_aux \
  --policy.dir /absolute/path/to/checkpoints/pi05_robotwin2_clean20_vjepa_aux/experiment/step
```

Use the exact `--policy.config` used to train the checkpoint. Plain Pi0.5 and
JEPA auxiliary checkpoints both work if their checkpoint assets include the
matching `norm_stats.json`. The server reports its action horizon and, for TTT
models, its rollout stride. The client rejects a mismatched stride. For
explicit-JEPA TTT checkpoints, pass the frozen V-JEPA checkpoint and source
tree so the server can encode each current `cam_high` frame online. Implicit
TTT checkpoints do not need those options. Both TTT routes reset their policy
memory at each episode boundary.

A compatible Clean5 TTT checkpoint can be served with:

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run scripts/serve_policy.py \
  --port 8000 \
  --num-steps 1 \
  --vjepa-checkpoint data/weights/vjepa2/vjepa2_1_vitg_384.pt \
  --vjepa-source-root third_party/vjepa2 \
  policy:checkpoint \
  --policy.config pi05_robotwin2_clean20_ttt_wrapper_explicit_jepa_ttt_only \
  --policy.dir /path/to/clean5-ttt/step
```

### What "online update" means for TTT

For a TTT checkpoint, inference does perform an inner gradient step: current
observation features supply K/V for a self-supervised MSE loss, and that step
changes the episode's fast-weight state before actions are read. This is
test-time training. It does not update the checkpoint's slow parameters, run
the training optimizer, or use simulator success labels. The default model
setting writes memory once per physical observation, on the first denoising
evaluation. The adapter resets fast weights at every episode boundary and
requires the trained observation stride. Plain Pi0.5 and Pi0.5 + JEPA
auxiliary checkpoints have no TTT memory update, so use those when measuring
a frozen-policy baseline. Run one evaluator per policy server: the server owns
one policy instance and its fast state is shared by its client connections.

## Run RoboTwin

In the RoboTwin simulation environment, install this repo's lightweight client
once (`pip install -e /path/to/SReWAM/openpi/packages/openpi-client`),
then run from this repository's root:

```bash
python examples/robotwin/main.py \
  --robotwin-root /path/to/RoboTwin \
  --task-name beat_block_hammer \
  --task-config demo_clean \
  --checkpoint-id clean20_vjepa_step15000 \
  --host 127.0.0.1 --port 8000 \
  --replan-steps 8 --test-num 100
```

For the single-task `pi05_robotwin2_beat_block_hammer` pilot, use its checkpoint
and change `--checkpoint-id` accordingly. Use `--task-config demo_randomized`
for the randomized split. Choose `--replan-steps` based on the intended policy
rollout cadence; for the current TTT configs it must be 8. The underlying
model predicts 50 actions and the adapter executes only the requested prefix,
then replans from fresh RGB and joint observations. The RoboTwin evaluator
still obtains observations between executed actions for its own bookkeeping.

To evaluate the five Clean tasks used by the Clean5 TTT run, use
`--tasks-file examples/robotwin/clean5_tasks.txt`. Run once with
`--task-config demo_clean` and once with `--task-config demo_randomized` to
collect both halves of the comparison table. The list is also the five task
columns in the JEPA-WAM RoboTwin comparison: Adjust Bottle, Dump Bin Bigbin,
Press Stapler, Shake Bottle, and Stack Bowls Two. The 20-task list remains at
`examples/robotwin/clean20_tasks.txt`.

Results go under `data/robotwin_eval/<task>/OpenPI/<task_config>/<checkpoint_id>/`.
Pass `--results-root` to change this location. `--test-num` defaults to 100 and
the official expert seed filter is enabled; use `--no-expert-check` only when
intentionally changing that protocol. The evaluator uses the task config's
`eval_instruction` setting unless `--instruction-type` is supplied.

This adapter only supports the Aloha-Agilex 6+1+6+1 joint embodiment used by
the local RoboTwin datasets. It validates the state and policy action shape,
and fails if the model returns NaN or infinity.
