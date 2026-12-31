# Spec: Variant D (`elr_looped_moe`) MTP & Fresh-Pod Stage 1 → Stage 2 Continuation

## 1. Five Spec-Driven Questions

1. **What is it?**
   Variant D (`elr_looped_moe`, Preset A) — an ELR-conditioned looped MoE DeepSeek-V3 Multi-Token Prediction (MTP) head (`1` shared `2L` stage, `DeepSeekMoE` with `1` shared + `8` routed experts, `top_k=2`, `expert_hidden_dim=1024`, active FFN `3072`, SOTA sinusoidal+MLP `OffsetConditioner` `d_off=512` concatenated into `Linear(2D+512 → D)` + zero-init `cond_proj: 512 → 256` added to `LoopConditioner`), plus opt-in fresh-pod Stage 1 → Stage 2 continuation (`init_from_hf_path` + `init_restore_loader`) and the matching 7B model & training YAMLs.

2. **Who is it for?**
   Helion 7B pretraining on a fresh 1× RTX PRO 6000 Blackwell (96 GB, MXFP8) continuing from the ~3.5K-step Stage 1 `helion_7b_dense_looped_k1_8_fp8_rtx6000` checkpoint on Hugging Face without re-reading earlier data or modifying Stage 1's HF folder.

3. **What is it not?**
   - Does NOT alter the `1,008`-key base 7B trunk (`configs/models/helion_7b/dense_looped_k1_8.yaml`).
   - Does NOT change behavior or `state_dict` keys of `mtp: null` or existing variants (`chained`, `looped`, `elr_looped`, `elr_chained`).
   - Does NOT overwrite `helion_7b_dense_looped_k1_8_fp8_rtx6000` on Hugging Face.
   - Does NOT add grouped-GEMM MoE kernels.
   - Does NOT run GPU training or push/merge to `main`.

4. **What does done look like?**
   - All unit, integration, and held-out tests pass (`.venv/bin/pytest -q` and held-out suite).
   - `.venv/bin/ruff check src tests` and `.venv/bin/mypy src` pass cleanly.
   - Section 8 baseline regression checks match saved baseline (`0.000e+00` drift on `mtp: null` and `elr_looped` keys/loss/grad norm, `partial_init`, `strict_restore`).
   - Exact 7B meta-device audit verifies:
     - `total_params == 7_054_939_136` (`+269,891,072` / `+3.98%` vs `6,785,048,064`),
     - `1,008 / 1,008` base trunk keys matched + `117` new keys (`1,125` total),
     - `59` FP8-eligible / `36` BF16-kept linears (automatic via existing `skip_module_patterns`),
     - `240,648,192` Muon8Bit / `29,242,880` AdamW new params (automatic via existing `_NON_MUON_TAGS`),
     - `34` `torch.compile` leaves (automatic via `CompileTargets`).
   - New model YAML (`configs/models/helion_7b_mtp/dense_looped_k1_8_mtp_elr_looped_moe.yaml`) and training YAML (`configs/training/pretrain/helion_7b_mtp/dense_looped_k1_8_fp8_rtx6000_mtp_elr_looped_moe.yaml`) load and validate cleanly.
   - Independent review (Section 11) has zero open blocker or major findings.

5. **What features must it have?**
   - SOTA `OffsetConditioner` (`offset_dim=512`, `emb_dim=128`, `d_cond=256`, `RMSNorm`, zero-init `cond_proj: 512 -> 256`).
   - Concat fusion `Linear(2D + offset_dim -> D)` run once per offset before the ELR loop (exact `2D -> D` parity when `offset_dim == 0`).
   - Sparse `DeepSeekMoE` FFN inside `DeepSeekMtpLayer` (`use_moe=True`: `1` shared + `8` routed, `top_k=2`, `expert_hidden_dim=1024`, sigmoid router with auxiliary-loss-free bias balancing, `moe_max_loops=max(loop_counts)`).
   - Gradient-checkpoint-safe `aux_loss` propagation (`return_aux=True` tuple inside `checkpoint(..., use_reentrant=False)` -> `out["mtp_aux_loss"]` -> `StepRunner` adds to `aux_moe`) and detached `expert_load` propagation (`GraphModule.diagnostics.expert_load` -> `model.update_router_biases`).
   - Safe fresh-pod Stage 1 → Stage 2 continuation (`StageInitLoader`, `init_from_hf_path`, `init_restore_loader`) pulling Stage 1's `latest.pt` + `dataloader_state.json` into `<output_dir>/_init_source/`, preventing self-overwrite, seeding `RollingProducer`'s `interleave_state.json` before spawn, rebasing `step = 0` cleanly when freshly seeded (zero race condition when `manifest.jsonl` appears early), and warming up the `117` new MTP params for `500` steps with the `1,008` trunk params frozen.

---

## 2. Public Interfaces & Contracts

### 2.1 `src/helion/nn/layers/looping/offset_conditioner.py`
- Class: `OffsetConditioner(nn.Module)`, registered as `@LAYERS.register("offset_conditioner")`, exported in `helion.nn.layers.looping.__init__`.
- Ports: `input_ports = ()`, `output_ports = (PortSpec("offset_embed", (1, 1, "O"), "floating"), PortSpec("offset_cond", (1, 1, "C"), "floating"))`.
- `__init__(self, offset_dim: int = 512, d_cond: int = 256, emb_dim: int = 128, norm_eps: float = 1e-6)`:
  - Rejects bool or non-int or `<= 0` for `offset_dim`, `d_cond`, `emb_dim`; rejects odd `emb_dim`; rejects non-finite or `<= 0` `norm_eps` (`ValueError`).
  - Builds `self.net = nn.Sequential(nn.Linear(emb_dim, offset_dim), nn.SiLU(), nn.Linear(offset_dim, offset_dim))`, `self.norm = RMSNorm(offset_dim, eps=norm_eps)`, `self.cond_proj = nn.Linear(offset_dim, d_cond, bias=False)` with `nn.init.zeros_(self.cond_proj.weight)`.
- `clear_cache(self) -> None`: clears eval/no_grad cache.
- `train(self, mode: bool = True) -> OffsetConditioner`: clears cache when mode changes.
- `forward(self, offset_idx: int, num_offsets: int) -> tuple[Tensor, Tensor]`:
  - Rejects bool/non-int, `num_offsets < 1`, or `not (0 <= offset_idx < num_offsets)` (`ValueError`).
  - Encodes `(offset_idx + 1) / num_offsets` using sinusoidal encoding (`_sinusoid` from `loop_conditioner.py`, `emb_dim`).
  - Computes `o_norm = self.norm(self.net(features).view(1, 1, self.offset_dim))` `(1, 1, O)` and `o_cond = self.cond_proj(o_norm)` `(1, 1, C)`.
  - At step 0, `o_cond` is identically all zeros (`cond_proj.weight == 0`).
  - Caches detached `(o_norm, o_cond)` when `not self.training and not torch.is_grad_enabled()`.

### 2.2 `src/helion/nn/blocks/heads/deepseek_mtp_layer.py`
- Adds optional keyword arguments (defaults preserve dense `SwiGLU` behavior bit-exact):
  - `use_moe: bool = False`, `num_routed_experts: int = 8`, `num_shared_experts: int = 1`, `top_k: int = 2`, `expert_hidden_dim: int = 1024`, `moe_max_loops: int = 1`.
- When `use_moe=True`:
  - Validates non-bool ints: `num_routed_experts >= 1`, `num_shared_experts >= 0`, `1 <= top_k <= num_routed_experts`, `expert_hidden_dim >= 1`, `moe_max_loops >= 1` (`ValueError`).
  - Builds `self.ffn = DeepSeekMoE(model_dim=model_dim, expert_hidden_dim=expert_hidden_dim, num_routed_experts=num_routed_experts, top_k=top_k, num_shared_experts=num_shared_experts, use_bias=use_bias, dropout=dropout, router_scoring="sigmoid", router_balancing="bias", routed_scaling_factor=1.0, max_loops=moe_max_loops)`.
- Attributes `self.last_expert_load: Tensor | None = None` and `self.last_seq_aux_loss: Tensor | None = None`.
- `_run_ffn(tokens: Tensor) -> Tensor`:
  - If `use_moe`: calls `self.ffn(tokens)`, sets `self.last_expert_load = out["expert_load"].detach()` and `self.last_seq_aux_loss = out["seq_aux_loss"]`, returns `out["output"]`.
  - Else: calls `self.ffn(tokens)` directly.
- `ffn_cond` wraps `self._run_ffn`. `forward(tokens, cond=None)` keeps return type `Tensor` `(B, T, D)`.

### 2.3 `src/helion/nn/blocks/heads/deepseek_mtp_stage.py`
- Adds optional arguments:
  - `offset_dim: int = 0`, `use_moe: bool = False`, `num_routed_experts: int = 8`, `num_shared_experts: int = 1`, `top_k: int = 2`, `expert_hidden_dim: int = 1024`, `moe_max_loops: int = 1`.
- Validates non-bool int `offset_dim >= 0` (`ValueError`).
- `self.proj = nn.Linear(2 * model_dim + offset_dim, model_dim, bias=use_bias)`.
- `fuse_inputs(prev_hidden, shifted_embed, offset_vec=None)`:
  - When `self.offset_dim > 0`: raises `ValueError` if `offset_vec is None` or `offset_vec.shape[-1] != self.offset_dim`; expands `offset_vec` to `(B, T, offset_dim)` (matching `prev_hidden` dtype/device), concatenates `[h_norm, e_norm, o_exp]` → `self.proj(fused)`.
  - When `self.offset_dim == 0`: exact existing `2D -> D` behavior.
- `forward(..., offset_cond: Tensor | None = None, return_aux: bool = False) -> Tensor | tuple[Tensor, Tensor]`:
  - When `self.offset_dim > 0`: passes `offset_vec` into `fuse_inputs` and does NOT add `offset_vec` to `anchor`.
  - When `self.offset_dim == 0`: existing `anchor + offset_vec` behavior.
  - In `_run_elr_loops`: if `offset_cond is not None`, sets `c_i = c_i + offset_cond`.
  - When `self.use_moe`: tracks per-layer averaged `expert_load` across loops in `self.last_expert_loads: list[Tensor]` (length `self.num_layers`) and mean scalar `seq_aux_loss` across loops/layers. Returns `(out, aux_loss)` when `return_aux=True and self.use_moe`; otherwise returns `out` (`Tensor`).

### 2.4 `src/helion/nn/blocks/heads/deepseek_mtp_head.py` (MUST stay `<= 200` lines)
- Adds optional arguments:
  - `offset_dim: int = 0`, `offset_emb_dim: int = 128`, `use_moe: bool = False`, `num_routed_experts: int = 8`, `num_shared_experts: int = 1`, `top_k: int = 2`, `expert_hidden_dim: int = 1024`.
- `_init_conditioning`:
  - When `self.share_weights and self.offset_dim > 0`: `self.offset_embed = OffsetConditioner(offset_dim=self.offset_dim, d_cond=self.d_cond, emb_dim=self.offset_emb_dim, norm_eps=self.norm_eps)` (keeps attribute name `offset_embed` for automatic `"embed"` skip-tag matching in FP8 and Muon8Bit!).
  - Otherwise keeps existing `nn.Embedding` behavior.
- Passes `moe_max_loops=max(self.loop_counts)` when constructing stages.
- Stores `self.last_aux_loss: Tensor | None = None` and `self.last_expert_loads: list[Tensor] = []`.
- `_run_stage`: when `self.use_moe`, calls stage with `return_aux=True` and returns `(hidden, aux)` directly through `checkpoint(..., use_reentrant=False)` so `aux` keeps autograd gradients.
- `forward`: averages `stage_aux` across offsets into `self.last_aux_loss` and per-layer `expert_load` across offsets into `self.last_expert_loads`; still returns `dict[int, Tensor]`.

### 2.5 `src/helion/core/nodes/graph_module.py` & `src/helion/training/engine/step_runner.py`
- `GraphModule.forward`: when `hasattr(self, "deepseek_mtp")`:
  - Appends each tensor in `self.deepseek_mtp.last_expert_loads` (if non-empty) to `self.diagnostics.expert_load`.
  - When `getattr(self.deepseek_mtp, "last_aux_loss", None) is not None`, sets `out["mtp_aux_loss"] = self.deepseek_mtp.last_aux_loss` (both `skip_lm_head` and standard return paths; never added when `None` so non-MoE outputs stay bit-exact).
- `StepRunner._micro_step`: when `out.get("mtp_aux_loss") is not None`, adds `out["mtp_aux_loss"]` into `aux_moe` (initializing `aux_moe = out["mtp_aux_loss"]` when trunk has no MoE aux loss), so `moe_aux_coeff > 0` applies `self.moe_loss(aux_moe)["loss"]`.

### 2.6 `src/helion/training/engine/deepseek_mtp_config.py` & `deepseek_mtp_attacher.py`
- `DeepSeekMtpVariant = Literal["chained", "looped", "elr_looped", "elr_chained", "elr_looped_moe"]`.
- New optional fields on `DeepSeekMtpConfig`:
  - `offset_dim: int | None = None`
  - `offset_emb_dim: int = 128`
  - `num_routed_experts: int | None = None`
  - `num_shared_experts: int | None = None`
  - `top_k: int | None = None`
  - `expert_hidden_dim: int | None = None`
- Methods:
  - `is_shared_weights()` -> `True` for `("looped", "elr_looped", "elr_looped_moe")`.
  - `uses_elr()` -> `True` for `("elr_looped", "elr_chained", "elr_looped_moe")`.
  - `uses_moe()` -> `True` for `"elr_looped_moe"`.
  - `resolved_offset_dim()` -> `self.offset_dim` if set else (`512` if `uses_moe()` else `0`).
  - `resolved_num_routed_experts()` -> `self.num_routed_experts` if set else `8`.
  - `resolved_num_shared_experts()` -> `self.num_shared_experts` if set else `1`.
  - `resolved_top_k()` -> `self.top_k` if set else `2`.
  - `resolved_expert_hidden_dim()` -> `self.expert_hidden_dim` if set else `1024`.
- Validators: reject bools on all new int fields; `offset_dim >= 0`; `offset_emb_dim >= 2` and even; `num_routed_experts >= 1`; `num_shared_experts >= 0`; `1 <= top_k <= resolved_num_routed_experts()`; `expert_hidden_dim >= 1`.
- `DeepSeekMtpAttacher._build_mtp_head`: passes `offset_dim`, `offset_emb_dim`, `use_moe`, `num_routed_experts`, `num_shared_experts`, `top_k`, `expert_hidden_dim` to `DeepSeekMtpHead`.

### 2.7 `src/helion/training/checkpointing/stage_init_loader.py` + `TrainConfig` + `cli/train.py` + `trainer.py`
- `TrainConfig` (MUST stay `<= 200` lines):
  - Adds `init_from_hf_path: str | None = None` and `init_restore_loader: bool = False`.
  - Rejects `init_from_hf_path` combined with `resume_from` (`ValueError`).
  - When `hf_sync.enabled` and `init_from_hf_path is not None`: computes `resolved_push = hf_sync.path_in_repo or Path(output_dir).name` and raises `ValueError` if `init_from_hf_path.strip("/") == resolved_push.strip("/")`.
- `StageInitLoader`:
  - `pull_hf_init(output_dir, hf_sync, source_path_in_repo) -> Path | None`: downloads only `latest.pt` and `dataloader_state.json` (NOT `tb/**`) from `hf_sync.repo_id` / `source_path_in_repo` into `<output_dir>/_init_source/` (never creating `<output_dir>/latest.pt`). Returns `<output_dir>/_init_source/latest.pt` if present, else `None`. Logs warnings via `loguru` and returns `None` on missing `repo_id`, missing remote checkpoint, or download failure.
  - `load_loader_state(init_path) -> dict[str, Any] | None`: reads `DataloaderStateStore(Path(init_path).parent).load()` first via `to_loader_state(...)`; falls back to `torch.load(init_path, map_location="cpu", weights_only=False).get("loader")`.
  - `seed_rolling_cache(init_path, cache_dir, seq_len) -> bool`: if `RollingManifest(cache_dir).load_entries()` is empty AND `loader_state` contains non-empty `producer_state`, calls `RollingTokenDataset(cache_dir, seq_len=seq_len + 1).restore_producer_state(producer_state)` and returns `True`; otherwise returns `False`.
  - `restore_loader(train_loader, init_path, rebased_fresh_cache=False) -> bool`: calls `load_loader_state(init_path)`; returns `False` if `None`; if `rebased_fresh_cache` is `True`, sets `loader_state["step"] = 0` (preserving `epoch` and `producer_state`) before `train_loader.load_state_dict(loader_state)`; otherwise passes full `loader_state` verbatim. Returns `True`.
- `cli/train.py` resolution priority:
  1. Explicit `cfg.resume_from` or `cfg.init_from`.
  2. Local Stage 2 checkpoint: if `cfg.auto_resume` and `(Path(cfg.output_dir) / "latest.pt").is_file()`, leave alone so `Trainer` resumes Stage 2 locally.
  3. Remote Stage 2 checkpoint: else if `cfg.auto_resume_from_hf`, try `HfCheckpointPuller(cfg.output_dir, cfg.hf_sync).pull_latest()`; if found, set `resume_from` (if all keys match) or `init_from`.
  4. Stage 1 HF seed: else if `cfg.init_from_hf_path`, call `StageInitLoader.pull_hf_init(cfg.output_dir, cfg.hf_sync, cfg.init_from_hf_path)`; if found, set `init_from = str(pulled)` and `init_from_hf_path = None`.
  - Before spawning `RollingProducer`: if `cfg.init_from and cfg.init_restore_loader`, call `rebased_fresh = StageInitLoader.seed_rolling_cache(cfg.init_from, cfg.train_cache_dir, cfg.seq_len)` and attach `train_loader._helion_rebased_fresh_cache = rebased_fresh`.
- `trainer.py` `_init_from_checkpoint`:
  - After `PartialCheckpointLoader.load_from_file(...)` and `NewParamWarmupScheduler`, if `self.config.init_restore_loader`: calls `StageInitLoader.restore_loader(self.train_loader, init_path, rebased_fresh_cache=bool(getattr(self.train_loader, "_helion_rebased_fresh_cache", False)))`.

### 2.8 New 7B YAML Configs
- `configs/models/helion_7b_mtp/dense_looped_k1_8_mtp_elr_looped_moe.yaml`
- `configs/training/pretrain/helion_7b_mtp/dense_looped_k1_8_fp8_rtx6000_mtp_elr_looped_moe.yaml`:
  - `output_dir` / `output_root`: `outputs/runs/pretrain/helion_7b_dense_looped_k1_8_fp8_rtx6000_mtp_elr_looped_moe`
  - `init_from_hf_path`: `helion_7b_dense_looped_k1_8_fp8_rtx6000`
  - `init_restore_loader`: `true`
  - `new_param_warmup_steps`: `500`
  - `auto_resume`: `true`, `auto_resume_from_hf`: `true`, `resume_from`: `null`, `init_from`: `null`
  - `use_mixed_depth_loops`: `true`, `mixed_depth_mode`: `warmup_then_sample`, `mixed_depth_warmup_fraction`: `0.0`, `mixed_depth_warmup_steps`: `0`, `mixed_depth_loop_choices`: `[2, 4, 6, 8]`, `ensure_these_k_everystep`: `[1]`
  - `loop_depth_loss_weight`: `enabled: true`, `mode: proportional`, `base_weight: 1.0`, `step_increment: 0.10`, `max_bonus: 0.80`, `normalize_across_step: false`, `scale_aux_losses: false`, `scale_mtp_loss: true`
  - `router_bias_rate`: `0.001`, `moe_aux_coeff`: `0.001`
  - `mtp`: `variant: elr_looped_moe`, `num_offsets: 4`, `num_layers_per_stage: 2`, `loop_counts: [2, 3, 4, 5]`, `offset_dim: 512`, `offset_emb_dim: 128`, `num_routed_experts: 8`, `num_shared_experts: 1`, `top_k: 2`, `expert_hidden_dim: 1024`, `loss_coeff: 0.3`, `d_cond: 256`, `low_rank: 256`, `entry_shift: true`, `loop1_scale: 1.0`

### 2.9 Post-Summary Checkpoint Weight Match Logging (`ModelSummaryLogger` + `Trainer`)
- `src/helion/logging_utils/model_summary_logger.py`:
  - Private helper `_group_by_prefix(keys: Sequence[str]) -> dict[str, int]` counting keys by top-level module prefix (`k.split(".", 1)[0]`).
  - `@classmethod def log_checkpoint_match(cls, summary: Mapping[str, Any]) -> None`:
    - Reads `mode` (default `"checkpoint"`), `path` (default `""`), `matched`, `missing`, `shape_mismatch`, `unexpected`.
    - Computes `total_ckpt = len(matched) + len(shape_mismatch) + len(unexpected)` and `total_model = len(matched) + len(missing) + len(shape_mismatch)`.
    - When `not unexpected and not shape_mismatch`: logs `INFO` containing `Checkpoint weight check ({mode} from '{path}'): ALL {len(matched)}/{total_ckpt} checkpoint weights matched into model ({len(matched)}/{total_model} model keys loaded; {len(missing)} new/missing, 0 shape_mismatch, 0 unexpected).`
    - When `unexpected` or `shape_mismatch` is non-empty: logs `WARNING` containing `Checkpoint weight check ({mode} from '{path}'): UNMATCHED CHECKPOINT WEIGHTS DETECTED! matched={len(matched)}/{total_ckpt} checkpoint keys, shape_mismatch={len(shape_mismatch)}, unexpected={len(unexpected)}, missing_model_keys={len(missing)}.`, plus per-category `WARNING` lines with `by_module={_group_by_prefix(...)}` and up to 20 sample key names (noting `... (+N more)` when truncated).
    - Whenever `missing` is non-empty: logs `WARNING` listing `len(missing)` model weight(s) not present in checkpoint (initialized fresh), `by_module={_group_by_prefix(missing)}`, and up to 20 sample key names (noting `... (+N more)` when truncated).
- `src/helion/training/engine/trainer.py`:
  - Initializes `self._checkpoint_load_summary: dict[str, Any] | None = None` in `Trainer.__init__`.
  - Records `self._checkpoint_load_summary = {"mode": "init_from", "path": str(init_path), **report}` in `_init_from_checkpoint`.
  - Records `self._checkpoint_load_summary = {"mode": "resume_from", "path": str(resume_path), "matched": sorted(self.model.state_dict().keys()), "missing": [], "shape_mismatch": [], "unexpected": []}` in `_restore`.
  - Immediately after `ModelSummaryLogger.log_startup(self.model, self.config)` in `Trainer.train()`, calls `ModelSummaryLogger.log_checkpoint_match(self._checkpoint_load_summary)` if non-None.

### 2.10 Live-Pod HF Continuation UX, Fail-Fast, and Audit Bug Fixes
1. **Fast, non-misleading HF pull & fail-fast Stage 1 seed:**
   - `HfCheckpointPuller.pull_latest()` uses `api.file_exists(self.config.repo_id, f"{prefix}latest.pt", repo_type="model")` when available (falling back to `api.list_repo_files` only if `file_exists` is absent), and logs `"No remote checkpoint found at {repo_id}/{remote_ckpt} (no existing run checkpoint to resume)."` (no `"starting fresh"` wording).
   - `StageInitLoader.pull_hf_init()` logs `INFO` before `file_exists` (`"Checking Stage 1 init checkpoint at {repo_id}/{remote_ckpt}..."`) and before `snapshot_download` (`"Downloading Stage 1 init checkpoint from {repo_id}/{source_path} (latest.pt, dataloader_state.json) into {init_dir}..."`), and removes misleading `"starting fresh"` / `"(continuing without Stage 1 init)"` wording in warnings while still returning `None` on missing/error.
   - `cli/train.py` `_resolve_checkpoint_source()`: when `cfg.init_from_hf_path` is set and `StageInitLoader.pull_hf_init(...)` returns `None`, raises `FileNotFoundError` naming `repo_id`, `init_from_hf_path`, and `HF_TOKEN`.
2. **Mutual-exclusion hygiene & local Stage 2 resolution (`cli/train.py`):**
   - Clears `"init_from_hf_path": None` whenever `resume_from` or `init_from` is already set, overridden via CLI (`--resume`/`--init-from`), resolved from local `output_dir/latest.pt` (`auto_resume=True` -> sets `resume_from: str(local_latest), init_from_hf_path: None`), or resolved from remote Stage 2 HF (`auto_resume_from_hf=True`).
3. **Fresh-pod Stage 2 crash-recovery dataloader seeding & rebase (`cli/train.py` + `trainer.py`):**
   - `_seed_rolling_cache_from_checkpoint(cfg) -> bool` delegates to `StageInitLoader.seed_rolling_cache(cfg.resume_from, cfg.train_cache_dir, cfg.seq_len)` (checks `manifest.jsonl` via `RollingManifest`, prefers sibling `dataloader_state.json` over full `torch.load`, returns `rebased_fresh`).
   - `_build_rolling_train_loader` propagates `rebased_fresh` from both `_seed_rolling_cache_from_checkpoint` and `init_from` seeding onto `loader._helion_rebased_fresh_cache`.
   - `Trainer._restore` checks `bool(getattr(self.train_loader, "_helion_rebased_fresh_cache", False))` and rebases `state["step"] = 0` (logging `INFO`) when restoring from sidecar or `ckpt["loader"]`.
4. **Blackwell MXFP8/FP8 routed-MoE padding & dynamic compile (`deepseek_moe.py` + `compile_targets.py`):**
   - `DeepSeekMoE` detects if a routed expert contains any module whose `type(mod).__name__ in ("Float8Linear", "MXLinear")`. When true and `m % 32 != 0`, zero-pads `expert_in` along dim 0 to the next multiple of `32` via `F.pad(expert_in, (0, 0, 0, pad))`, runs `expert(expert_in)`, and slices `[:m]`. Non-FP8 experts run completely unchanged.
   - `CompileTargets.compile_leaves` calls `mod.compile(dynamic=True)` when `".routed_experts." in fqn` (instead of static `mod.compile()`).
5. **Release live autograd graph attributes after step/backward (`deepseek_mtp_stage.py` + `step_runner.py`):**
   - `DeepSeekMtpStage.forward` clears `layer.last_seq_aux_loss = None` for all `layer in self.layers` inside its `finally:` block (preserving direct `DeepSeekMtpLayer(...)` callers).
   - `StepRunner._micro_step` clears `mtp_mod.last_aux_loss = None` right after `.backward()` (preserving direct `DeepSeekMtpHead(...)` callers).
6. **Ignore frozen parameters in `Fp8Diagnostics._measure_group` (`fp8_diagnostics.py`):**
   - Still checks weight finiteness & `max_abs_w` on all FP8 weights, but skips gradient checks (`zero_g`, `dead`, `max_g`, `nf_g`) and gradient denominator (`with_grad_w`) when `not w.requires_grad`.

### 2.11 Round-2 Pre-Flight Audit Fixes (`fixer-nn`, `fixer-train`, `fixer-io`)
1. **NN Precision, SWA Defense-in-Depth, Per-Loop MTP Checkpointing & Cache Keys (`fixer-nn`):**
   - `RMSNorm.forward` (`rms_norm.py`): multiplies in FP32 (`(x_fp32 * inv_rms) * self.weight.float()`) and casts back to `tokens.dtype`, preventing BF16→FP32 promotion under `pure_bf16=False` that silently bypassed FA4/FA2/Flash-SDP and doubled residual activation memory.
   - `SlidingWindowAttention.forward` (`sliding_window_attention.py`): constructs the causal sliding-window `attn_mask` whenever SDPA fallback will run (including `backend in ("fa4", "fa2")` with non-BF16/FP16 `query.dtype`), ensuring `window_size` is never dropped.
   - `DeepSeekMtpHead` & `DeepSeekMtpStage` (`deepseek_mtp_head.py`, `deepseek_mtp_stage.py`): propagates `use_gradient_checkpointing` into stages and checkpoints per loop when `num_loops > 1` (whole-stage only for `num_loops == 1`), eliminating ~25–35 GiB recompute OOM on 96 GB GPUs at `k=8` while keeping `stage_aux` grads and `last_expert_loads` exact.
   - `OffsetConditioner` & `LoopConditioner` (`offset_conditioner.py`, `loop_conditioner.py`): includes active autocast dtype in `_cache` / `_cond_cache` keys so eval/no-grad calls across autocast and non-autocast modes never collide.
   - Stage 2 7B YAML (`dense_looped_k1_8_fp8_rtx6000_mtp_elr_looped_moe.yaml`): sets `checkpoint_every_n_layers: 2` (from `4`) for 96 GB VRAM headroom at `k=8`.
2. **Diagnostics Recompute/Mixed-Depth Safety, Validation Autocast & Compile Targets (`fixer-train`):**
   - `GraphDiagnostics`, `GraphModule`, `SegmentCheckpointer`, `StepRunner`: adds `collect_diagnostics` gating on `GraphDiagnostics` (skipping expensive FP32 scalar/attention stats when disabled while retaining `expert_load` for router bias updates), returns shallow list copies from `to_dict()`, suppresses duplicate `diagnostics.record()` calls during backward checkpoint recomputation, wires `GraphModule` into `StepRunner._set_diagnostics`, and aggregates with `min(len(s) for s in seqs)` in `_agg_layer_scalars`/`_agg_expert_loads` so mixed-depth microbatches (`k=1` + `k in {2,4,6,8}`) never raise `IndexError`.
   - `Validator._eval_batch` (`validator.py`): executes `self._fused_mtp(...)` inside `with _autocast_ctx(dev, precision):` so BF16 `mtp_hidden_states` against FP32 `lm_head.weight` never triggers a dtype mismatch.
   - `CompileTargets.compile_leaves` (`compile_targets.py`): checks `".routed_experts." in f".{fqn}."` so root-level `DeepSeekMoE` modules also compile with `dynamic=True`.
3. **Checkpoint Memory Safety, Validation Domain/Cache Guards, HF Caching & Launch Script (`fixer-io`):**
   - `cli/train.py`, `partial_checkpoint_loader.py`, `trainer.py`: uses `torch.load(..., map_location="cpu", weights_only=True, mmap=True)` (with non-`mmap` fallback on `TypeError`/`RuntimeError`) in `_should_resume_hf_checkpoint` and `PartialCheckpointLoader.load_from_file(..., map_location="cpu")`, and loads checkpoints on `"cpu"` in `Trainer._init_from_checkpoint` and `Trainer._restore` (verified `Muon8Bit`, `AdamW8Bit`, and `Optimizer.load_state_dict` move state tensors cleanly to `param.device`), eliminating ~65–70 GB CPU RAM OOM and ~36 GB transient CUDA VRAM spikes.
   - `trainer.py`, `cli/train.py`: infers `Trainer.domain_names` with fallback to `val_loader` so `val/domain_loss/{english,code,math}` matches `best_metrics` under `RollingBatchLoader`; checks `(val_dir / "manifest.json").is_file()` before opening `PackedTokenDataset`, warns when `use_rolling_cache=True` has no packed `pretrain_val/manifest.json`, and `.strip("/")`-normalizes `cfg.init_from_hf_path` in `FileNotFoundError`.
   - `trainer.py`, `stage_init_loader.py`, `hf_checkpoint_puller.py`, `scripts/fp8_7B_looped_mtp_elr_moe_continue.sh`: deduplicates `Trainer._restore` loader rebase (`<= 40` lines); reuses existing `_init_source/latest.pt` in `StageInitLoader.pull_hf_init`, tries `weights_only=True, mmap=True` first in `load_loader_state`, and logs `"checkpoint producer_state"` in `seed_rolling_cache`; `.strip("/")`-normalizes `HfCheckpointPuller.path_in_repo` and stages/moves files cleanly when `path_in_repo != output_dir.name`; installs `packaging wheel setuptools ninja` before SM120 CUDA 12 FA4 `--no-build-isolation` and soft-checks `MXLinearConfig` in the launch pre-check.

### 2.12 Round-3 MTP Rolling Dataloader & Combined Looped + MTP + MoE Metrics Fixes
1. **Rolling Pretrain Dataloader EOS, Stride Alignment & MTP `seq_len` Guard (`fixer-io`):**
   - `HelionTokenizer` (`helion_tokenizer.py`) & `_run_rolling_producer` (`cli/train.py`): adds `@property` accessors `eos_id` and `pad_id` delegating to `self.special_tokens` and reads `tok.special_tokens.eos_id` directly in `_run_rolling_producer`, fixing the silent `eos_id=None` bug that omitted `<|endoftext|>` between documents in both Phase 1 and Phase 2 rolling streams.
   - `configs/data/mixes/wsd_pretrain.yaml` & `cli/train.py`: sets `interleave_unit_tokens: 8193` (matching `RollingTokenDataset`'s `seq_len + 1 = 8193` window stride) and passes `cfg.seq_len` into `_run_rolling_producer` to bump `streamer.interleave_unit_tokens` from `seq_len` to `seq_len + 1` before building Phase 1/2 sources, eliminating mid-sequence cross-source splicing.
   - `TrainConfig._require_stop_criterion` (`train_config.py`): rejects `self.mtp is not None and self.seq_len < 2` with `ValueError` so MTP offsets always have at least one valid supervised step.
2. **Exact Per-Loop (`k=1..8`) + MTP + MoE Metrics & Diagnostics (`fixer-train`, `fixer-nn`):**
   - `StepRunner` (`step_runner.py`): wraps `self.fused_mtp_loss(...)` in `torch.no_grad()` when `mtp_coeff == 0.0`, records per-microbatch `num_loops`, packs raw `aux_moe` into `packed_items` (zero extra GPU syncs), and emits `per_loop_nll`, `per_loop_mtp_loss`, and `moe_aux_loss` in `batch_outputs`.
   - `GraphDiagnostics` / `ElrLoopRunner` / `GraphModule`: records detached FP32 `loop_act_rms` and `loop_state_delta_norm` on diagnostic steps (`collect_diagnostics=True`, forward-only), reviving `LoopHealthProbe` with zero overhead on non-diagnostic steps.
   - `PerplexityByLoop` (`perplexity_by_loop.py`), `ExpertLoad` (`expert_load.py`), & `LoopHealth` (`metrics/diagnostics/loop_health.py`, registered as `loop_health`): consumes `per_loop_nll` for exact `perplexity/k{k}`, `loss_ce/k{k}`, `loop/k1_minus_kmax_loss`, and `loop/kmax_over_k1_ppl` (eliminating fractional-depth phantom `k3`/`k5` buckets); extends `expert_load` with `entropy_norm`, `min_share`, `max_share`, and `moe/aux_loss`; ingests `LoopHealthProbe` fields plus `mtp/loss_by_loop/k{k}` and `mtp/ppl_by_loop/k{k}` in `LoopHealth`.
   - `Validator.evaluate_all_loops` (`validator.py`), `metric_direction.py`, & `configs/metrics/pretrain.yaml`: emits `val/loop_gain/k1_minus_kmax_loss` and `val/loop_gain/kmax_over_k1_ppl`, fixes TensorBoard directionality tags (`loop_depth_loss_weight/*` -> `[NA]`, `k1_minus_kmax_loss` / `entropy_norm` -> `[higher_better]`, `kmax_over_k1_ppl` / `loop/is_blowing_up` / `dead_grad_count` -> `[lower_better]`), promotes `expert_load` and `tokens_seen` to console + TB, and enables `loop_health` in `pretrain.yaml`.

### 2.13 Fast Fresh-Pod Rolling Resume Fixes
1. **Consumer-Frontier Scaling for Over-Buffered Checkpoints (`stage_init_loader.py`, `cli/train.py`, Stage 2 YAML):**
   - `StageInitLoader.seed_rolling_cache(..., batch_size=None)` adds `_rebase_overbuffered_state`: when `emitted_total > int(consumed_tokens * 2.0)` (with `consumed_tokens = loader_step * batch_size * (seq_len + 1)`), scales `emitted_total` down to `min(emitted_total, math.ceil(consumed_tokens * 1.25))` (conservative `1.25x` safety margin covering light pre-yield filter attrition without repeating Stage 1 tokens), scales `emitted_by_source` via `round`, resets `repeats_by_source` entries to `0`, scales `docs_consumed_by_source` and `raw_rows_by_source` (when present) via `math.ceil` (never under-skipping), and logs `INFO` with token/doc counts.
   - Multi-pod rewind guard: `RollingTokenDataset._snapshot_for_step` tags per-shard consumer-accurate exports with `"consumer_accurate": True`, and `StageInitLoader._rebase_overbuffered_state` skips scaling whenever `wrapped.get("consumer_accurate")` or `wrapped.get("phase1_done")` is truthy so legacy pre-2.13 over-buffered checkpoints scale once on Pod #1 while Section 2.13 checkpoints never rewind cumulative offsets across Pod #2..#N.
   - `cli/train.py` passes `batch_size=cfg.batch_size` to `StageInitLoader.seed_rolling_cache` on both `resume_from` and `init_from` paths and promotes `_run_rolling_producer`'s stderr logger to `INFO` so fast-skip and shard-0 progress logs are visible.
   - Stage 2 7B YAML (`dense_looped_k1_8_fp8_rtx6000_mtp_elr_looped_moe.yaml`) lowers `rolling_budget_gb: 70.0` -> `8.0` (~4B tokens / ~60K steps lookahead) to bound producer lookahead.
2. **Per-Shard Consumer-Accurate Snapshots, Raw-Row Tracking & Fast-Skip Pushdown (`rolling_producer.py`, `rolling_token_dataset.py`, `rolling_batch_loader.py`):**
   - `RollingProducer._flush_shard` embeds an `interleave_state` snapshot (including `raw_rows_by_source`) + `state_filename` in each `manifest.jsonl` entry and logs `INFO` on shard `0` (trainer unblocked) and every 25 shards.
   - `RollingTokenDataset.export_producer_state(step=...)` selects the manifest snapshot at the consumer's exact `token_pos = step * batch_size * seq_len` (wired from `RollingBatchLoader.state_dict()`), gating `phase1_done=True` strictly on `state_name == "interleave_state_cooldown.json"` so Phase 1 checkpoints never skip Phase 1 on resume.
   - `RollingProducer._produce_sequence_interleaved` tracks exact `raw_rows_by_source` via source `get_raw_rows()` and pushes `raw_skip` directly into `sources[i](temp_dir, skip_docs=raw_skip)` when `supports_fast_skip=True`; for legacy checkpoints lacking `raw_rows_by_source`, falls back to exact `itertools.islice` on small filtered sources (`has_filters` and `skip_docs <= 2_000`) to avoid repeating tokens.
3. **Parquet Footer Shard Skipping, Leak-Free Raw-Row Splitting & Fast JSONL Fallback (`parquet_shard_skipper.py`, `datasets/__init__.py`, `hf_text_dataset.py`, `weighted_dataset_streamer.py`, `full_dataset_streamer.py`, `pretrain_preparer.py`):**
   - `ParquetShardSkipper.resolve` (re-exported in `helion.data.datasets.__init__`) inspects only Parquet footer `metadata.num_rows` via `HfFileSystem` + `pyarrow.parquet.ParquetFile` (using newline-anchored YAML front-matter parsing and `.parquet`-filtered globbing) to skip whole shards in O(shards) before streaming remaining `hf://datasets/...` URIs.
   - `HfTextDataset.__iter__` uses `ParquetShardSkipper` when `skip_rows > 0`, logs `INFO` skip progress every 50,000 rows, and avoids full `json.loads` on valid skipped lines in `_iter_jsonl_fallback`.
   - `FullDatasetStreamer`, `WeightedDatasetStreamer`, and `PretrainPreparer` hash train/val and phase membership using raw HF row indices (`rows_consumed - 1` when present, else `doc_index`), preserving 100% leak-free train/val split invariance under fast-skipping, while propagating `skip_docs`, `supports_fast_skip`, `get_raw_rows`, and `has_filters`.
