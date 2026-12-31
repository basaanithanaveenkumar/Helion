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
