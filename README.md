# PyTorch & Distributed Training Quickstart

A comprehensive, executable guide to PyTorch and multi-GPU distributed training,
designed to run on **Databricks Serverless GPU Compute** with **8x NVIDIA H100 SXM** GPUs.

## Getting Started

1. Import `torch_quickstart.py` into your Databricks workspace.
2. Attach a cluster with **Serverless GPU Compute** (1 node, 8x H100).
3. Run cells top-to-bottom. Each section is self-contained with explanations and code.

The notebook uses Databricks Runtime ML, which comes with PyTorch, NCCL, and
torchvision pre-installed.

---

## Concepts Covered

### Part 1 -- PyTorch Fundamentals

#### 1. Tensors

Tensors are PyTorch's core data structure -- multi-dimensional arrays similar to
NumPy's `ndarray` but with two additional capabilities: they can live on GPUs for
hardware-accelerated computation, and they integrate with PyTorch's automatic
differentiation engine.

Key topics:

- **Creation** -- `torch.tensor`, `zeros`, `ones`, `randn`, `arange`, `linspace`,
  `eye`, `empty`, `full`, and `from_numpy` (zero-copy from NumPy).
- **Properties** -- `shape`, `dtype`, `device`, `ndim`, `numel()`, `stride()`,
  and `is_contiguous()`.
- **Operations** -- element-wise arithmetic (`+`, `*`, `**`), matrix multiplication
  (`@`, `matmul`, `mm`), in-place operations (suffix `_`), and reductions (`sum`,
  `mean`, `max`, `argmax`) along arbitrary dimensions.
- **Reshaping** -- `view` (shares memory), `reshape` (may copy), `unsqueeze`,
  `squeeze`, `permute`, and `.T` for transpose.
- **Indexing** -- standard slicing, fancy indexing with integer arrays, and boolean
  masking.
- **Broadcasting** -- dimensions are aligned from the right; size-1 dimensions
  expand automatically.
- **GPU placement** -- `.to("cuda")`, `.cuda()`, and creating tensors directly on
  a device. GPU operations are asynchronous; use `torch.cuda.synchronize()` for
  accurate timing.
- **Type casting** -- `.half()` (FP16), `.bfloat16()` (BF16, preferred on H100),
  `.float()` (FP32).

#### 2. Automatic Differentiation (Autograd)

Autograd records a directed acyclic graph (DAG) of operations on tensors that have
`requires_grad=True`. Calling `.backward()` on a scalar output traverses this graph
in reverse to compute gradients via the chain rule.

Key topics:

- **`requires_grad`** -- tells PyTorch to track operations for gradient computation.
- **`backward()` and `.grad`** -- computes and stores gradients on leaf tensors.
- **Gradient accumulation** -- gradients are summed by default across multiple
  `.backward()` calls. You must call `.grad.zero_()` (or `optimizer.zero_grad()`)
  between optimization steps.
- **`torch.no_grad()`** -- context manager that disables gradient tracking. Used
  during inference and metric computation to save memory and computation.
- **`detach()`** -- returns a tensor that shares data but is detached from the
  computation graph.
- **`retain_graph`** -- prevents the graph from being freed after `.backward()`,
  allowing multiple backward passes through the same graph.
- **Higher-order gradients** -- `torch.autograd.grad` with `create_graph=True`
  lets you compute second (and higher) derivatives.

#### 3. nn.Module and Building Blocks

`torch.nn.Module` is the base class for every neural network component in PyTorch.
You subclass it and define two methods: `__init__` (declare layers and parameters)
and `forward` (define the computation).

Key topics:

- **Common layers** -- `nn.Linear`, `nn.Conv2d`, `nn.BatchNorm2d`, `nn.LayerNorm`,
  `nn.Dropout`, activation functions (`nn.ReLU`, `nn.GELU`).
- **Custom modules** -- subclassing `nn.Module` to build arbitrarily complex
  architectures.
- **Container modules** -- `nn.Sequential` (ordered pipeline), `nn.ModuleList`
  (indexed list), `nn.ModuleDict` (named dictionary). These ensure child modules
  are properly registered for parameter tracking and device movement.
- **Parameter inspection** -- `model.parameters()`, `model.named_parameters()`,
  and parameter counting.
- **Buffers vs. parameters** -- `register_buffer` stores tensors that are part of
  the module state (saved in `state_dict`, moved with `.to()`) but are not
  optimized (no gradient).
- **Hooks** -- `register_forward_hook` and `register_backward_hook` let you inspect
  or modify inputs, outputs, and gradients without changing the module code. Useful
  for debugging and feature extraction.

#### 4. Loss Functions and Optimizers

A loss function measures the distance between predictions and targets. An optimizer
updates model parameters to minimize that loss.

Key topics:

- **Loss functions** -- `CrossEntropyLoss` (multi-class classification, expects raw
  logits), `MSELoss` (regression), `BCEWithLogitsLoss` (binary/multi-label), `L1Loss`
  (mean absolute error).
- **Optimizers** -- `SGD` with momentum, `Adam` (adaptive per-parameter learning
  rates), `AdamW` (decoupled weight decay, standard choice for Transformers).
- **Per-parameter groups** -- different learning rates or weight decay for different
  parts of the model (e.g., lower LR for pretrained layers).
- **Learning rate schedulers** -- `StepLR` (decay by gamma every N epochs),
  `CosineAnnealingLR` (smooth cosine decay), `OneCycleLR` (ramp up then down,
  called per batch).
- **Gradient clipping** -- `clip_grad_norm_` caps the global gradient norm to
  prevent exploding gradients. Essential for RNNs and Transformers.

#### 5. Data Loading Pipeline

PyTorch decouples data access from batching and parallelism through two abstractions.

Key topics:

- **`Dataset`** -- a map-style dataset that defines `__len__` and `__getitem__`.
  You subclass it to load your specific data format.
- **`DataLoader`** -- wraps a `Dataset` and handles batching, shuffling,
  multi-process loading (`num_workers`), and `pin_memory` (page-locked memory for
  faster CPU-to-GPU transfer).
- **`drop_last`** -- drops the incomplete final batch, which is important for
  BatchNorm and distributed training where all ranks need the same batch count.
- **Transforms** -- `torchvision.transforms` provides composable image
  preprocessing pipelines (resize, crop, flip, normalize).

#### 6. The Training Loop

PyTorch gives you explicit control over the training loop rather than hiding it
behind a `.fit()` method. The core pattern per batch is:
`zero_grad -> forward -> loss -> backward -> step`.

Key topics:

- **`model.train()` / `model.eval()`** -- toggles training-specific behavior
  (dropout, batchnorm running stats).
- **Validation loop** -- runs under `torch.no_grad()` to skip gradient computation.
- **Metric tracking** -- computing loss and accuracy per epoch for both training
  and validation sets.
- **End-to-end example** -- the notebook trains a complete MLP on synthetic data
  with train/val splits, AdamW optimizer, and cosine LR scheduling.

#### 7. GPU Training and Mixed Precision

Mixed precision uses lower-precision floats (FP16 or BF16) for forward and backward
passes while maintaining a master copy of weights in FP32. This yields roughly 2x
speedup from Tensor Cores and 50% memory savings on activations.

Key topics:

- **Device management** -- the device-agnostic pattern
  `device = torch.device("cuda" if ... else "cpu")` and moving models/data
  with `.to(device)`.
- **`torch.amp.autocast`** -- context manager that automatically casts operations
  to the specified lower precision.
- **BF16 vs FP16** -- BF16 has the same exponent range as FP32, which avoids
  overflow/underflow issues. On H100 GPUs with native BF16 Tensor Cores, BF16 is
  preferred and does not require `GradScaler`.
- **`GradScaler`** -- scales the loss to prevent gradient underflow when using FP16.
  Not needed with BF16.
- **Memory profiling** -- `torch.cuda.memory_allocated()`,
  `torch.cuda.max_memory_allocated()`, and `torch.cuda.memory_summary()`.

#### 8. torch.compile

Introduced in PyTorch 2.0, `torch.compile` uses TorchDynamo (Python bytecode
analysis) and TorchInductor (code generation) to JIT-compile your model into
optimized fused kernels.

Key topics:

- **Modes** -- `"default"` (balanced), `"reduce-overhead"` (uses CUDA graphs for
  minimal kernel launch overhead), `"max-autotune"` (tries many kernel variants
  for maximum performance).
- **Warm-up** -- the first few forward passes trigger compilation; subsequent
  calls use the compiled code.
- **Limitations** -- dynamic control flow and certain Python constructs cause
  "graph breaks" that reduce optimization opportunities.

#### 9. Model Saving and Loading

Key topics:

- **`state_dict()`** -- a Python dictionary mapping parameter names to tensors.
  Always save `state_dict` rather than the whole model object (which uses `pickle`
  and breaks across code changes).
- **`torch.save` / `torch.load`** -- serialize and deserialize state dicts. Use
  `weights_only=True` for safe loading.
- **Full checkpoints** -- save model state, optimizer state, epoch number, and
  metrics in a single file to enable training resumption.
- **`map_location`** -- controls which device tensors are loaded onto.

---

### Part 2 -- PyTorch Distributed

#### 10. Distributed Concepts Overview

When a model or dataset is too large for a single GPU, distributed training splits
work across multiple GPUs.

**Parallelism strategies:**

| Strategy | What is split | When to use |
|---|---|---|
| Data Parallelism | Each GPU gets a different mini-batch; model is replicated | Model fits on 1 GPU, want faster throughput |
| Model Parallelism | Different layers on different GPUs | Model does NOT fit on 1 GPU |
| Pipeline Parallelism | Model partitioned into stages, micro-batches pipelined | Long sequential models |
| Tensor Parallelism | Individual layers split across GPUs | Very large layers (LLM scale) |
| FSDP | Params, gradients, and optimizer state sharded | Large models tight on GPU memory |

**Key terminology:**

- **World size** -- total number of processes (8 on our node).
- **Rank** -- unique process ID (0 to world_size - 1).
- **Local rank** -- GPU index on the current node (0 to 7).
- **Process group** -- a set of processes that communicate together.
- **Backend** -- the communication library. NCCL is standard for GPU-to-GPU
  communication and is optimized for NVLink/NVSwitch interconnects on H100 SXM
  nodes.

#### 11. Communication Primitives

`torch.distributed` provides low-level communication operations built on NCCL.
Understanding these helps you reason about what DDP and FSDP do under the hood.

**Collective operations:**

- **`broadcast`** -- one rank sends a tensor to all others.
- **`all_reduce`** -- reduce (e.g., sum) across all ranks; every rank gets the
  result. This is the core of DDP's gradient synchronization.
- **`reduce`** -- reduce across all ranks; only one designated rank gets the result.
- **`all_gather`** -- every rank sends its tensor; every rank receives all tensors.
  FSDP uses this to reconstruct full parameters before each layer's forward pass.
- **`scatter`** -- split a tensor and send one piece to each rank.
- **`reduce_scatter`** -- reduce then scatter. Each rank gets one shard of the
  reduced result. FSDP uses this for gradient synchronization.
- **`barrier`** -- blocks until all ranks reach the same point.

**Point-to-point operations:**

- **`send` / `recv`** -- blocking communication between two specific ranks.
- **`isend` / `irecv`** -- non-blocking variants that return a `Work` handle;
  call `.wait()` to synchronize.

The notebook includes a runnable demo using `torch.multiprocessing.spawn` that
exercises `broadcast`, `all_reduce`, `all_gather`, and `reduce_scatter` across
4 GPUs.

#### 12. DistributedDataParallel (DDP)

DDP is the standard approach for data-parallel training and the first tool to
reach for when you want to scale training across multiple GPUs.

How it works:

1. Each process holds a **full copy** of the model on its assigned GPU.
2. Data is sharded across processes via `DistributedSampler`.
3. Forward pass and loss computation happen independently on each GPU.
4. During `.backward()`, DDP hooks trigger **all-reduce** on gradients. This is
   overlapped with backward computation using a bucket-based strategy for efficiency.
5. Each process runs `optimizer.step()` independently. Because gradients are
   identical after all-reduce, parameters stay in sync.

Key topics:

- **`DistributedSampler`** -- ensures each GPU gets a unique, non-overlapping
  subset of the data. Call `sampler.set_epoch(epoch)` to get different shuffling
  each epoch.
- **`DDP` wrapper** -- `DistributedDataParallel(model, device_ids=[rank])`.
- **Throughput scaling** -- the notebook benchmarks single-GPU vs 8-GPU DDP and
  computes scaling efficiency.

#### 13. Fully Sharded Data Parallel (FSDP)

While DDP replicates the entire model on every GPU, FSDP *shards* parameters,
gradients, and optimizer states across GPUs -- analogous to ZeRO Stage 3 in
DeepSpeed.

Why FSDP: a 1B-parameter model in FP32 needs ~4 GB for weights and ~8 GB for
AdamW optimizer states. DDP replicates all of this on every GPU. FSDP shards
everything so each GPU holds only 1/N.

**Sharding strategies:**

| Strategy | What is sharded | Memory savings | Communication cost |
|---|---|---|---|
| `FULL_SHARD` | Params + Gradients + Optimizer | Maximum | Highest |
| `SHARD_GRAD_OP` | Gradients + Optimizer | Moderate | Lower |
| `NO_SHARD` | Nothing (equivalent to DDP) | None | Lowest |

**How it works:** before each layer's forward/backward, FSDP calls `all_gather`
to reconstruct full parameters from all shards, computes, then frees the
unsharded parameters to save memory.

Key topics:

- **Mixed precision** -- `MixedPrecision` policy with BF16 params and FP32
  reductions on H100.
- **Checkpointing** -- use `FullStateDictConfig(offload_to_cpu=True, rank0_only=True)`
  to gather the full state dict on rank 0 for saving.
- **When to use DDP vs FSDP** -- use DDP when the model fits comfortably on 1 GPU;
  use FSDP when it doesn't fit, or when you want to maximize batch size.

#### 14. Databricks TorchDistributor

`TorchDistributor` from `pyspark.ml.torch.distributor` is the Databricks-native
way to launch distributed PyTorch training. It handles:

- Setting environment variables (`MASTER_ADDR`, `MASTER_PORT`, `RANK`,
  `LOCAL_RANK`, `WORLD_SIZE`).
- Spawning one process per GPU.
- Collecting logs from all workers.

You write your training function exactly as you would for `torchrun`, and
`TorchDistributor` launches it. Use `local_mode=True` for single-node training.

The notebook demonstrates both DDP and FSDP training functions launched through
`TorchDistributor`.

#### 15. Advanced Topics

**Gradient checkpointing** (`torch.utils.checkpoint`):
Normally PyTorch stores all intermediate activations for the backward pass.
Gradient checkpointing discards them and recomputes during backward, trading
roughly 30% extra compute for 60-70% activation memory savings. Essential for
training large Transformers that would otherwise run out of memory.

**torch.compile + distributed:**
`torch.compile` works with both DDP and FSDP. The recommended pattern is to
compile the model *before* wrapping it with DDP/FSDP.

**Tensor parallelism** (`torch.distributed.tensor.parallel`):
Splits individual layers across GPUs. A linear layer `Y = XA` can have its weight
matrix `A` split by columns across N GPUs, with an `all_gather` to reassemble the
output. Key APIs: `ColwiseParallel`, `RowwiseParallel`, `parallelize_module`.

**Pipeline parallelism** (`torch.distributed.pipelining`):
Splits a model into sequential stages on different GPUs. Micro-batches are
pipelined through the stages to keep all GPUs busy. Key APIs: `pipeline`,
`PipelineStage`, `ScheduleGPipe`.

**FP8 training on H100:**
H100 GPUs have dedicated FP8 Tensor Cores delivering up to 2x the throughput of
BF16. FP8 training uses per-tensor scaling (similar to FP16's `GradScaler`) and
is typically accessed via NVIDIA's Transformer Engine library (`transformer_engine`)
or PyTorch-native `torchao.float8` (experimental).

---

## Quick Reference

| Concept | Key Takeaway |
|---|---|
| Tensors | GPU-accelerated ndarrays with autograd support |
| Autograd | Records ops in a DAG; `.backward()` computes gradients automatically |
| nn.Module | Base class for all models; define `__init__` + `forward` |
| Optimizers | AdamW is the default choice; use schedulers for LR decay |
| DataLoader | Handles batching, shuffling, and parallel loading |
| Training Loop | `zero_grad -> forward -> loss -> backward -> step` |
| Mixed Precision | BF16 on H100 via `torch.amp.autocast`; no scaler needed |
| torch.compile | JIT compilation for 1.5-3x speedup; use `max-autotune` |
| DDP | Standard data parallelism; all-reduces gradients during backward |
| FSDP | Shards params/grads/optim state; use when model is large |
| TorchDistributor | Databricks-native launcher for distributed training |
| Gradient Checkpointing | Trade compute for memory; recompute activations in backward |
| Tensor Parallelism | Split individual layers across GPUs; for very large layers |
| Pipeline Parallelism | Split model into stages; micro-batches keep GPUs busy |
| FP8 | 2x throughput on H100; use Transformer Engine for production |
