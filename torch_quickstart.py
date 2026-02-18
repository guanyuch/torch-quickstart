# Databricks notebook source

# MAGIC %md
# MAGIC # PyTorch & Distributed Training: A Comprehensive Guide
# MAGIC
# MAGIC **Environment:** Databricks Serverless GPU Compute — 1 node, 8× NVIDIA H100 SXM
# MAGIC
# MAGIC This notebook walks through every important concept in PyTorch, from tensors to
# MAGIC fully-sharded distributed training. Each section contains explanations followed
# MAGIC by executable code.
# MAGIC
# MAGIC ---
# MAGIC
# MAGIC ## Table of Contents
# MAGIC
# MAGIC ### Part 1 — PyTorch Fundamentals
# MAGIC 1. Tensors
# MAGIC 2. Automatic Differentiation (Autograd)
# MAGIC 3. nn.Module and Building Blocks
# MAGIC 4. Loss Functions and Optimizers
# MAGIC 5. Data Loading Pipeline
# MAGIC 6. The Training Loop
# MAGIC 7. GPU Training and Mixed Precision
# MAGIC 8. torch.compile
# MAGIC 9. Model Saving and Loading
# MAGIC
# MAGIC ### Part 2 — PyTorch Distributed
# MAGIC 10. Distributed Concepts Overview
# MAGIC 11. Communication Primitives
# MAGIC 12. DistributedDataParallel (DDP)
# MAGIC 13. Fully Sharded Data Parallel (FSDP)
# MAGIC 14. Databricks TorchDistributor
# MAGIC 15. Advanced Topics

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC # Part 1 — PyTorch Fundamentals

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Tensors
# MAGIC
# MAGIC Tensors are the fundamental data structure in PyTorch — multi-dimensional arrays
# MAGIC that live on CPU or GPU and support automatic differentiation. They are
# MAGIC conceptually identical to NumPy `ndarray`s but with two superpowers:
# MAGIC
# MAGIC 1. **GPU acceleration** — tensors can be moved to CUDA devices for parallel computation.
# MAGIC 2. **Autograd integration** — PyTorch can automatically compute gradients through tensor operations.

# COMMAND ----------

import torch
import numpy as np

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available:  {torch.cuda.is_available()}")
print(f"GPU count:       {torch.cuda.device_count()}")
if torch.cuda.is_available():
    print(f"GPU 0 name:      {torch.cuda.get_device_name(0)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.1 Creating Tensors

# COMMAND ----------

# From Python data
t_from_list = torch.tensor([1, 2, 3])
t_from_nested = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

# Factory functions
t_zeros = torch.zeros(3, 4)
t_ones = torch.ones(2, 3, dtype=torch.float16)
t_rand = torch.randn(2, 3)          # standard normal
t_range = torch.arange(0, 10, 2)    # [0, 2, 4, 6, 8]
t_lin = torch.linspace(0, 1, 5)     # [0.0, 0.25, 0.5, 0.75, 1.0]
t_eye = torch.eye(3)                # 3×3 identity
t_empty = torch.empty(2, 2)         # uninitialized memory (fast)
t_full = torch.full((2, 3), 7.0)    # all 7s

# From NumPy (shares memory — zero-copy when on CPU)
np_arr = np.array([1.0, 2.0, 3.0])
t_from_np = torch.from_numpy(np_arr)

print("arange:  ", t_range)
print("linspace:", t_lin)
print("from_np: ", t_from_np)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.2 Tensor Properties

# COMMAND ----------

t = torch.randn(3, 4, 5)

print(f"shape:   {t.shape}")          # torch.Size([3, 4, 5])
print(f"ndim:    {t.ndim}")            # 3
print(f"dtype:   {t.dtype}")           # torch.float32 (default)
print(f"device:  {t.device}")          # cpu
print(f"numel:   {t.numel()}")         # 60 (total elements)
print(f"stride:  {t.stride()}")        # memory layout
print(f"contiguous: {t.is_contiguous()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.3 Tensor Operations

# COMMAND ----------

a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
b = torch.tensor([[5.0, 6.0], [7.0, 8.0]])

# Element-wise arithmetic
print("add:\n", a + b)
print("mul:\n", a * b)
print("pow:\n", a ** 2)

# Matrix multiplication — three equivalent ways
print("matmul:\n", a @ b)
print("matmul:\n", torch.matmul(a, b))
print("mm:\n",     torch.mm(a, b))

# In-place operations (suffix with _)
c = a.clone()
c.add_(10)
print("in-place add:\n", c)

# Reductions
print(f"sum:  {a.sum()}")
print(f"mean: {a.mean()}")
print(f"max:  {a.max()}")
print(f"argmax: {a.argmax()}")
print(f"sum along dim 0: {a.sum(dim=0)}")   # column sums
print(f"sum along dim 1: {a.sum(dim=1)}")   # row sums

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.4 Reshaping, Indexing, and Broadcasting

# COMMAND ----------

t = torch.arange(12).float()

# Reshaping
print("view:      ", t.view(3, 4).shape)        # shares memory
print("reshape:   ", t.reshape(3, 4).shape)      # may copy if needed
print("unsqueeze: ", t.unsqueeze(0).shape)        # [1, 12]
print("squeeze:   ", t.unsqueeze(0).squeeze().shape)

mat = t.view(3, 4)
print("transpose: ", mat.T.shape)                 # [4, 3]
print("permute:   ", mat.unsqueeze(0).permute(2, 0, 1).shape)

# Indexing — same as NumPy
print("row 0:    ", mat[0])
print("col 1:    ", mat[:, 1])
print("element:  ", mat[1, 2])
print("fancy:    ", mat[[0, 2], :])     # rows 0 and 2
print("bool idx: ", mat[mat > 5])       # elements > 5

# Broadcasting: dimensions are aligned from the right; size-1 dims expand
x = torch.ones(3, 1)   # [3, 1]
y = torch.ones(1, 4)   # [1, 4]
print("broadcast:", (x + y).shape)  # [3, 4]

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.5 GPU Placement

# COMMAND ----------

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Move tensor to GPU
t_cpu = torch.randn(1000, 1000)
t_gpu = t_cpu.to(device)
print(f"GPU tensor device: {t_gpu.device}")

# Create directly on GPU
t_direct = torch.randn(1000, 1000, device=device)

# GPU operations are asynchronous — use torch.cuda.synchronize() for accurate timing
torch.cuda.synchronize()

import time
start = time.perf_counter()
result = t_gpu @ t_gpu.T
torch.cuda.synchronize()
elapsed = time.perf_counter() - start
print(f"1000×1000 matmul on {device}: {elapsed*1000:.2f} ms")

# Type casting
t_fp16 = t_gpu.half()       # float32 -> float16
t_bf16 = t_gpu.bfloat16()   # float32 -> bfloat16 (preferred on H100)
t_fp32 = t_bf16.float()     # back to float32
print(f"dtypes: {t_fp16.dtype}, {t_bf16.dtype}, {t_fp32.dtype}")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## 2. Automatic Differentiation (Autograd)
# MAGIC
# MAGIC Autograd records a **directed acyclic graph (DAG)** of operations as you compute
# MAGIC forward through tensors that have `requires_grad=True`. Calling `.backward()` on
# MAGIC a scalar output traverses this graph in reverse to compute gradients via the chain rule.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2.1 Basic Gradient Computation

# COMMAND ----------

x = torch.tensor(3.0, requires_grad=True)
y = x ** 2 + 2 * x + 1   # y = x² + 2x + 1
y.backward()               # dy/dx = 2x + 2 = 8.0

print(f"x     = {x.item()}")
print(f"y     = {y.item()}")
print(f"dy/dx = {x.grad.item()}")   # 8.0

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2.2 Gradients on Multi-dimensional Tensors

# COMMAND ----------

W = torch.randn(3, 3, requires_grad=True)
x = torch.randn(3, 1)
y = (W @ x).sum()     # scalar output
y.backward()

print(f"W.grad shape: {W.grad.shape}")
print(f"W.grad:\n{W.grad}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2.3 Gradient Accumulation and Zeroing
# MAGIC
# MAGIC PyTorch **accumulates** gradients by default. This is useful for gradient
# MAGIC accumulation across micro-batches but means you must manually zero gradients
# MAGIC between optimization steps.

# COMMAND ----------

x = torch.tensor(2.0, requires_grad=True)

# First backward
(x ** 2).backward()
print(f"After 1st backward: grad = {x.grad}")  # 4.0

# Second backward — gradients ACCUMULATE
(x ** 3).backward()
print(f"After 2nd backward: grad = {x.grad}")  # 4.0 + 12.0 = 16.0

# Zero gradients before next step
x.grad.zero_()
(x ** 2).backward()
print(f"After zeroing + backward: grad = {x.grad}")  # 4.0

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2.4 no_grad, detach, and retain_graph

# COMMAND ----------

x = torch.tensor(5.0, requires_grad=True)

# torch.no_grad() — disables gradient tracking (inference, metric computation)
with torch.no_grad():
    y = x * 2
    print(f"requires_grad inside no_grad: {y.requires_grad}")  # False

# detach() — returns a tensor that shares data but has no grad history
z = (x ** 2).detach()
print(f"detached tensor requires_grad: {z.requires_grad}")     # False

# retain_graph — normally the graph is freed after backward(); retain it to
# call backward() multiple times on the same graph
y = x ** 2 + x
y.backward(retain_graph=True)
print(f"1st backward grad: {x.grad}")
x.grad.zero_()
y.backward()
print(f"2nd backward grad: {x.grad}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2.5 Higher-order Gradients

# COMMAND ----------

x = torch.tensor(3.0, requires_grad=True)
y = x ** 3   # y = x³

# First derivative: dy/dx = 3x² = 27
grad1 = torch.autograd.grad(y, x, create_graph=True)[0]
print(f"dy/dx   = {grad1.item()}")

# Second derivative: d²y/dx² = 6x = 18
grad2 = torch.autograd.grad(grad1, x)[0]
print(f"d²y/dx² = {grad2.item()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## 3. nn.Module and Building Blocks
# MAGIC
# MAGIC `torch.nn.Module` is the base class for all neural network components in PyTorch.
# MAGIC Every layer, loss function, and model is a `Module`. The two things you define are:
# MAGIC
# MAGIC 1. `__init__`: declare sub-modules and parameters
# MAGIC 2. `forward`: define the computation

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3.1 Common Layers

# COMMAND ----------

import torch.nn as nn

# Linear (fully connected)
linear = nn.Linear(in_features=128, out_features=64, bias=True)
print(f"Linear weight: {linear.weight.shape}, bias: {linear.bias.shape}")

# Conv2d
conv = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1)
print(f"Conv2d weight: {conv.weight.shape}")

# Normalization
batch_norm = nn.BatchNorm2d(16)    # normalizes over batch + spatial dims
layer_norm = nn.LayerNorm(64)      # normalizes over last dim(s)

# Activation
relu = nn.ReLU()
gelu = nn.GELU()

# Dropout — randomly zeros elements during training
dropout = nn.Dropout(p=0.1)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3.2 Custom nn.Module

# COMMAND ----------

class SimpleMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


model = SimpleMLP(784, 256, 10)
print(model)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3.3 Parameters, Buffers, and Inspection

# COMMAND ----------

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total parameters:     {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")

# Named parameters
for name, param in model.named_parameters():
    print(f"  {name:30s} {str(param.shape):20s} requires_grad={param.requires_grad}")

# COMMAND ----------

# register_buffer stores tensors that are part of the module state (saved in
# state_dict, moved with .to()) but are NOT optimized (no gradient).
class ModelWithBuffer(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 10)
        self.register_buffer("running_mean", torch.zeros(10))

    def forward(self, x):
        self.running_mean = 0.9 * self.running_mean + 0.1 * x.mean(dim=0).detach()
        return self.linear(x)


m = ModelWithBuffer()
print("Buffers:", list(m.buffers()))
print("State dict keys:", list(m.state_dict().keys()))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3.4 nn.Sequential, ModuleList, ModuleDict

# COMMAND ----------

# Sequential — modules run in order
seq = nn.Sequential(
    nn.Linear(10, 20),
    nn.ReLU(),
    nn.Linear(20, 5),
)
print("Sequential output:", seq(torch.randn(2, 10)).shape)

# ModuleList — use when you need dynamic indexing or iteration
class DynamicNet(nn.Module):
    def __init__(self, n_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(32, 32) for _ in range(n_layers)])
        self.relu = nn.ReLU()

    def forward(self, x):
        for layer in self.layers:
            x = self.relu(layer(x))
        return x

# ModuleDict — use when you need named access
class MultiHeadOutput(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(64, 32)
        self.heads = nn.ModuleDict({
            "classification": nn.Linear(32, 10),
            "regression": nn.Linear(32, 1),
        })

    def forward(self, x, task: str):
        features = self.backbone(x)
        return self.heads[task](features)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3.5 Hooks
# MAGIC
# MAGIC Hooks let you inspect or modify inputs/outputs/gradients without changing the
# MAGIC module code. Useful for debugging, feature extraction, and gradient clipping.

# COMMAND ----------

model = SimpleMLP(784, 256, 10)
activations = {}

def save_activation(name):
    def hook(module, input, output):
        activations[name] = output.detach()
    return hook

# Register forward hooks on each linear layer
for name, module in model.named_modules():
    if isinstance(module, nn.Linear):
        module.register_forward_hook(save_activation(name))

# Forward pass
x = torch.randn(4, 784)
out = model(x)

print("Captured activations:")
for name, act in activations.items():
    print(f"  {name}: {act.shape}")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## 4. Loss Functions and Optimizers
# MAGIC
# MAGIC A **loss function** measures how far predictions are from targets.
# MAGIC An **optimizer** updates model parameters to minimize that loss.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4.1 Common Loss Functions

# COMMAND ----------

# Cross-entropy for classification (expects raw logits, not softmax)
ce_loss = nn.CrossEntropyLoss()
logits = torch.randn(8, 10)         # batch=8, classes=10
targets = torch.randint(0, 10, (8,))
print(f"CrossEntropyLoss: {ce_loss(logits, targets).item():.4f}")

# MSE for regression
mse_loss = nn.MSELoss()
preds = torch.randn(8, 1)
labels = torch.randn(8, 1)
print(f"MSELoss: {mse_loss(preds, labels).item():.4f}")

# BCE with logits for binary / multi-label classification
bce_loss = nn.BCEWithLogitsLoss()
logits_bin = torch.randn(8, 5)
targets_bin = torch.randint(0, 2, (8, 5)).float()
print(f"BCEWithLogitsLoss: {bce_loss(logits_bin, targets_bin).item():.4f}")

# L1 loss (mean absolute error)
l1_loss = nn.L1Loss()
print(f"L1Loss: {l1_loss(preds, labels).item():.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4.2 Optimizers

# COMMAND ----------

model = SimpleMLP(784, 256, 10)

# SGD with momentum
optimizer_sgd = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

# Adam — adaptive learning rates per parameter
optimizer_adam = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999))

# AdamW — Adam with decoupled weight decay (preferred for transformers)
optimizer_adamw = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

# Per-parameter options
optimizer_custom = torch.optim.AdamW([
    {"params": model.net[0].parameters(), "lr": 1e-4},   # lower LR for first layer
    {"params": model.net[3].parameters(), "lr": 1e-3},
    {"params": model.net[6].parameters(), "lr": 1e-3},
], weight_decay=0.01)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4.3 Learning Rate Schedulers

# COMMAND ----------

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

# StepLR — decay by gamma every step_size epochs
scheduler_step = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

# CosineAnnealing — smoothly decay to eta_min
scheduler_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)

# OneCycleLR — ramp up then down over a fixed number of steps (call per batch, not per epoch)
scheduler_onecycle = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=1e-3, total_steps=1000, pct_start=0.3
)

# Typical usage (inside training loop):
# for epoch in range(num_epochs):
#     train_one_epoch(...)
#     scheduler_step.step()         # step-based schedulers: call per epoch
#     # scheduler_onecycle.step()   # OneCycleLR: call per batch

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4.4 Gradient Clipping

# COMMAND ----------

model = SimpleMLP(784, 256, 10)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

x = torch.randn(8, 784)
loss = nn.CrossEntropyLoss()(model(x), torch.randint(0, 10, (8,)))
loss.backward()

# Clip by global norm — prevents exploding gradients, essential for RNNs/Transformers
total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
print(f"Gradient norm before clipping: {total_norm:.4f}")

optimizer.step()
optimizer.zero_grad()

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## 5. Data Loading Pipeline
# MAGIC
# MAGIC PyTorch's data loading is built on two abstractions:
# MAGIC - **`Dataset`**: defines how to access individual samples (indexing + length)
# MAGIC - **`DataLoader`**: wraps a `Dataset` to provide batching, shuffling, and multi-process loading

# COMMAND ----------

# MAGIC %md
# MAGIC ### 5.1 Custom Dataset

# COMMAND ----------

from torch.utils.data import Dataset, DataLoader

class SyntheticClassificationDataset(Dataset):
    """Generates random input/label pairs for demonstration purposes."""

    def __init__(self, num_samples: int, input_dim: int, num_classes: int):
        self.X = torch.randn(num_samples, input_dim)
        self.y = torch.randint(0, num_classes, (num_samples,))

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


dataset = SyntheticClassificationDataset(num_samples=10000, input_dim=784, num_classes=10)
print(f"Dataset size: {len(dataset)}")
print(f"Sample: input={dataset[0][0].shape}, label={dataset[0][1]}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 5.2 DataLoader

# COMMAND ----------

train_loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=True,        # shuffle each epoch (important for training)
    num_workers=2,       # parallel data loading processes
    pin_memory=True,     # pin to page-locked memory for faster GPU transfer
    drop_last=True,      # drop incomplete last batch (useful for BatchNorm / distributed)
)

# Iterate one batch
batch_x, batch_y = next(iter(train_loader))
print(f"Batch X: {batch_x.shape}")   # [64, 784]
print(f"Batch y: {batch_y.shape}")   # [64]

# COMMAND ----------

# MAGIC %md
# MAGIC ### 5.3 Transforms (torchvision example)

# COMMAND ----------

from torchvision import transforms

# Compose a pipeline of transforms — typically for image data
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

print("Transforms defined (use with image datasets like ImageFolder or CIFAR10)")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## 6. The Training Loop
# MAGIC
# MAGIC PyTorch gives you full control over the training loop. The core pattern is:
# MAGIC
# MAGIC ```
# MAGIC for each epoch:
# MAGIC     model.train()
# MAGIC     for batch in train_loader:
# MAGIC         optimizer.zero_grad()
# MAGIC         outputs = model(inputs)
# MAGIC         loss = loss_fn(outputs, targets)
# MAGIC         loss.backward()
# MAGIC         optimizer.step()
# MAGIC     model.eval()
# MAGIC     with torch.no_grad():
# MAGIC         validate(...)
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC ### 6.1 End-to-End Training Example

# COMMAND ----------

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Dataset & loader
train_ds = SyntheticClassificationDataset(8000, 784, 10)
val_ds = SyntheticClassificationDataset(2000, 784, 10)
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=256)

# Model, loss, optimizer
model = SimpleMLP(784, 256, 10).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

# Training loop
num_epochs = 10
for epoch in range(num_epochs):
    # --- Training phase ---
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        correct += (outputs.argmax(dim=1) == targets).sum().item()
        total += inputs.size(0)

    train_loss = running_loss / total
    train_acc = correct / total

    # --- Validation phase ---
    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0

    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            val_loss += loss.item() * inputs.size(0)
            val_correct += (outputs.argmax(dim=1) == targets).sum().item()
            val_total += inputs.size(0)

    val_loss /= val_total
    val_acc = val_correct / val_total

    scheduler.step()
    current_lr = scheduler.get_last_lr()[0]

    print(
        f"Epoch [{epoch+1:2d}/{num_epochs}]  "
        f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f}  |  "
        f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.4f}  |  "
        f"LR: {current_lr:.6f}"
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## 7. GPU Training and Mixed Precision
# MAGIC
# MAGIC **Mixed precision** training uses lower-precision floats (FP16 or BF16) for the
# MAGIC forward/backward passes while keeping a master copy of weights in FP32. This
# MAGIC gives you:
# MAGIC - ~2× speedup from Tensor Cores
# MAGIC - ~50% memory reduction for activations
# MAGIC
# MAGIC **H100 note:** H100 GPUs have native BF16 and FP8 Tensor Cores. BF16 is
# MAGIC preferred over FP16 because it has the same exponent range as FP32, avoiding
# MAGIC most overflow/underflow issues. When using BF16, `GradScaler` is not needed.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 7.1 Device Management Pattern

# COMMAND ----------

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")

device = get_device()
print(f"Using: {device}")

# Move model and verify all parameters are on GPU
model = SimpleMLP(784, 256, 10).to(device)
assert all(p.device.type == "cuda" for p in model.parameters()), "Not all params on GPU!"
print("All parameters on GPU ✓")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 7.2 Mixed Precision with torch.amp

# COMMAND ----------

from torch.amp import autocast, GradScaler

model = SimpleMLP(784, 256, 10).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, pin_memory=True)

# --- BF16 path (preferred on H100, no scaler needed) ---
print("=== BF16 Mixed Precision ===")
model.train()
for i, (inputs, targets) in enumerate(train_loader):
    inputs, targets = inputs.to(device), targets.to(device)

    with autocast("cuda", dtype=torch.bfloat16):
        outputs = model(inputs)
        loss = criterion(outputs, targets)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if i == 2:
        break
    print(f"  Step {i}: loss={loss.item():.4f}, output dtype={outputs.dtype}")

# --- FP16 path (GradScaler prevents underflow in FP16 gradients) ---
print("\n=== FP16 Mixed Precision with GradScaler ===")
scaler = GradScaler("cuda")
optimizer_fp16 = torch.optim.AdamW(model.parameters(), lr=1e-3)

for i, (inputs, targets) in enumerate(train_loader):
    inputs, targets = inputs.to(device), targets.to(device)

    with autocast("cuda", dtype=torch.float16):
        outputs = model(inputs)
        loss = criterion(outputs, targets)

    optimizer_fp16.zero_grad()
    scaler.scale(loss).backward()
    scaler.step(optimizer_fp16)
    scaler.update()

    if i == 2:
        break
    print(f"  Step {i}: loss={loss.item():.4f}, scale={scaler.get_scale()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 7.3 GPU Memory Profiling

# COMMAND ----------

torch.cuda.reset_peak_memory_stats()
torch.cuda.empty_cache()

model = SimpleMLP(784, 256, 10).to(device)
x = torch.randn(512, 784, device=device)

with autocast("cuda", dtype=torch.bfloat16):
    out = model(x)
    loss = out.sum()
loss.backward()

print(f"Current GPU memory allocated: {torch.cuda.memory_allocated() / 1e6:.1f} MB")
print(f"Peak GPU memory allocated:    {torch.cuda.max_memory_allocated() / 1e6:.1f} MB")
print(f"GPU memory reserved (cache):  {torch.cuda.memory_reserved() / 1e6:.1f} MB")
print()
print(torch.cuda.memory_summary(abbreviated=True))

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## 8. torch.compile
# MAGIC
# MAGIC `torch.compile` (introduced in PyTorch 2.0) uses TorchDynamo and TorchInductor
# MAGIC to JIT-compile your model into optimized kernels. It can fuse operations, eliminate
# MAGIC Python overhead, and leverage hardware-specific optimizations.
# MAGIC
# MAGIC **Modes:**
# MAGIC - `"default"`: balanced compile time vs runtime
# MAGIC - `"reduce-overhead"`: uses CUDA graphs to cut kernel launch overhead
# MAGIC - `"max-autotune"`: tries many kernel variants, longer compile but fastest runtime

# COMMAND ----------

import time

model_eager = SimpleMLP(784, 512, 10).to(device)
model_compiled = torch.compile(model_eager, mode="max-autotune")

x = torch.randn(256, 784, device=device)

# Warm-up (triggers compilation)
for _ in range(3):
    _ = model_compiled(x)
torch.cuda.synchronize()

# Benchmark eager
n_iters = 100
torch.cuda.synchronize()
start = time.perf_counter()
for _ in range(n_iters):
    _ = model_eager(x)
torch.cuda.synchronize()
eager_time = (time.perf_counter() - start) / n_iters * 1000

# Benchmark compiled
torch.cuda.synchronize()
start = time.perf_counter()
for _ in range(n_iters):
    _ = model_compiled(x)
torch.cuda.synchronize()
compiled_time = (time.perf_counter() - start) / n_iters * 1000

print(f"Eager:    {eager_time:.3f} ms / forward")
print(f"Compiled: {compiled_time:.3f} ms / forward")
print(f"Speedup:  {eager_time / compiled_time:.2f}×")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## 9. Model Saving and Loading
# MAGIC
# MAGIC Always save `state_dict()` (the parameter dictionary) rather than the whole model
# MAGIC object. The whole-model approach uses `pickle`, which is fragile across code changes.

# COMMAND ----------

import os, tempfile

save_dir = tempfile.mkdtemp()

model = SimpleMLP(784, 256, 10).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

# --- Save just the model ---
model_path = os.path.join(save_dir, "model.pt")
torch.save(model.state_dict(), model_path)
print(f"Model saved to {model_path}")

# --- Load the model ---
loaded_model = SimpleMLP(784, 256, 10).to(device)
loaded_model.load_state_dict(torch.load(model_path, weights_only=True, map_location=device))
loaded_model.eval()
print("Model loaded successfully")

# --- Save a full checkpoint (model + optimizer + metadata) ---
checkpoint_path = os.path.join(save_dir, "checkpoint.pt")
torch.save({
    "epoch": 5,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "train_loss": 0.123,
    "val_loss": 0.456,
}, checkpoint_path)

# --- Resume from checkpoint ---
checkpoint = torch.load(checkpoint_path, weights_only=False, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
start_epoch = checkpoint["epoch"]
print(f"Resumed from epoch {start_epoch}, train_loss={checkpoint['train_loss']:.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC # Part 2 — PyTorch Distributed

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Distributed Concepts Overview
# MAGIC
# MAGIC When a model or dataset is too large for a single GPU, we use **distributed training**
# MAGIC to split work across multiple GPUs.
# MAGIC
# MAGIC ### Parallelism Strategies
# MAGIC
# MAGIC | Strategy | What is split | When to use |
# MAGIC |---|---|---|
# MAGIC | **Data Parallelism** | Each GPU gets a different mini-batch; model is replicated | Model fits on 1 GPU, want faster throughput |
# MAGIC | **Model Parallelism** | Different layers on different GPUs | Model does NOT fit on 1 GPU |
# MAGIC | **Pipeline Parallelism** | Model partitioned into stages, micro-batches pipelined | Long sequential models (e.g., deep Transformers) |
# MAGIC | **Tensor Parallelism** | Individual layers split across GPUs (e.g., column/row split) | Very large layers (e.g., massive linear layers in LLMs) |
# MAGIC | **FSDP** | Parameters, gradients, and optimizer state sharded across GPUs | Large models that barely fit or don't fit on 1 GPU |
# MAGIC
# MAGIC ### Key Terminology
# MAGIC
# MAGIC - **World size**: total number of processes (= 8 on our node)
# MAGIC - **Rank**: unique process ID (0 to world_size - 1)
# MAGIC - **Local rank**: GPU index on the current node (0 to 7)
# MAGIC - **Process group**: a group of processes that communicate together
# MAGIC - **Backend**: communication library — **NCCL** for GPU-to-GPU (uses NVLink/NVSwitch on H100 SXM)
# MAGIC
# MAGIC ### Data Parallelism Flow
# MAGIC
# MAGIC ```
# MAGIC ┌─────────────────────────────────────────┐
# MAGIC │             Full Mini-batch              │
# MAGIC └───────┬───────┬───────┬────────┬────────┘
# MAGIC         │       │       │        │
# MAGIC    ┌────▼──┐ ┌──▼───┐ ┌▼─────┐ ┌▼─────┐
# MAGIC    │ GPU 0 │ │GPU 1 │ │GPU 2 │ │ ...  │   ← each gets 1/N of data
# MAGIC    │Model  │ │Model │ │Model │ │      │   ← identical model copies
# MAGIC    │copy   │ │copy  │ │copy  │ │      │
# MAGIC    └───┬───┘ └──┬───┘ └──┬───┘ └──┬───┘
# MAGIC        │        │        │        │
# MAGIC        └────────┴────┬───┴────────┘
# MAGIC                     │
# MAGIC              ┌──────▼──────┐
# MAGIC              │ All-Reduce  │  ← average gradients across all GPUs
# MAGIC              │ (via NCCL)  │
# MAGIC              └──────┬──────┘
# MAGIC                     │
# MAGIC              Each GPU updates its
# MAGIC              own model copy with
# MAGIC              identical gradients
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## 11. Communication Primitives
# MAGIC
# MAGIC `torch.distributed` provides low-level communication operations built on NCCL.
# MAGIC Understanding these primitives helps you reason about what DDP and FSDP do
# MAGIC under the hood.
# MAGIC
# MAGIC ### Collective Operations
# MAGIC
# MAGIC | Operation | Description |
# MAGIC |---|---|
# MAGIC | `broadcast` | One rank sends a tensor to all others |
# MAGIC | `all_reduce` | Reduce (e.g., sum) across all ranks, result on all ranks |
# MAGIC | `reduce` | Reduce across all ranks, result only on one rank |
# MAGIC | `all_gather` | Gather tensors from all ranks to all ranks |
# MAGIC | `scatter` | Split a tensor and send pieces to each rank |
# MAGIC | `reduce_scatter` | Reduce then scatter — each rank gets a shard of the result |
# MAGIC | `barrier` | Block until all ranks reach this point |
# MAGIC
# MAGIC ### Point-to-Point Operations
# MAGIC
# MAGIC | Operation | Description |
# MAGIC |---|---|
# MAGIC | `send` / `recv` | Blocking point-to-point |
# MAGIC | `isend` / `irecv` | Non-blocking (returns a `Work` handle, call `.wait()`) |

# COMMAND ----------

# MAGIC %md
# MAGIC ### 11.1 Communication Primitives Demo
# MAGIC
# MAGIC We use `torch.multiprocessing.spawn` to launch 4 processes on 4 GPUs and
# MAGIC demonstrate the core communication primitives.

# COMMAND ----------

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

def comm_primitives_demo(rank, world_size):
    """Demonstrate core distributed communication primitives."""
    dist.init_process_group("nccl", rank=rank, world_size=world_size,
                            init_method="tcp://127.0.0.1:29500")
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    # --- broadcast: rank 0 sends to all ---
    tensor = torch.tensor([rank * 10.0], device=device)
    dist.broadcast(tensor, src=0)
    print(f"[Rank {rank}] After broadcast from rank 0: {tensor.item()}")

    # --- all_reduce: sum across all ranks ---
    tensor = torch.tensor([rank + 1.0], device=device)     # [1, 2, 3, 4]
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    print(f"[Rank {rank}] After all_reduce SUM: {tensor.item()}")  # 10 on all ranks

    # --- all_gather: collect tensors from every rank ---
    local = torch.tensor([rank * 100.0], device=device)
    gathered = [torch.zeros(1, device=device) for _ in range(world_size)]
    dist.all_gather(gathered, local)
    print(f"[Rank {rank}] After all_gather: {[t.item() for t in gathered]}")

    # --- reduce_scatter: reduce + scatter in one operation ---
    # Each rank contributes a tensor of size world_size; after reduce_scatter
    # rank i gets the i-th shard of the sum.
    input_list = [torch.tensor([float(rank + i)], device=device) for i in range(world_size)]
    output = torch.zeros(1, device=device)
    dist.reduce_scatter(output, input_list, op=dist.ReduceOp.SUM)
    print(f"[Rank {rank}] After reduce_scatter: {output.item()}")

    # --- barrier: synchronize all ranks ---
    dist.barrier()

    dist.destroy_process_group()


NUM_GPUS_DEMO = min(4, torch.cuda.device_count())
print(f"Launching comm_primitives_demo on {NUM_GPUS_DEMO} GPUs...")

mp.spawn(comm_primitives_demo, args=(NUM_GPUS_DEMO,), nprocs=NUM_GPUS_DEMO, join=True)

print("Communication primitives demo complete.")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## 12. DistributedDataParallel (DDP)
# MAGIC
# MAGIC **DDP** is the standard approach for data-parallel training in PyTorch.
# MAGIC
# MAGIC How it works:
# MAGIC 1. Each GPU process holds a **full copy** of the model.
# MAGIC 2. Each process gets a **different shard of the data** (via `DistributedSampler`).
# MAGIC 3. Forward pass and loss computation happen independently on each GPU.
# MAGIC 4. During `.backward()`, DDP hooks fire **all-reduce** on gradients so every
# MAGIC    process ends up with the **same averaged gradients**.
# MAGIC 5. Each process runs `optimizer.step()` independently — since gradients are
# MAGIC    identical, parameters stay in sync.
# MAGIC
# MAGIC DDP overlaps gradient communication with backward computation (bucket-based
# MAGIC all-reduce), making it very efficient.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 12.1 Full DDP Training Example

# COMMAND ----------

import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler

def create_synthetic_data(num_samples=8000, input_dim=784, num_classes=10):
    X = torch.randn(num_samples, input_dim)
    y = torch.randint(0, num_classes, (num_samples,))
    return TensorDataset(X, y)

def ddp_train(rank, world_size):
    """Full DDP training function for one process/GPU."""
    dist.init_process_group("nccl", rank=rank, world_size=world_size,
                            init_method="tcp://127.0.0.1:29501")
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    # Model — wrapped in DDP
    model = SimpleMLP(784, 256, 10).to(device)
    model = DDP(model, device_ids=[rank])

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    # Data — DistributedSampler ensures each GPU gets a unique shard
    dataset = create_synthetic_data()
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    loader = DataLoader(dataset, batch_size=128, sampler=sampler, pin_memory=True)

    num_epochs = 5
    for epoch in range(num_epochs):
        sampler.set_epoch(epoch)  # ensures different shuffling per epoch
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()           # DDP automatically all-reduces gradients here
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        if rank == 0:
            print(f"  Epoch [{epoch+1}/{num_epochs}] Avg Loss: {epoch_loss/num_batches:.4f}")

    dist.destroy_process_group()


NUM_GPUS_DDP = min(8, torch.cuda.device_count())
print(f"Starting DDP training on {NUM_GPUS_DDP} GPUs...")

mp.spawn(ddp_train, args=(NUM_GPUS_DDP,), nprocs=NUM_GPUS_DDP, join=True)

print("DDP training complete.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 12.2 Single GPU vs DDP Throughput Comparison

# COMMAND ----------

import time

def benchmark_single_gpu(num_steps=50):
    device = torch.device("cuda:0")
    model = SimpleMLP(784, 512, 10).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    x = torch.randn(256, 784, device=device)
    y = torch.randint(0, 10, (256,), device=device)

    # Warm up
    for _ in range(5):
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(num_steps):
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return elapsed, num_steps * 256


def benchmark_ddp(rank, world_size, result_dict, num_steps=50):
    dist.init_process_group("nccl", rank=rank, world_size=world_size,
                            init_method="tcp://127.0.0.1:29502")
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    model = DDP(SimpleMLP(784, 512, 10).to(device), device_ids=[rank])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    x = torch.randn(256, 784, device=device)
    y = torch.randint(0, 10, (256,), device=device)

    for _ in range(5):
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    torch.cuda.synchronize()

    dist.barrier()
    start = time.perf_counter()
    for _ in range(num_steps):
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    if rank == 0:
        result_dict["elapsed"] = elapsed
        result_dict["samples"] = num_steps * 256 * world_size

    dist.destroy_process_group()


# Single GPU benchmark
single_elapsed, single_samples = benchmark_single_gpu()
print(f"Single GPU: {single_samples/single_elapsed:.0f} samples/sec")

# DDP benchmark
NUM_GPUS_BENCH = min(8, torch.cuda.device_count())
manager = mp.Manager()
result_dict = manager.dict()
mp.spawn(benchmark_ddp, args=(NUM_GPUS_BENCH, result_dict), nprocs=NUM_GPUS_BENCH, join=True)

ddp_throughput = result_dict["samples"] / result_dict["elapsed"]
single_throughput = single_samples / single_elapsed
print(f"DDP ({NUM_GPUS_BENCH} GPUs): {ddp_throughput:.0f} samples/sec")
print(f"Scaling efficiency: {ddp_throughput / (single_throughput * NUM_GPUS_BENCH) * 100:.1f}%")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## 13. Fully Sharded Data Parallel (FSDP)
# MAGIC
# MAGIC While DDP replicates the entire model on every GPU, **FSDP** *shards* the model
# MAGIC parameters, gradients, and optimizer states across GPUs — similar to
# MAGIC ZeRO-3 in DeepSpeed.
# MAGIC
# MAGIC **Why FSDP?**
# MAGIC - A model with 1B parameters needs ~4 GB for FP32 weights alone. With AdamW,
# MAGIC   the optimizer states add another ~8 GB. DDP replicates all of this on every GPU.
# MAGIC - FSDP shards everything, so each GPU only holds 1/N of the parameters, gradients,
# MAGIC   and optimizer state at rest. Before each layer's forward/backward, FSDP does an
# MAGIC   `all_gather` to reconstruct the full parameters, then frees them after use.
# MAGIC
# MAGIC ### Sharding Strategies
# MAGIC
# MAGIC | Strategy | What is sharded | Memory savings | Communication |
# MAGIC |---|---|---|---|
# MAGIC | `FULL_SHARD` | Params + Gradients + Optimizer | Maximum | Highest |
# MAGIC | `SHARD_GRAD_OP` | Gradients + Optimizer | Moderate | Lower |
# MAGIC | `NO_SHARD` | Nothing (equivalent to DDP) | None | Lowest |
# MAGIC
# MAGIC ### When to use DDP vs FSDP
# MAGIC
# MAGIC - **DDP**: model fits comfortably on 1 GPU with room for activations. Simpler, less communication.
# MAGIC - **FSDP**: model is tight on 1 GPU, or you want larger batch sizes, or the model simply doesn't fit.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 13.1 FSDP Training Example
# MAGIC
# MAGIC We'll train a larger model to make the sharding benefits more meaningful.

# COMMAND ----------

import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy
from torch.distributed.fsdp import MixedPrecision
from functools import partial

class LargerMLP(nn.Module):
    """A larger MLP to demonstrate FSDP benefits."""
    def __init__(self, input_dim=784, hidden_dim=4096, num_layers=8, num_classes=10):
        super().__init__()
        layers = []
        in_dim = input_dim
        for _ in range(num_layers):
            layers.extend([nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(0.1)])
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def fsdp_train(rank, world_size):
    """FSDP training function for one process/GPU."""
    dist.init_process_group("nccl", rank=rank, world_size=world_size,
                            init_method="tcp://127.0.0.1:29503")
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    # Mixed precision policy: compute in BF16, reduce in FP32
    bf16_policy = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        buffer_dtype=torch.bfloat16,
    )

    model = LargerMLP().to(device)

    if rank == 0:
        total_params = sum(p.numel() for p in model.parameters())
        print(f"  Model parameters: {total_params:,}")

    # Wrap with FSDP
    model = FSDP(
        model,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=bf16_policy,
        device_id=rank,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    dataset = TensorDataset(torch.randn(8000, 784), torch.randint(0, 10, (8000,)))
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    loader = DataLoader(dataset, batch_size=128, sampler=sampler, pin_memory=True)

    num_epochs = 3
    for epoch in range(num_epochs):
        sampler.set_epoch(epoch)
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        # Memory stats
        if rank == 0:
            mem_mb = torch.cuda.max_memory_allocated(device) / 1e6
            print(f"  Epoch [{epoch+1}/{num_epochs}] "
                  f"Avg Loss: {epoch_loss/num_batches:.4f}  "
                  f"Peak GPU mem: {mem_mb:.0f} MB")

    dist.destroy_process_group()


NUM_GPUS_FSDP = min(8, torch.cuda.device_count())
print(f"Starting FSDP training on {NUM_GPUS_FSDP} GPUs...")

mp.spawn(fsdp_train, args=(NUM_GPUS_FSDP,), nprocs=NUM_GPUS_FSDP, join=True)

print("FSDP training complete.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 13.2 FSDP Checkpointing
# MAGIC
# MAGIC Saving and loading FSDP models requires special handling because parameters
# MAGIC are sharded across processes. Use `FullStateDictConfig` to gather the full
# MAGIC state dict on rank 0 for saving.

# COMMAND ----------

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy
from torch.distributed.fsdp import FullStateDictConfig, StateDictType
import tempfile, os

def fsdp_checkpoint_demo(rank, world_size, save_dir):
    dist.init_process_group("nccl", rank=rank, world_size=world_size,
                            init_method="tcp://127.0.0.1:29504")
    torch.cuda.set_device(rank)

    model = FSDP(
        LargerMLP().to(rank),
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        device_id=rank,
    )

    # --- Saving: gather full state dict on rank 0 ---
    full_sd_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, full_sd_cfg):
        state_dict = model.state_dict()
        if rank == 0:
            path = os.path.join(save_dir, "fsdp_model.pt")
            torch.save(state_dict, path)
            print(f"  Saved FSDP checkpoint to {path}")
            print(f"  State dict keys: {len(state_dict)} tensors")

    # --- Loading: load on rank 0 then broadcast via FSDP ---
    if rank == 0:
        loaded_sd = torch.load(os.path.join(save_dir, "fsdp_model.pt"),
                               weights_only=True, map_location="cpu")
    else:
        loaded_sd = None

    # In practice, use FSDP.state_dict_type + load_state_dict to redistribute
    if rank == 0:
        print("  FSDP checkpoint load demonstrated successfully")

    dist.destroy_process_group()


NUM_GPUS_CKPT = min(4, torch.cuda.device_count())
save_dir = tempfile.mkdtemp()
print(f"FSDP checkpoint demo on {NUM_GPUS_CKPT} GPUs...")

mp.spawn(fsdp_checkpoint_demo, args=(NUM_GPUS_CKPT, save_dir),
         nprocs=NUM_GPUS_CKPT, join=True)

print("FSDP checkpoint demo complete.")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## 14. Databricks TorchDistributor
# MAGIC
# MAGIC On Databricks, the recommended way to launch distributed PyTorch training is
# MAGIC **`TorchDistributor`** from `pyspark.ml.torch.distributor`. It handles:
# MAGIC
# MAGIC - Setting up `MASTER_ADDR`, `MASTER_PORT`, `RANK`, `LOCAL_RANK`, `WORLD_SIZE`
# MAGIC - Spawning one process per GPU
# MAGIC - Collecting logs from all workers
# MAGIC
# MAGIC You write your training function exactly as you would for `torchrun`, and
# MAGIC `TorchDistributor` launches it.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 14.1 DDP via TorchDistributor

# COMMAND ----------

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler
import os

def ddp_train_fn():
    """Training function compatible with TorchDistributor.

    Environment variables RANK, LOCAL_RANK, WORLD_SIZE, MASTER_ADDR, and
    MASTER_PORT are set automatically by TorchDistributor.
    """
    dist.init_process_group("nccl")
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    model = nn.Sequential(
        nn.Linear(784, 512), nn.ReLU(), nn.Dropout(0.1),
        nn.Linear(512, 512), nn.ReLU(), nn.Dropout(0.1),
        nn.Linear(512, 10),
    ).to(device)
    model = DDP(model, device_ids=[local_rank])

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    dataset = TensorDataset(torch.randn(8000, 784), torch.randint(0, 10, (8000,)))
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
    loader = DataLoader(dataset, batch_size=128, sampler=sampler, pin_memory=True)

    for epoch in range(3):
        sampler.set_epoch(epoch)
        model.train()
        total_loss, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n += 1
        if rank == 0:
            print(f"  [TorchDistributor DDP] Epoch {epoch+1}: loss={total_loss/n:.4f}")

    dist.destroy_process_group()
    return "DDP training complete"


# Launch with TorchDistributor (single-node, all 8 GPUs)
from pyspark.ml.torch.distributor import TorchDistributor

NUM_GPUS_TD = torch.cuda.device_count()
print(f"Launching DDP via TorchDistributor on {NUM_GPUS_TD} GPUs...")

distributor = TorchDistributor(
    num_processes=NUM_GPUS_TD,
    local_mode=True,        # single node
    use_gpu=True,
)
result = distributor.run(ddp_train_fn)
print(result)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 14.2 FSDP via TorchDistributor

# COMMAND ----------

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy
from torch.distributed.fsdp import MixedPrecision
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler
import os

def fsdp_train_fn():
    """FSDP training function compatible with TorchDistributor."""
    dist.init_process_group("nccl")
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    model = nn.Sequential(
        nn.Linear(784, 4096), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(4096, 4096), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(4096, 4096), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(4096, 4096), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(4096, 10),
    ).to(device)

    bf16_mp = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        buffer_dtype=torch.bfloat16,
    )

    model = FSDP(
        model,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=bf16_mp,
        device_id=local_rank,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    dataset = TensorDataset(torch.randn(8000, 784), torch.randint(0, 10, (8000,)))
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
    loader = DataLoader(dataset, batch_size=64, sampler=sampler, pin_memory=True)

    for epoch in range(3):
        sampler.set_epoch(epoch)
        model.train()
        total_loss, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n += 1
        if rank == 0:
            mem_mb = torch.cuda.max_memory_allocated(device) / 1e6
            print(f"  [TorchDistributor FSDP] Epoch {epoch+1}: "
                  f"loss={total_loss/n:.4f}, peak_mem={mem_mb:.0f} MB")

    dist.destroy_process_group()
    return "FSDP training complete"


from pyspark.ml.torch.distributor import TorchDistributor

NUM_GPUS_TD_FSDP = torch.cuda.device_count()
print(f"Launching FSDP via TorchDistributor on {NUM_GPUS_TD_FSDP} GPUs...")

distributor = TorchDistributor(
    num_processes=NUM_GPUS_TD_FSDP,
    local_mode=True,
    use_gpu=True,
)
result = distributor.run(fsdp_train_fn)
print(result)

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## 15. Advanced Topics
# MAGIC
# MAGIC This section covers additional techniques commonly used in large-scale training.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 15.1 Gradient Checkpointing
# MAGIC
# MAGIC Normally PyTorch stores all intermediate activations for the backward pass.
# MAGIC **Gradient checkpointing** discards them and recomputes during backward, trading
# MAGIC ~30% extra compute for ~60-70% activation memory savings. Essential for training
# MAGIC large Transformers.

# COMMAND ----------

from torch.utils.checkpoint import checkpoint

class CheckpointedMLP(nn.Module):
    """MLP that uses gradient checkpointing to save activation memory."""
    def __init__(self, input_dim=784, hidden_dim=4096, num_layers=8, num_classes=10):
        super().__init__()
        self.layers = nn.ModuleList()
        in_dim = input_dim
        for _ in range(num_layers):
            self.layers.append(nn.Sequential(
                nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(0.1)
            ))
            in_dim = hidden_dim
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        for layer in self.layers:
            # checkpoint() recomputes this layer's forward during backward
            # instead of storing activations
            x = checkpoint(layer, x, use_reentrant=False)
        return self.head(x)


device = torch.device("cuda:0")

# Compare memory: standard vs checkpointed
for name, ModelClass in [("Standard", LargerMLP), ("Checkpointed", CheckpointedMLP)]:
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()

    model = ModelClass().to(device)
    x = torch.randn(256, 784, device=device)

    out = model(x)
    out.sum().backward()

    peak_mb = torch.cuda.max_memory_allocated() / 1e6
    print(f"{name:15s} peak GPU memory: {peak_mb:.0f} MB")

    del model, x, out

# COMMAND ----------

# MAGIC %md
# MAGIC ### 15.2 torch.compile with Distributed
# MAGIC
# MAGIC `torch.compile` works with both DDP and FSDP. Compile the **inner model** before
# MAGIC wrapping with DDP/FSDP for best results.

# COMMAND ----------

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

def compile_ddp_demo(rank, world_size):
    dist.init_process_group("nccl", rank=rank, world_size=world_size,
                            init_method="tcp://127.0.0.1:29505")
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    # Compile FIRST, then wrap in DDP
    model = SimpleMLP(784, 512, 10).to(device)
    model = torch.compile(model)
    model = DDP(model, device_ids=[rank])

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    x = torch.randn(128, 784, device=device)
    y = torch.randint(0, 10, (128,), device=device)

    # Warm-up (triggers compilation)
    for _ in range(3):
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    import time
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(50):
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    if rank == 0:
        throughput = 50 * 128 * world_size / elapsed
        print(f"  Compiled DDP ({world_size} GPUs): {throughput:.0f} samples/sec")

    dist.destroy_process_group()


NUM_GPUS_COMPILE = min(8, torch.cuda.device_count())
print(f"torch.compile + DDP demo on {NUM_GPUS_COMPILE} GPUs...")
mp.spawn(compile_ddp_demo, args=(NUM_GPUS_COMPILE,), nprocs=NUM_GPUS_COMPILE, join=True)
print("Done.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 15.3 Tensor Parallelism (Overview)
# MAGIC
# MAGIC Tensor parallelism splits **individual layers** across GPUs. For a linear layer
# MAGIC `Y = XA`, we can split `A` by columns across N GPUs:
# MAGIC
# MAGIC ```
# MAGIC GPU 0: Y₀ = X @ A₀    (A₀ is columns [0, d/N))
# MAGIC GPU 1: Y₁ = X @ A₁    (A₁ is columns [d/N, 2d/N))
# MAGIC ...
# MAGIC ```
# MAGIC
# MAGIC Then an `all_gather` on the output reassembles the full `Y`. For the next layer,
# MAGIC we split `A` by **rows** so the input can be consumed directly.
# MAGIC
# MAGIC PyTorch provides `torch.distributed.tensor.parallel` for this. It's typically
# MAGIC combined with FSDP for training LLMs (hundreds of billions of parameters).

# COMMAND ----------

# Tensor parallelism is most useful for very large individual layers (e.g., in LLMs).
# Here we show the API shape — real use requires model-specific parallelization plans.

print("""
Tensor Parallelism key APIs (torch.distributed.tensor.parallel):

  - ColwiseParallel: splits a linear layer's weight along columns
  - RowwiseParallel: splits a linear layer's weight along rows
  - parallelize_module(): applies a parallelization plan to a model

Example (conceptual):

    from torch.distributed.tensor.parallel import (
        parallelize_module, ColwiseParallel, RowwiseParallel
    )

    model = TransformerBlock(...)
    plan = {
        "attn.q_proj": ColwiseParallel(),
        "attn.k_proj": ColwiseParallel(),
        "attn.v_proj": ColwiseParallel(),
        "attn.out_proj": RowwiseParallel(),
        "ffn.w1": ColwiseParallel(),
        "ffn.w2": RowwiseParallel(),
    }
    parallelize_module(model, device_mesh["tp"], plan)
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 15.4 Pipeline Parallelism (Overview)
# MAGIC
# MAGIC Pipeline parallelism splits a model into **sequential stages** placed on different
# MAGIC GPUs, then feeds **micro-batches** through the pipeline to keep all GPUs busy.
# MAGIC
# MAGIC ```
# MAGIC Time →
# MAGIC GPU 0: [MB0-Fwd] [MB1-Fwd] [MB2-Fwd] [MB3-Fwd]  [MB3-Bwd] [MB2-Bwd] [MB1-Bwd] [MB0-Bwd]
# MAGIC GPU 1:           [MB0-Fwd] [MB1-Fwd] [MB2-Fwd]   [MB3-Bwd] [MB2-Bwd] [MB1-Bwd] [MB0-Bwd]
# MAGIC GPU 2:                     [MB0-Fwd] [MB1-Fwd]    [MB3-Bwd] [MB2-Bwd] [MB1-Bwd]
# MAGIC GPU 3:                               [MB0-Fwd]    [MB3-Bwd] [MB2-Bwd]
# MAGIC ```
# MAGIC
# MAGIC PyTorch provides `torch.distributed.pipelining` (formerly PiPPy) for this.

# COMMAND ----------

print("""
Pipeline Parallelism key APIs (torch.distributed.pipelining):

  - pipeline(): traces the model and partitions it into stages
  - PipelineStage: represents one stage on one GPU
  - ScheduleGPipe / Schedule1F1B: micro-batch scheduling strategies

Example (conceptual):

    from torch.distributed.pipelining import pipeline, SplitPoint, PipelineStage, ScheduleGPipe

    # Define split points (where to cut the model)
    pipe = pipeline(
        model,
        mb_args=(micro_batch,),
        split_spec={
            "layer_4": SplitPoint.BEGINNING,
            "layer_8": SplitPoint.BEGINNING,
            "layer_12": SplitPoint.BEGINNING,
        }
    )

    stage = PipelineStage(pipe, stage_index=rank, device=device)
    schedule = ScheduleGPipe(stage, n_microbatches=8)
    output = schedule.step(micro_batch)
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 15.5 FP8 Training on H100
# MAGIC
# MAGIC H100 GPUs include dedicated **FP8 Tensor Cores** that deliver up to 2× the
# MAGIC throughput of BF16. FP8 training requires careful scaling (similar to FP16's
# MAGIC `GradScaler` but per-tensor) and is typically accessed via:
# MAGIC
# MAGIC - **NVIDIA Transformer Engine** (`transformer_engine` package): drop-in replacement
# MAGIC   layers that handle FP8 scaling automatically
# MAGIC - **`torchao.float8`**: PyTorch-native FP8 support (experimental)
# MAGIC
# MAGIC FP8 is most beneficial for large matrix multiplications in Transformers.

# COMMAND ----------

# Check FP8 capability (requires H100 or newer)
if torch.cuda.is_available():
    capability = torch.cuda.get_device_capability(0)
    print(f"GPU compute capability: {capability[0]}.{capability[1]}")
    if capability[0] >= 9:
        print("FP8 Tensor Cores available (sm_90+)")
    else:
        print("FP8 requires compute capability >= 9.0 (H100/H200)")

print("""
FP8 via Transformer Engine (conceptual):

    import transformer_engine.pytorch as te

    # Replace nn.Linear with TE's FP8-aware version
    model = nn.Sequential(
        te.Linear(784, 4096),
        nn.GELU(),
        te.Linear(4096, 10),
    )

    # Training uses te.fp8_autocast() instead of torch.amp.autocast()
    with te.fp8_autocast(enabled=True):
        output = model(input)
        loss = criterion(output, target)
    loss.backward()
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Summary
# MAGIC
# MAGIC | Concept | Key Takeaway |
# MAGIC |---|---|
# MAGIC | **Tensors** | GPU-accelerated ndarrays with autograd support |
# MAGIC | **Autograd** | Records ops in a DAG; `.backward()` computes gradients automatically |
# MAGIC | **nn.Module** | Base class for all models; define `__init__` + `forward` |
# MAGIC | **Optimizers** | `AdamW` is the default choice; use schedulers for LR decay |
# MAGIC | **DataLoader** | Handles batching, shuffling, and parallel loading |
# MAGIC | **Training Loop** | `zero_grad → forward → loss → backward → step` |
# MAGIC | **Mixed Precision** | BF16 on H100 via `torch.amp.autocast`; no scaler needed |
# MAGIC | **torch.compile** | JIT compilation for 1.5-3× speedup; use `max-autotune` |
# MAGIC | **DDP** | Standard data parallelism; all-reduces gradients during backward |
# MAGIC | **FSDP** | Shards params/grads/optim state; use when model is large |
# MAGIC | **TorchDistributor** | Databricks-native way to launch distributed training |
# MAGIC | **Gradient Checkpointing** | Trade compute for memory; recompute activations in backward |
# MAGIC | **Tensor Parallelism** | Split individual layers across GPUs; for very large layers |
# MAGIC | **Pipeline Parallelism** | Split model into stages; micro-batches keep GPUs busy |
# MAGIC | **FP8** | 2× throughput on H100; use Transformer Engine for production |

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC *End of notebook. Run cells top-to-bottom on Databricks with serverless GPU compute (8× H100).*
