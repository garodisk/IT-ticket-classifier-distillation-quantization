# IT Ticket Classifier: Complete Technical Guide

This guide provides an in-depth walkthrough of **Knowledge Distillation** and **Post-Training Quantization** techniques demonstrated in this repository, applied to an IT ticket classification system.

---

## Table of Contents

1. [Introduction](#introduction)
2. [Prerequisites](#prerequisites)
3. [Part 1: Dataset Preparation](#part-1-dataset-preparation)
4. [Part 2: Teacher Model Training](#part-2-teacher-model-training)
5. [Part 3: Pooler-Only Training](#part-3-pooler-only-training)
6. [Part 4: Post-Training Quantization](#part-4-post-training-quantization)
7. [Published Models & Datasets](#published-models--datasets)
8. [Key Libraries & Concepts](#key-libraries--concepts)
9. [Recommended Learning Path](#recommended-learning-path)

---

## Introduction

### What This Repository Teaches

This repository demonstrates how to build an efficient IT ticket classification system using knowledge distillation and quantization techniques:

| Technique | Purpose | When to Use |
|-----------|---------|-------------|
| **Knowledge Distillation** | Compress large models into smaller ones | When you need efficiency for deployment |
| **Post-Training Quantization** | Reduce model memory footprint | When deploying to resource-constrained environments |

### What You'll Learn

- How to prepare and split a real-world IT ticket dataset
- How to train a BERT teacher model for text classification
- How to distill knowledge from BERT to DistilBERT for 4x memory reduction
- How to apply post-training quantization (FP16, INT4) with minimal accuracy loss
- Best practices for efficient model deployment

---

## Prerequisites

### Hardware Requirements
- **GPU**: NVIDIA GPU with 16GB+ VRAM (T4, V100, A100, or RTX 3090/4090)
- **RAM**: 16GB+ system memory
- **Storage**: 20GB+ for model checkpoints

### Software Requirements
```bash
Python >= 3.10
PyTorch >= 2.0
CUDA >= 11.8
```

### Core Libraries
```bash
pip install transformers>=4.57 datasets>=4.0 peft>=0.18
pip install accelerate bitsandbytes evaluate scikit-learn
pip install seaborn matplotlib tensorboard wandb
```

---

## Part 1: Dataset Preparation

**Notebook**: `Distillation_part_1.ipynb`

### Dataset Overview

| Property | Value |
|----------|-------|
| Source | IT Service Tickets |
| Total Samples | 47,837 |
| Classes | 8 categories |
| Task | Multi-class text classification |

### Class Distribution

| Class | Count | Percentage |
|-------|-------|------------|
| Hardware | 13,617 | 28.4% |
| HR Support | 10,915 | 22.8% |
| Access | 7,125 | 14.9% |
| Miscellaneous | 7,060 | 14.7% |
| Storage | 2,777 | 5.8% |
| Purchase | 2,464 | 5.1% |
| Internal Project | 2,119 | 4.4% |
| Administrative rights | 1,760 | 3.7% |

### Stratified Splitting

```python
from sklearn.model_selection import train_test_split

# Stratified split preserves class proportions across splits
train, temp = train_test_split(df, test_size=0.3, stratify=df['Topic_group'])
val, test = train_test_split(temp, test_size=0.5, stratify=temp['Topic_group'])

# Result: Train (70%), Validation (15%), Test (15%)
```

**Output**: Dataset published to `saketgarodia1/IT-service-topic-classification-data`

---

## Part 2: Teacher Model Training

**Notebook**: `Distillation_part_2.ipynb`

### Model Architecture

```
BertForSequenceClassification
├── BertModel (109.5M params)
│   ├── Embeddings: word + position + token_type
│   ├── Encoder: 12 transformer layers
│   └── Pooler: [CLS] token projection
└── Classifier: Linear(768 → 8)
```

### Training Configuration

```python
TrainingArguments(
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    learning_rate=2e-5,
    lr_scheduler_type="linear",
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
)
```

### Dynamic Padding

```python
# Instead of padding all sequences to max_length during preprocessing:
tokenizer(text, truncation=True, padding=False, max_length=256)

# Pad dynamically per-batch using DataCollatorWithPadding:
collator = DataCollatorWithPadding(tokenizer)
```

This approach is more memory-efficient as shorter batches use less memory.

### Results

| Metric | Pre-Training | Post-Training |
|--------|--------------|---------------|
| Accuracy | 0.160 | 0.882 |
| F1 Macro | 0.072 | 0.879 |
| Eval Loss | - | 0.418 |

### Per-Class Analysis

**Strongest Classes** (by recall):
- Hardware: 88%
- HR Support: 88%
- Access: 91%

**Strongest Classes** (by precision):
- Purchase: 95%
- Storage: 94%

**Output**: Model published to `saketgarodia1/bert-IT-ticket-classifier`

---

## Part 3: Pooler-Only Training

**Notebook**: `Distillation_part_2_train_pooler_only.ipynb`

This notebook demonstrates training only the classification head while keeping the BERT encoder frozen:

```python
# Freeze all BERT encoder layers
for name, param in model.bert.named_parameters():
    param.requires_grad = False

# Unfreeze pooler layer
for name, param in model.bert.named_parameters():
    if "pooler" in name:
        param.requires_grad = True

# Classifier is always trainable
for name, param in model.named_parameters():
    if "classifier" in name:
        param.requires_grad = True
```

**Trainable parameters**: ~590K (vs 109M for full fine-tuning)

This approach:
- Trains ~200x faster
- Uses less memory
- Works well when pre-trained representations are already strong
- Achieves ~52% accuracy (vs 88% for full fine-tuning) - demonstrating the value of full fine-tuning

---

## Part 4: Post-Training Quantization

**Notebook**: `Distilliation_Part_IV.ipynb`

This notebook compares inference performance across different precision formats:

### Quantization Comparison

| Format | Memory | Val Accuracy | Val F1 | Test Accuracy | Test F1 |
|--------|--------|--------------|--------|---------------|---------|
| FP32 | 255 MB | 0.8852 | 0.8848 | 0.8786 | 0.8755 |
| FP16 | 128 MB | 0.8852 | 0.8848 | 0.8785 | 0.8754 |
| INT4 (NF4) | 66 MB | 0.8843 | 0.8824 | 0.8799 | 0.8755 |

**Key Insight**: 4x memory reduction with <0.1% accuracy loss using NF4 quantization.

### Why Some Parameters Stay in FP16

The notebook explains why embeddings, biases, and LayerNorm parameters are NOT quantized:

**Embeddings** (23.4M params):
- Represent semantic meaning of tokens
- Quantization destroys synonym relationships and semantic topology
- Causes 20-40% accuracy loss if quantized

**Biases** (768 params per layer):
- Control activation offsets
- Tiny memory footprint
- High sensitivity to rounding errors

**LayerNorm gamma/beta**:
- Critical for training stability
- Small errors compound across layers
- Cause gradient instability if quantized

### 4-bit Configuration

```python
nf4_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",        # NormalFloat4
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,   # Double quantization for scales
)

model = AutoModelForSequenceClassification.from_pretrained(
    model_id,
    quantization_config=nf4_config,
    device_map="auto",
)
```

**Output**: Model published to `saketgarodia1/distilbert-IT-ticket-student-4bit`

---

## Published Models & Datasets

### Models on HuggingFace

| Model | Type | Base | Task |
|-------|------|------|------|
| [bert-IT-ticket-classifier](https://huggingface.co/saketgarodia1/bert-IT-ticket-classifier) | Full Model | BERT-base | IT Ticket Classification |
| [bert-it-ticket-student](https://huggingface.co/saketgarodia1/bert-it-ticket-student) | Distilled | DistilBERT | IT Ticket Classification |
| [distilbert-IT-ticket-student-4bit](https://huggingface.co/saketgarodia1/distilbert-IT-ticket-student-4bit) | Quantized | DistilBERT | IT Ticket Classification |

### Datasets on HuggingFace

| Dataset | Size | Task |
|---------|------|------|
| [IT-service-topic-classification-data](https://huggingface.co/datasets/saketgarodia1/IT-service-topic-classification-data) | 47.8k | Text Classification |

---

## Key Libraries & Concepts

### Core Libraries

| Library | Purpose | Key Features |
|---------|---------|--------------|
| `transformers` | Model loading, training | AutoModel, Trainer, Pipeline |
| `peft` | Parameter-efficient fine-tuning | LoRA, QLoRA |
| `bitsandbytes` | Quantization | 4-bit NF4, 8-bit INT8 |
| `accelerate` | Distributed training | Multi-GPU, mixed precision |
| `datasets` | Data loading | HuggingFace Hub integration |

### Important Concepts

#### Gradient Checkpointing
Trades compute for memory by recomputing activations during backward pass instead of storing them:
```python
model.gradient_checkpointing_enable()
```

#### Gradient Accumulation
Simulates larger batch sizes on limited hardware:
```python
# Effective batch = per_device_batch * accumulation_steps
# 1 * 8 = 8
```

#### Dynamic Padding
Pads sequences to the longest in each batch, not globally:
```python
DataCollatorWithPadding(tokenizer)
```

#### Mixed Precision Training
Uses FP16/BF16 for forward pass, FP32 for gradients:
```python
TrainingArguments(bf16=True)
```

---

## Recommended Learning Path

### Beginner Path
1. **Start with Part 1** - Understand data preparation and stratified splitting
2. **Then Part 2** - Learn full fine-tuning basics with BERT

### Intermediate Path
3. **Part 3** - Understand transfer learning tradeoffs with pooler-only training

### Advanced Path
4. **Part 4** - Master post-training quantization for deployment

---

## Conclusion

This repository demonstrates the complete knowledge distillation and quantization pipeline:

1. **Dataset Preparation** - Stratified splitting for balanced training
2. **Teacher Training** - Full BERT fine-tuning achieving 88% accuracy
3. **Model Compression** - Distillation to DistilBERT
4. **Quantization** - FP32 → FP16 → INT4 with minimal accuracy loss

The result is a deployable IT ticket classifier with:
- **4x memory reduction** (255 MB → 66 MB)
- **<0.1% accuracy loss** (88.52% → 88.43%)

Happy training!
