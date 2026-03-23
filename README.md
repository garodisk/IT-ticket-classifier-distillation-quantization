# IT Ticket Classifier with Knowledge Distillation & Quantization

A hands-on collection of Jupyter notebooks demonstrating **Knowledge Distillation** and **Post-Training Quantization** for an IT ticket classification system.

## Features

- **Knowledge Distillation**: Compress BERT to DistilBERT with minimal accuracy loss
- **Post-Training Quantization**: Compare FP32, FP16, and INT4 inference
- **Teacher Model Training**: Train BERT classifier on 47.8k IT service tickets
- **Dynamic Padding**: Efficient batch-level padding for training

## Quick Start

### Installation

```bash
pip install transformers>=4.57 datasets>=4.0 peft>=0.18
pip install accelerate bitsandbytes evaluate scikit-learn
pip install seaborn matplotlib tensorboard wandb
```

### Requirements

- Python >= 3.10
- PyTorch >= 2.0
- CUDA >= 11.8
- GPU with 16GB+ VRAM (T4, V100, A100, or RTX 3090/4090)

## Notebooks

| Notebook | Description | Model | Key Output |
|----------|-------------|-------|------------|
| `Distillation_part_1.ipynb` | IT ticket dataset preparation | - | Stratified train/val/test splits |
| `Distillation_part_2.ipynb` | BERT classifier training | BERT-base | 88% accuracy, 88% F1 |
| `Distillation_part_2_train_pooler_only.ipynb` | Frozen encoder training | BERT-base | Pooler-only fine-tuning |
| `Distilliation_Part_IV.ipynb` | Quantization comparison | DistilBERT | FP32 vs FP16 vs INT4 |

## Results Summary

### Distillation (BERT Classification)
| Metric | Value |
|--------|-------|
| Test Accuracy | 88.2% |
| Test F1 (Macro) | 87.9% |

### Quantization Comparison
| Format | Memory | Accuracy |
|--------|--------|----------|
| FP32 | 255 MB | 88.52% |
| FP16 | 128 MB | 88.52% |
| INT4 | 66 MB | 88.43% |

## Models on HuggingFace

| Model | Link |
|-------|------|
| BERT IT Classifier | [saketgarodia1/bert-IT-ticket-classifier](https://huggingface.co/saketgarodia1/bert-IT-ticket-classifier) |
| DistilBERT Student | [saketgarodia1/bert-it-ticket-student](https://huggingface.co/saketgarodia1/bert-it-ticket-student) |
| DistilBERT 4-bit | [saketgarodia1/distilbert-IT-ticket-student-4bit](https://huggingface.co/saketgarodia1/distilbert-IT-ticket-student-4bit) |

## Datasets

| Dataset | Size | Link |
|---------|------|------|
| IT Service Tickets | 47.8k | [saketgarodia1/IT-service-topic-classification-data](https://huggingface.co/datasets/saketgarodia1/IT-service-topic-classification-data) |

## Documentation

See [guide.md](guide.md) for a detailed technical walkthrough of each notebook, including:
- Step-by-step explanations of each technique
- Hyperparameter choices and their effects
- Code snippets with commentary
- Best practices and common pitfalls

## Project Structure

```
.
├── README.md
├── guide.md
├── Distillation_part_1.ipynb
├── Distillation_part_2.ipynb
├── Distillation_part_2_train_pooler_only.ipynb
└── Distilliation_Part_IV.ipynb
```

## Recommended Learning Path

1. **Beginner**: Start with `Distillation_part_1.ipynb` to understand data preparation
2. **Intermediate**: Move to `Distillation_part_2.ipynb` for full model training
3. **Advanced**: Explore `Distilliation_Part_IV.ipynb` for quantization techniques

## Key Techniques Covered

- **Knowledge Distillation**: Transfer learning from BERT to DistilBERT
- **Gradient Checkpointing**: Memory-efficient training
- **Dynamic Padding**: Batch-level padding efficiency
- **NF4 Quantization**: NormalFloat4 for transformers
- **Pooler-Only Training**: Efficient fine-tuning with frozen encoder

## License

MIT

## Acknowledgments

- [Hugging Face](https://huggingface.co/) for transformers and peft libraries
