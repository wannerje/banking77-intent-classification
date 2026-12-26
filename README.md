# Banking77 - intent classification benchmark

This project benchmarks different approaches to intent classification on [PolyAI's Banking77](https://huggingface.co/datasets/PolyAI/banking77) dataset: customer messages to a bank, sorted into 77 intents. It compares six models, frozen and fine-tuned (fully or with LoRA): BERT-large, DeBERTa-v3-large and Qwen3 in four sizes (0.6B, 1.7B, 4B and 8B). It also tests learnable pooling on two of them: DeBERTa-v3-large, frozen and fine-tuned, and fine-tuned Qwen3-4B (since it was the best model).

🎯 Final accuracy: **94.65%** & macro-F1: **94.66%**

🏆 Best model: Qwen3-4B + LoRA + vector attention pooling

*Both are measured on the official test set: 3,080 messages, balanced with 40 per intent.*

## Summary

From baseline to best model:

| Step | Model | Trainable | Accuracy (%) | Macro-F1 (%) |
|:---|:---|---:|---:|---:|
| Baseline | BERT-large, frozen, mean pooling | 1.13M | 90.03 ± 0.36 | 90.04 |
| Fine-tune with LoRA | BERT-large, LoRA, mean pooling | 8.2M | 93.19 ± 0.10 | 93.18 |
| Larger model | Qwen3-4B, LoRA, mean pooling | 35.7M | 94.17 ± 0.08 | 94.16 |
| Better pooling | Qwen3-4B, LoRA, vector attention | 37.0M | **94.65 ± 0.21** | **94.66** |

Mean of 3 seeds, ± is the standard deviation.

## Benchmark results

All models use the 10,003 training messages. Settings were chosen on a 10% validation split of train, never on test. Results are the mean of 3 seeds on the test set.

### 1. Frozen vs. fine-tuned with LoRA

**Fine-tuning gives the largest gain.** It adds 3.2 points (BERT-large) to 11.3 points (DeBERTa-v3-large) over the same model left frozen. Every model averages its token vectors (mean pooling) and uses the same MLP classifier on top: its hidden size, dropout and learning rate were tuned once on frozen BERT-large and reused for all models, frozen and fine-tuned.

<img src="figures/frozen-vs-finetuned.svg" width="100%" alt="Test accuracy of six models, frozen and fine-tuned with LoRA. BERT-large goes from 90.0 to 93.2%, DeBERTa-v3-large from 82.1 to 93.4%, Qwen3-0.6B from 88.7 to 93.1%, Qwen3-1.7B from 89.4 to 93.6%, Qwen3-4B from 87.5 to 94.2% and Qwen3-8B from 90.0 to 94.1%.">

**LoRA does almost as well as training every weight.** It trains about 2% of the weights and loses 0.3 to 0.6 points, which is within noise:

| Model | LoRA (%) | All weights (%) | Weights LoRA trains |
|:---|---:|---:|---:|
| BERT-large | 93.19 ± 0.10 | 93.59 ± 0.23 | 8.2M of 335M (2.4%) |
| DeBERTa-v3-large | 93.40 ± 0.49 | 93.95 ± 0.21 | 8.2M of 435M (1.9%) |
| Qwen3-0.6B | 93.11 ± 0.10 | 93.38 ± 0.19 | 11.2M of 597M (1.9%) |

The catch is speed: with the adapters kept as separate layers, a BERT-large message takes 24 ms instead of 11. Merging them into the weights removes that cost.

**Once fine-tuned, the choice of model matters little.** All six land within 1.1 points of each other. Qwen3-4B gets about 30 more messages right than BERT-large, out of 3,080, but takes over 3 times longer per message. I would pick BERT-large for most uses.

The graph plots each model's test accuracy against its time per message, with the LoRA adapters merged into the weights, so every model runs at the speed of a normal model of its size.

![Test accuracy against time per message for six models fine-tuned with LoRA, adapters merged. BERT-large is the fastest at 11.4 ms, and Qwen3-4B the most accurate at 94.2% and 38.3 ms.](figures/accuracy-vs-speed.svg)

| Model | Accuracy (%) | Trainable | Time per message, merged | Adapters separate | Memory |
|:---|---:|---:|---:|---:|---:|
| BERT-large | 93.19 ± 0.10 | 8.2M | **11.4 ms** | 25.8 ms | 1.5 GB |
| DeBERTa-v3-large | 93.40 ± 0.49 | 8.2M | 32.5 ms | 51.9 ms | 2.3 GB |
| Qwen3-0.6B | 93.11 ± 0.10 | 11.2M | 30.7 ms | 54.8 ms | **1.3 GB** |
| Qwen3-1.7B | 93.61 ± 0.21 | 19.6M | 30.3 ms | 55.6 ms | 3.7 GB |
| Qwen3-4B | **94.17 ± 0.08** | 35.7M | 38.3 ms | 73.0 ms | 8.5 GB |
| Qwen3-8B | 94.09 ± 0.03 | 47.9M | 39.5 ms | 73.0 ms | 15.7 GB |

All rows are fine-tuned with LoRA, as in the graph. Memory was measured on BERT-large and DeBERTa trained on all weights and on Qwen3 with separate adapters; a merged model has the same weights, so it needs about the same.

### 2. Vector attention pooling

**Why look at the whole sentence differently.** Mean pooling gives every token the same weight. Vector attention learns how much each token counts, separately for each feature of its vector, so the classifier can lean on the words that matter. It adds only a small layer (0.5M weights on DeBERTa-v3-large, 1.3M on Qwen3-4B).

| Model | Training | Mean (%) | Vector attention (%) |
|:---|:---|---:|---:|
| DeBERTa-v3-large | frozen | 82.11 ± 0.42 | 90.03 ± 0.41 |
| DeBERTa-v3-large | all weights | 93.95 ± 0.21 | 94.02 ± 0.31 |
| Qwen3-4B | LoRA | 94.14 ± 0.28 | **94.65 ± 0.21** |

**It helps most when the model stays frozen:** +7.9 points on DeBERTa-v3-large, whose averaged vectors are poor. Once the model is fine-tuned, it can learn to put the useful information into its token vectors itself, so vector attention adds half a point at most, within noise. On Qwen3-4B it still wins for every seed and gives my best result.

Vector attention has its own classifier settings, so not all of the gain comes from pooling. All rows are the mean of 3 seeds. DeBERTa ran on an RTX PRO 5000 and Qwen3-4B on an RTX 4090, so compare rows only within a model.

## Run

You need [uv](https://docs.astral.sh/uv/), and preferably an NVIDIA GPU for fine-tuning.

```bash
uv sync
uv run train.py --pooling vector   # frozen BERT-large
uv run finetune.py                 # fine-tuned BERT-large
uv run scripts/compare.py          # table of your runs
```

The best model, which needs about 32 GB of GPU memory to train:

```bash
uv run finetune.py --checkpoint Qwen/Qwen3-4B-Base --dtype bfloat16 \
  --lora-rank 16 --lr 2e-4 --pooling vector
```

## References

1. Casanueva, I., Temčinas, T., Gerz, D., Henderson, M., & Vulić, I. (2020). [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807). *NLP4ConvAI Workshop, ACL 2020*.
2. PolyAI (2020). [Banking77](https://huggingface.co/datasets/PolyAI/banking77) [Dataset]. Hugging Face.
3. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805). *NAACL 2019*.
4. He, P., Gao, J., & Chen, W. (2023). [DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing](https://arxiv.org/abs/2111.09543). *ICLR 2023*.
5. Qwen Team (2025). [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388). *arXiv:2505.09388*.
6. Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). *ICLR 2022*.
7. Shen, T., Zhou, T., Long, G., Jiang, J., Pan, S., & Zhang, C. (2018). [DiSAN: Directional Self-Attention Network for RNN/CNN-Free Language Understanding](https://arxiv.org/abs/1709.04696). *AAAI 2018*. (vector attention pooling)
