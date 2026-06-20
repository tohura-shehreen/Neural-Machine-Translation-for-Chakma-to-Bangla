# 🌐 Neural Machine Translation for Chakma–Bangla
### An Exploration of Low-Resource Techniques for Model Optimization

> **BRAC University | Department of Computer Science and Engineering | June 2026**

---

## 👥 Team

| Name | Role |
|------|------|
| Md. Fahim Muntasir | Author |
| Junnabi Chakma | Author |
| Maisha Meherin | Author |
| Tohura Shehreen | Author |

**Supervisor:** Dr. Amitabha Chakrabarty — Professor, CSE, BRAC University  
**Co-Supervisor:** Ariyan Hossain — Lecturer, CSE, BRAC University

---

## 📌 Overview

Chakma is a critically under-resourced Indo-Aryan language spoken by 500K+ people across Bangladesh, Northeast India, and Myanmar. Despite its cultural significance, it has almost no digital NLP tools.

This project builds a **Neural Machine Translation (NMT)** system for **Chakma → Bangla** translation using fine-tuning and **Iterative Back-Translation (IBT)** to overcome extreme data scarcity.

---

## 🏆 Key Results

| Model | BLEU | chrF | METEOR |
|-------|------|------|--------|
| Base BanglaT5 | 14.57 | 43.41 | 33.13 |
| **IBT Iteration 1 (Best ⭐)** | **19.00** | **51.71** | **40.25** |
| IBT Iteration 2 | 18.01 | 51.59 | 39.74 |

> ✅ **+30.4% BLEU improvement** over the base model (statistically significant, p = 0.0000)  
> ✅ Outperforms all fine-tuned baselines from ChakmaNMT (2026)  
> ✅ Matches GPT-4.1 ICL performance (+1.20 BLEU over best prior fine-tuned system)

---

## 🔬 Methodology

### Model
- **BanglaT5** (`csebuetnlp/banglat5`) — T5 encoder-decoder pre-trained on large Bangla corpus
- Fine-tuned for Chakma → Bangla (forward) and Bangla → Chakma (backward) directions

### Data
- **17,037** parallel Chakma–Bangla sentence pairs
- **38,032** monolingual Chakma sentences (after cleaning)
- **50,000** monolingual Bangla sentences (BanglaNMT corpus, capped)

### Pipeline
```
Chakma script → Transliteration (Aksharamukha) → BanglaT5 Tokenizer
     ↓
Fine-tune base model (CCP→BN)
     ↓
IBT: Generate synthetic BN → Train BN→CCP backward → Generate synthetic CCP
     ↓
Retrain forward model on Gold (2×) + Synthetic data
     ↓
Evaluate: BLEU / chrF / METEOR / WER
```

### Key Engineering Decisions
| Technique | Why It Matters |
|-----------|---------------|
| **Anchor Repetition (2×)** | Raises real data share from 24% → 39%, stabilizing gradient flow |
| **Length-Ratio Filter (≤ 2.5)** | Removes hallucinated/truncated synthetic pairs; only 0.06% of gold flagged |
| **Prefix Stripping** | Prevents spurious BanglaT5 task tokens in output |
| **Early Stopping (patience=3)** | Prevents overfitting to synthetic distribution |

---

## 📁 Repository Structure

```
├── README.md
├── presentation.pdf          # Full project presentation with methodology & results
├── Final_base.ipynb          # base model training
└── updated_BT.ipynb          # IBT pipeline
```

---

## 📊 Findings

- **One IBT iteration is optimal** — Iteration 2 regresses (−0.99 BLEU) due to noise cascade from cascaded back-translation
- **Domain gap is the main challenge** — Val BLEU 55.98 vs Test BLEU 14.71 (OOD news domain)
- **chrF is the most stable metric** across iterations; BLEU is most sensitive to synthetic noise
- Anchor repetition is a validated technique for stabilizing IBT in low-resource settings

---

## 🛠️ Tech Stack

`Python` · `PyTorch` · `HuggingFace Transformers` · `BanglaT5` · `sacrebleu` · `Aksharamukha`

---

## 📄 Presentation

The [`presentation.pdf`](./presentation.pdf) contains the full project walkthrough including:
- Background & motivation
- Dataset collection & preprocessing
- Experimental workflow (all 3 phases)
- Results, error analysis, and comparison with prior work

---

## 🌍 Societal Impact

This work contributes to **language preservation** for an endangered script, enabling digital tools for Chakma-speaking communities to access education, governance, and legal resources in Bangla.

---

*BRAC University — CSE Department — June 2026*
