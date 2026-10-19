# Leyendas de figura (inglés, listas para main.tex)

Datos: `figs/data/figdata.json`, generado por `figs/extraer_datos.py` desde los entregables de cómputo. Figuras: `figs/fig1.py`, `figs/fig2.py`, con estilo común en `figs/estilo.py`.

## Figure 1

```latex
\caption{\textbf{Four dissociations.}
\textbf{a}, Internal language. Logit-lens mass on clinical terms (clean v2 targets) in the deepest quarter of layers, split into the reasoning segment (inside \texttt{<think>}) and the answer segment (after \texttt{</think>}), for Qwen3.5-9B base, SFT and SFT+GRPO (100 EUNACOM questions, generation up to 4,096 tokens). Reasoning is computed internally in English (51--65\%) at every training stage; Spanish mass appears only in the answer segment.
\textbf{b}, Uncertainty signals. AUROC for detecting errors on EUNACOM (n = 1,229). Verbalized confidence of SFT+GRPO is at chance (0.504). Single-pass G-NLL is measured under one pipeline (GB10): it falls from base to SFT and returns to base level with WiSE-FT at $\alpha = 0.9$ (error bar: 95\% bootstrap CI). Semantic entropy (SE) uses K = 10 sampled passes with independent option shuffles, under the same GB10 pipeline for base and interpolate; unlike G-NLL, SE is not fully recovered at $\alpha = 0.9$ (0.760 vs 0.802; paired $\Delta$ $-0.043$, 95\% CI $-0.082$ to $-0.006$). Most sampled passes are truncated at 1,024 tokens in both models. Dotted line, chance; dashed line, the 0.65 success criterion.
\textbf{c}, Eliminating the correct option. Accuracy on the original items (filled) and on the none-of-the-above variant, where the correct option is replaced by ``none of the above'' (open), for selected models from the 20-model, six-condition matrix. All models lose 20--57 points; our checkpoints are in red. $\dagger$ Distillation teacher, not an independent model.
\textbf{d}, Reasoning regime. Exact-match F1 on DisTEMIST without a reasoning budget and with a 2,048-token budget (corrected harness). Models that never close their reasoning (base, SFT) go from near zero to 0.49 with the budget, and the budget does not hurt any model. The cross marks the value from the earlier, buggy harness (0.156), which had suggested a collapse of SFT v7; it is retracted.}
```

## Figure 2

```latex
\caption{\textbf{Internal language across training, and the WiSE-FT trade-off.}
\textbf{a}, Logit-lens mass on clinical terms (clean v2 targets) by normalized depth band, plus the output layer (``out''), in English (grey) and Spanish (red), for three checkpoints of each family (EUNACOM, n = 1,229, generation up to 1,024 tokens). In Qwen3.5-9B, the deep layers are English and SFT and GRPO leave the profile unchanged. In Llama-3.1-8B, SFT moves the deep layers from English to Spanish (English 18.2 $\rightarrow$ 5.2\%), and GRPO leaves the profile unchanged.
\textbf{b}, Weight-space interpolation $\theta = \alpha\,\theta_{\text{base}} + (1-\alpha)\,\theta_{\text{SFT}}$. Accuracy (left axis; mean $\pm$ s.d. over five option orders) and NLL (right axis) on EUNACOM. $\alpha = 0$ and $\alpha = 1$ are published single-protocol values; intermediate points were measured on GB10. Accuracy stays on a plateau (0.863--0.875) up to $\alpha = 0.9$ while NLL drops from 3.2 to 0.96; $\alpha = 0.9$ (circled) is the best point on accuracy, majority vote, NLL, ECE and Brier.}
```

**Notas para quien edite.**
- La mezcla de hardware se declara en las leyendas.
  - Fig. 1b: todas las G-NLL salen del pipeline GB10.
  - Fig. 1c: matriz A.4 del cluster.
  - Fig. 2b: extremos de A.2 del cluster y puntos intermedios del GB10.
- Fig. 1b: la etiqueta «verbalized» corresponde a lo que HISTORIA llama «confianza verbalizada» (0.504).
- Si el texto del paper la define como −log p(letra), conviene renombrarla a «letter confidence».
