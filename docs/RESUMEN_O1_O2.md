# Resumen: experimentos opcionales O1 y O2 (19-oct-2026)

Los dos son experimentos de cierre sobre **d09**, el modelo interpolado WiSE-FT con α = 0.9 (90 % base y 10 % SFT v9), que es candidato a checkpoint principal. Ambos se corrieron en las DGX Spark (GB10), con el arnés @cdd58ed sin modificar y los pesos verificados por sha256:
- base: `704bfea6…`;
- d09: `585da3ec…`.

Detalle completo en BITACORA §GRPO-27 y §GRPO-28.

---

## O1: ¿d09 recupera la entropía semántica del base?

**Pregunta.** En C1 vimos que d09 recupera la señal de incertidumbre de una sola pasada (G-NLL) al nivel del base: 0.704 contra 0.718, diferencia no significativa. Faltaba la otra señal, la entropía semántica (SE), porque al base nunca se le había medido con el mismo pipeline que a d09.

**Qué se hizo.**
- Se corrió el base con exactamente el protocolo de d09: `uq/se_gen.py`, 10 muestras por pregunta (T = 0.6, top-p 0.9, máximo 1024 tokens).
- Cada muestra lleva su propio orden de opciones, y los archivos de barajado son los mismos que usó d09.
- La prueba es EUNACOM original, 1229 preguntas.

**Resultado.**

| modelo | SE AUROC (K = 10) | ECE | Brier | voto mayoritario | SE AUROC (K = 4) |
|---|---:|---:|---:|---:|---:|
| base | **0.802** | 0.019 | 0.085 | 0.881 | 0.747 |
| d09 | **0.760** | 0.032 | 0.093 | 0.888 | 0.721 |

- La diferencia base − d09 es **+0.043**, con IC95 de +0.006 a +0.082. Es significativa.
- **Conclusión:** la interpolación recupera la G-NLL del base, pero **no del todo la entropía semántica**.
- **Frase para la nota de la Tabla 3:** «semantic entropy of the interpolate vs base under one pipeline: 0.760 vs 0.802».

**Advertencia sobre truncación.** Con 1024 tokens, casi ninguna muestra alcanza a terminar el razonamiento: el base deja sin terminar el 97.7 % y d09 el 90.1%.
- El «~26 % sin terminar» que se esperaba corresponde a otro protocolo: greedy con 4096 tokens.
- Se decidió usar todas las muestras, también las truncadas, igual que en d09. Así la comparación es pareja, pero la SE mide sobre todo cuánto varía la respuesta tras un razonamiento cortado. Hay que declararlo como límite en el paper.
- Sensibilidad: en las preguntas con mayoría de muestras truncadas el resultado se repite (0.801 contra 0.756). Con solo las muestras terminadas no se puede calcular en el base: quedan 58 preguntas y todas son correctas.

**Corrección encontrada en el camino.** Las cifras publicadas del base, de la tanda del cluster, se generaron con un máximo de 3072 tokens y no de 1024, como se había escrito en C1. Ya está corregido en `c1_alpha09.md` y en §GRPO-27.

---

## O2: ¿a d09 le cuesta razonar en español?

**Pregunta.** En el experimento 4, obligar a los modelos SFT y GRPO a razonar en español les costaba unos 2 puntos de accuracy frente a dejarlos libres. ¿Ese costo persiste en el modelo interpolado?

**Qué se hizo.**
- Se usó el mismo diseño que el exp. 4: tres condiciones sobre las mismas 1229 preguntas, comparadas pregunta a pregunta.
  - **A:** razonamiento libre.
  - **B:** razonamiento iniciado con «Analicemos este caso paso a paso.».
  - **C:** razonamiento iniciado con «Let's analyze this case step by step.».
- Decodificación greedy con un máximo de 4096 tokens.

**¿Funcionó la manipulación?** Sí. Con B, el 100 % de los razonamientos sale en español, y con C el 100 % en inglés.

**Hallazgo inesperado.** En la condición libre, d09 razona en español el **52 %** de las veces sin que se le pida. Los modelos SFT y GRPO lo hacían el 0 %.

**Resultado.**

| condición | accuracy | NLL | ECE |
|---|---:|---:|---:|
| A · libre | 0.867 | 0.980 | 0.118 |
| B · español | 0.871 | 1.073 | 0.124 |
| C · inglés | 0.880 | 0.816 | 0.102 |

| modelo | B − A (forzar español) | p |
|---|---:|---:|
| qwen_grpo (exp. 4) | −2.0 pts | 0.020 |
| control (exp. 4) | −2.4 pts | 0.002 |
| **d09** | **+0.3 pts** | 0.76 |

**Conclusión.** Aplica la lectura (ii): «la interpolación hacia el base también disuelve el costo del idioma interno».

**Matices.**
- La desaparición del costo se explica en parte porque d09 ya razona en español la mitad del tiempo, así que forzarlo cambia poco. En las preguntas donde habría razonado en inglés, forzar el español cuesta −1.5 puntos (no significativo, n = 585).
- El inglés sigue siendo la mejor condición: tiene la mejor accuracy y calibración, y entre las preguntas que terminan en B y en C, C gana por +1.2 puntos (p = 0.013).

---

## Qué cambia para el paper

1. **Incertidumbre.** «WiSE-FT α = 0.9 recupera la señal del base» vale para la G-NLL (una pasada), no para la entropía semántica: 0.760 contra 0.802.
2. **Idioma.** El costo de forzar el razonamiento en español sigue valiendo para SFT y GRPO. En el modelo interpolado desaparece, y además el interpolado razona en español la mitad del tiempo por su cuenta.
3. **Pendiente.** Hay que reconciliar esto con HISTORIA §8, que da el idioma por «descartado (−1.0 punto)». También falta confirmar a qué sección de `main.tex` (R3 o R6) corresponde O2.

Archivos: `~/higia_runs/o1/o1_se_base.md`, `~/higia_runs/o2/o2_d09_prefill.md` y BITACORA §GRPO-27/28.
