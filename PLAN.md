# Implementation Plan — MVTec AD One-Class Anomaly Detection

> Working document for the *Applied Machine Learning* project.
> All source code, identifiers, comments and docstrings stay in **English**; this plan is in Spanish.

---

## 0. Diagnóstico de la idea actual (hechos observados)

Lo que el código **ya hace bien**:

- Implementa un *PatchCore* simplificado (Roth et al., 2022): score de imagen
  `S = max_p min_m ||p - m||_2` sobre un memory bank de parches normales.
- Backbone WideResNet-50-2, capas `layer2` + `layer3` (512 + 1024 = 1536D) con
  *neighborhood average pooling* 3x3, consistente con la receta de PatchCore.
- **Prevención de fuga**: `StandardScaler` y PCA se ajustan solo en train.
- Resultados actuales (image-level AUROC, 1 corrida):

| Categoría | Classic (LBP+GLCM) | Deep 1536D | PCA 128D | PCA 64D |
|---|---|---|---|---|
| carpet | 0.672 | 0.994 | 0.988 | 0.978 |
| bottle | 0.961 | 1.000 | 1.000 | 1.000 |

Brechas frente a la rúbrica:

| Criterio | Estado actual | Brecha |
|---|---|---|
| Problem formulation | Bien acotada | Hipótesis y objetivos medibles no explícitos |
| Data exploration | Solo conteos | Sin visualización de distribución ni análisis textura/objeto |
| Preprocessing | Resize 256 -> CenterCrop 224 | Resolución baja para defectos finos; sin augmentación; GLCM a 32 niveles |
| Feature construction | Deep = features de modelo preexistente | Sin ablasión de capas ni análisis de contribución; Classic 26D débil |
| Models | Solo kNN/memory bank | Sin baseline real, sin coreset, sin híbridos, sin métodos alternativos |
| Evaluation | AUROC de imagen, 2 categorías, 1 semilla | Sin AUROC de píxel ni AUPRO, sin 15 categorías, sin significancia estadística, sin error analysis |
| Research/references | Sin comparación con el estado del arte | Faltan SPADE, PaDiM, CFLOW-AD, FastFlow, WinCLIP, etc. |

---

## 1. Mejor preprocesamiento

1. **Resolución y relación de aspecto (alto impacto, bajo riesgo).**
   Probar entrada {224, 384, 512}; para objetos usar *letterbox* (resize
   preservando aspecto + padding) en lugar de `CenterCrop`, que puede recortar
   defectos en bordes.
2. **Augmentación solo en train (medio, bajo riesgo).**
   Rotaciones de 90 grados, flips (texturas; no invertir orientación en objetos),
   traslación +/-10 px, brillo/contraste +/-0.1, ruido gaussiano sigma ~2-5.
   Nunca augmentar test (fuga semántica).
3. **Multi-escala en extracción (alto).**
   Extraer el backbone a 1x / 1.5x / 2x y concatenar (estilo SPADE/PaDiM).
4. **Classic: subir calidad de descriptores (alto para la rama clásica).**
   GLCM 64/128 niveles + Haralick completo (13 propiedades), LBP multi-radio,
   HOG, banco de filtros de Gabor y momentos de color HSV.
5. **Normalización por categoría (bajo).**
   mean/std del train normal por categoría, manteniendo ImageNet como opción.
6. **Higiene de pipeline.**
   `random_state` fijo, `config.json`, determinismo (`torch.manual_seed`,
   `cudnn.deterministic`).

---

## 2. Validación más extensiva

1. **Métricas de localización:** AUROC de píxel y **AUPRO/PRO**
   (Bergmann et al., 2021). Upsamplear el score de parche a resolución de máscara
   con interpolación bilineal.
2. **Las 15 categorías**, agrupadas en *texture* y *object*; media por grupo y global.
3. **Desglose por tipo de defecto** (AUROC por `color`, `cut`, `hole`, `thread`, ...).
4. **Rigor estadístico:** 5-fold o repeated subsampling -> media +/- std;
   Wilcoxon pareado; F1/P/R en umbral óptimo.
5. **Ablaciones explícitas:** pooling on/off, combinación de capas (l1-l4),
   dimensión PCA {64, 128, 256, 512}, ratio de coreset, resolución, augmentación.
6. **Robustez:** blur/ruido/shift en test y caída de AUROC.
7. **Eficiencia:** latencia por imagen, memoria del banco vs AUROC (Pareto).
8. **Reproducibilidad:** semillas fijas, `metrics.json` completo, `config.json`.

---

## 3. Comparación: reglas estáticas vs. híbridos vs. automatizados

| Familia | Instancias concretas | Entrenamiento | Cómputo | Interpretabilidad | AUROC esperado | Localización | Riesgo |
|---|---|---|---|---|---|---|---|
| **Reglas estáticas** | Umbral fijo sobre energía de textura (GLCM entropy), residual de imagen media, picos FFT, histograma HSV, template matching | Ninguno | Muy bajo (CPU) | Alta | 0.5-0.75 | Mala | Bajo técnico |
| **Aprendizaje clásico** | LBP/GLCM/HOG/Gabor + kNN, OCSVM, IsolationForest, LOF, GMM, Mahalanobis | Train normal | Bajo-medio (CPU) | Alta | 0.6-0.9 | Media | Ingeniería de features |
| **Automatizados** | PatchCore, SPADE, PaDiM, CFLOW-AD/FastFlow, AE/VAE, GAN/difusión, DINOv2/CLIP/WinCLIP | Train normal o pre-entrenado | Alto (GPU) | Baja | 0.95-1.0 | Excelente | Cómputo, caja negra |
| **Híbridos** | (a) feature fusion classic+deep; (b) rank/late fusion de scores; (c) cascade pre-filtro clásico + deep; (d) deep features + detector clásico | Train normal | Medio-alto | Media | >= mejor componente | Media-alta | Integración |

**Diseño justo:** mantener las mismas features y variar solo el detector/regla.

- `kNN` (actual) -> PatchCore.
- `Mahalanobis` (media + covarianza por posición, estilo PaDiM).
- `Coreset k-Center` (PatchCore fiel; hoy falta).
- `OCSVM / IsolationForest` sobre features global-pooled.
- `Static rule` (FFT/GLCM con umbral fijo) como límite inferior.
- `Hybrid`: concat classic+deep y rank-fusion.

---

## 4. Más ideas (gran scope)

- Coreset subsampling (greedy k-Center): bajar el banco de ~1.3 GB a ~100 MB.
- Backbones alternativos: DINOv2, CLIP (WinCLIP), SAM.
- Normalizing flows (CFLOW-AD, FastFlow).
- Anomalías sintéticas (CutPaste, DRAEM).
- Difusión (DDAD/DDPM).
- Generalización entre categorías (held-out category).
- Data efficiency: AUROC vs número de muestras normales.
- Explicabilidad: saliencia, atribución, heatmaps con AUPRO.
- Deployment: cuantización/ONNX/TensorRT, presupuesto de latencia.

---

## 5. Implementation plan (fases priorizadas)

### Fase 1 — Cimientos de validación (mayor ROI en rúbrica, bajo riesgo)

- `src/metrics.py`: AUROC imagen, AUROC píxel, AUPRO/PRO, F1@umbral,
  per-defect-type AUROC, upsampling de score maps.
- `src/experiment.py`: seed/determinismo, carga de config, k-fold,
  media +/- std, Wilcoxon pareado.
- `src/dataset.py`: carga y alineación de máscaras ground-truth.
- `src/evaluate.py`: devolver score maps, máscaras y métricas de píxel.
- `run_experiments.py`: config-driven, iterar categorías, agregar y guardar JSON.
- `configs/default.json`.

### Fase 2 — Preprocesamiento mejorado

- Resolución configurable + letterbox (objetos), augmentación train-only,
  multi-escala.
- Mejora de `classic_features.py` (GLCM 64/128, Haralick completo, LBP
  multi-radio, HOG, Gabor, color).

### Fase 3 — Familias de métodos

- Baselines: Mahalanobis, OCSVM/IsolationForest, coreset k-Center, static-rule.
- Híbridos: feature fusion, rank fusion, cascade.

### Fase 4 — Automatizados avanzados (opcional)

- CFLOW-AD/FastFlow, AE/VAE, DINOv2/CLIP como backbone.

### Fase 5 — Discusión y reporte

- Ablaciones, error analysis, tablas por grupo textura/objeto, figuras
  (ROC, PR, heatmaps con AUPRO).

---

## Recomendación

Priorizar **Fase 1 + Fase 3** (baselines, coreset, Mahalanobis, híbrido) sobre
los mismos features: es lo que más sube *Models*, *Evaluation* y *Research* con
menor esfuerzo. **Fase 2** es la segunda prioridad. **Fase 4** queda como
extensión.

**Riesgo principal:** no comparar métodos con features distintas sin declararlo
(rompería el *fair baseline* de la rúbrica).

---

## 6. Estado de implementación — Fase 1

Implementado y validado:

- `src/metrics.py`: `image_auroc`, `image_average_precision`,
  `f1_at_best_threshold`, `per_defect_type_auroc`, `upsample_score_map`,
  `pixel_auroc`, `aupro` (integrada hasta `fpr_limit`, por defecto 0.3),
  `pixel_metrics`.
- `src/experiment.py`: `set_seed`, `configure_determinism`, `load_config`,
  `kfold_indices`, `summarize`, `paired_wilcoxon`, `save_json`,
  `to_serializable`.
- `src/dataset.py`: `mask_path_for` y `get_mask`, que alinean la máscara
  ground-truth al mismo crop 224x224 que la imagen (interpolación nearest).
- `src/evaluate.py`: conserva los patch score maps, calcula AUROC de píxel,
  AUPRO y F1, añade desglose por tipo de defecto y acepta `seed` para PCA.
- `run_experiments.py`: config-driven (`configs/default.json`), CLI
  (`--config`, `--categories`, `--pca-dims`, `--no-pixel`), agregación global y
  por grupo texture/object; escribe `results/metrics_summary.json` y
  `results/metrics_detailed.json`.
- `configs/default.json`: las 15 categorías por defecto.

Validación realizada:

- `python -m py_compile` sobre todos los módulos: OK.
- Smoke test sintético de `image_auroc`, `f1`, `per_defect`, `pixel_auroc`,
  `aupro` y `upsample_score_map`: OK.
- Corrida real en `carpet` y `bottle`: reproduce el AUROC de imagen original y
  añade PixAUROC, AUPRO, F1 y per-defect. Ejemplos:

| Categoría | Modelo | AUROC img | PixAUROC | AUPRO | F1 |
|---|---|---|---|---|---|
| carpet | Classic | 0.6717 | 0.8948 | 0.6045 | 0.8770 |
| carpet | Deep 1536D | 0.9936 | 0.9885 | 0.9440 | 0.9775 |
| bottle | Classic | 0.9611 | 0.9329 | 0.8355 | 0.9403 |
| bottle | Deep 1536D | 1.0000 | 0.9828 | 0.9420 | 1.0000 |

Pendiente dentro de Fase 1 (siguiente incremento):

- Conectar `kfold_indices` a un modo `--folds N` que reconstruya el memory bank
  por fold y reporte media +/- std por fold. Los utilitarios ya están listos.
- Añadir tests automatizados (`pytest`) para métricas y carga de máscaras.

Cómo ejecutar:

```bash
# Dos categorías (rápido)
python run_experiments.py --categories carpet bottle

# Las 15 categorías del config
python run_experiments.py

# Sin métricas de píxel (más rápido)
python run_experiments.py --categories carpet bottle --no-pixel
```

---

## 7. Estado de implementación — Fase 2

Implementado:

- `src/dataset.py`:
  - Preprocessing configurable (`resize_size`, `crop_size`, `letterbox`).
  - `Letterbox` transform para objetos (preserva aspecto + padding).
  - Augmentación determinista por muestra (`_augment` con semilla `seed + idx`),
    solo en train: rotaciones de 90 grados, flips, traslación, brillo/contraste y
    ruido gaussiano.
  - Salida RGB para features de color y máscaras alineadas al grid de crop.
- `src/classic_features.py`:
  - Descriptor de **112D**: LBP multi-radio (R=1,2,3), GLCM con 6 propiedades
    Haralick x 4 orientaciones, HOG, banco de Gabor y momentos HSV.
- `src/deep_features.py`:
  - Capas configurables (`layers`) y extracción **multi-escala** (`scales`),
    con `output_dim` dinámico (1536D base, 3072D con 1.0 + 1.5).
- `src/evaluate.py`:
  - Propaga preprocessing, dimensión dinámica, máscaras/upsampling según
    `crop_size`, augmentación determinista y semillas.
- `run_experiments.py`:
  - Flags `--resize-size`, `--crop-size`, `--no-augment`, `--scales`,
    `--output-dir`; letterbox automático por categoría de objeto.
- `configs/default.json`:
  - Nuevas claves de preprocessing y features clásicas.

Resultados de la corrida final (carpet + bottle, single-scale):

| Category | Model | Image AUROC | Pixel AUROC | AUPRO | F1 |
|---|---|---|---|---|---|
| carpet | Classic 112D | 0.8210 | 0.9509 | 0.7932 | 0.8842 |
| carpet | Deep 1536D | 0.9988 | 0.9890 | 0.9472 | 0.9889 |
| carpet | PCA 128D | 0.9916 | 0.9898 | 0.9447 | 0.9778 |
| bottle | Classic 112D | 0.9960 | 0.9832 | 0.9280 | 0.9920 |
| bottle | Deep 1536D | 1.0000 | 0.9849 | 0.9469 | 1.0000 |
| bottle | PCA 128D | 1.0000 | 0.9854 | 0.9488 | 1.0000 |

Mejora de Fase 1 a Fase 2 (clásico):

- `carpet`: AUROC imagen 0.6717 -> 0.8210 (+0.1493); AUPRO 0.6045 -> 0.7932 (+0.1887).
- `bottle`: AUROC imagen 0.9611 -> 0.9960 (+0.0349); AUPRO 0.8355 -> 0.9280 (+0.0925).

Ablación multi-escala (bottle, `--scales 1.0 1.5`):

- Deep 3072D: AUROC imagen 1.0000; PCA 128D AUPRO 0.9536; PCA 64D AUPRO 0.9537.
- Coste: 3072D y ~1.9 GB de banco en memoria.

Notebooks:

- Los tres notebooks fueron reescritos/actualizados en **inglés** y ejecutados
  de principio a fin sin errores.
- El notebook principal incluye las secciones 6.2-6.5 (localización, per-defect,
  agregación por grupo y reproducibilidad) y discute las mejoras de Fase 2.

Pendiente para Fase 3:

- Baselines alternativos (Mahalanobis, OCSVM/IsolationForest, coreset k-Center,
  static rules).
- Híbridos (feature fusion, rank fusion, cascade).
- Wiring de `kfold_indices` a un modo `--folds N`.

---

## 8. Fase 2 ampliada — Robustez a adquisición industrial

Implementado:

- `src/corruption.py`: 14 corrupciones de adquisición (blur gaussiano, motion
  blur, defocus, ruido de sensor, perspectiva/tilt, rotación, brillo, contraste,
  gamma, JPEG, baja resolución, viñeteo, glare, color cast, sombras).
- `MVTecDataset`: `augment_profile` (`standard` / `industrial` / `none`) y
  `augment_strength`. La augmentación industrial aplica 1-3 corrupciones
  aleatorias de forma determinista (`seed + idx`), solo en train.
- `run_experiments.py`: flags `--augment-profile`, `--augment-strength`.
- `run_robustness.py`: evalúa AUROC de imagen bajo cada corrupción y severidad,
  y compara perfiles. Guarda `robustness_<category>.json` y `.png`.
- `configs/default.json`: perfil por defecto `industrial`, fuerza 0.5.

Resultados de robustez (`bottle`, deep 1536D, AUROC de imagen limpio = 1.0000):

| Corrupción | Severidad | Standard | Industrial | Δ |
|---|---|---|---|---|
| gaussian_blur | 0.6 | 0.9849 | 0.9984 | +0.0135 |
| motion_blur | 0.6 | 0.9667 | 0.9881 | +0.0214 |
| gaussian_noise | 0.6 | 0.9865 | 0.9992 | +0.0127 |
| perspective | 0.3 | 0.7952 | 0.9937 | +0.1984 |
| perspective | 0.6 | 0.5690 | 0.9833 | +0.4143 |
| jpeg | 0.6 | 1.0000 | 1.0000 | +0.0000 |

El perfil estándar se degrada drásticamente con la cámara fuera de ángulo
(0.5690); el perfil industrial mantiene >0.98.

Trade-off en imagen limpia (AUROC):

| Categoría | Modelo | Standard | Industrial | Δ |
|---|---|---|---|---|
| carpet | Classic 112D | 0.8210 | 0.7757 | -0.0453 |
| carpet | Deep 1536D | 0.9988 | 0.9984 | -0.0004 |
| carpet | PCA 128D | 0.9916 | 0.9956 | +0.0040 |
| carpet | PCA 64D | 0.9767 | 0.9916 | +0.0148 |
| bottle | Classic 112D | 0.9960 | 0.9952 | -0.0008 |
| bottle | Deep 1536D | 1.0000 | 1.0000 | +0.0000 |

Notebooks actualizados:

- Sección **3.3** con ejemplos visuales de las 11 corrupciones industriales.
- Sección **6.7** con la comparación de robustez standard vs industrial.
- Sección **6.8** con el trade-off de rendimiento limpio.
- Hallazgos y conclusiones actualizados; presentación con slide de robustez.

Cómo ejecutar:

```bash
# Pipeline principal con perfil industrial
python run_experiments.py --categories carpet bottle

# Evaluación de robustez
python run_robustness.py --category bottle \
  --corruptions gaussian_blur motion_blur gaussian_noise perspective jpeg \
  --severities 0.3 0.6 --output-dir results_robustness_industrial

# Comparación con perfil estándar
python run_robustness.py --category bottle --augment-profile standard \
  --corruptions gaussian_blur motion_blur gaussian_noise perspective jpeg \
  --severities 0.3 0.6 --output-dir results_robustness_standard
```

---

## 9. Alternativa — Combinación de preprocesados de imagen

Implementado:

- `src/enhancement.py`: cadena determinista de restauración con
  - `denoise` (bilateral, preserva bordes),
  - `clahe` (ecualización adaptativa en el canal L de LAB),
  - `unsharp` (máscara de enfoque),
  - `gamma` y `autocontrast`.
- `MVTecDataset.preprocess_steps`: la cadena se aplica de forma determinista a
  train y test (sin fuga de información).
- CLI: `--preprocess-steps denoise clahe unsharp`.
- `run_robustness.py` acepta la misma cadena para evaluar robustez.

Resultados en `carpet` (perfil industrial, deep 1536D):

| Preprocesado | Classic AUROC | Deep AUROC | PCA 128D AUROC |
|---|---|---|---|
| Industrial (sin restauración) | 0.7757 | **0.9984** | **0.9956** |
| CLAHE | 0.8066 | 0.9872 | 0.9843 |
| Unsharp | 0.7215 | 0.9984 | 0.9956 |
| CLAHE + unsharp | 0.7978 | 0.9960 | 0.9880 |
| Denoise + unsharp | 0.7837 | 0.9426 | 0.9246 |
| Denoise + CLAHE + unsharp | 0.7568 | 0.9430 | 0.9045 |

Robustez en `bottle` (industrial vs industrial + CLAHE/unsharp):

| Corrupción | Severidad | Industrial | + CLAHE/unsharp | Δ |
|---|---|---|---|---|
| gaussian_blur | 0.6 | 0.9984 | 0.9825 | -0.0159 |
| motion_blur | 0.6 | 0.9881 | 0.9643 | -0.0238 |
| gaussian_noise | 0.6 | 0.9992 | 0.9897 | -0.0095 |
| perspective | 0.6 | 0.9833 | **0.9897** | +0.0063 |
| jpeg | 0.6 | 1.0000 | 1.0000 | +0.0000 |

Conclusión:

- La restauración agresiva (`denoise + CLAHE + unsharp`) **no sustituye** a la
  augmentación: destruye parte de la textura y baja el AUROC profundo de
  `carpet` de 0.9984 a 0.9430.
- La cadena suave `CLAHE + unsharp` es competitiva en perspectiva (0.9897) pero
  peor en blur y ruido.
- **Recomendación**: mantener `industrial` como perfil por defecto; usar la
  restauración solo como complemento dirigido si la cámara de despliegue es
  conocida por estar desenfocada o mal expuesta.

Notebooks actualizados con:

- Sección **3.4** con la visualización de la cadena de restauración.
- Sección **6.9** con la comparación limpia y de robustez.
- Presentación con slide **5.1** de la alternativa combinada.

---

## 10. Escenarios combinados de corrupción

Implementado:

- `src/scenarios.py`: cinco escenarios de despliegue más el baseline.
  - `baseline`: sin corrupción.
  - `photometric`: brillo + contraste.
  - `optical_sensor`: blur gaussiano leve + ruido gaussiano.
  - `geometric`: rotación + traslación + zoom/crop.
  - `mixed_moderate`: brillo + blur leve + desplazamiento.
  - `stress_severe`: brillo alto + motion blur + perspectiva.
- `apply_scenario_pair`: aplica transformaciones geométricas a imagen y máscara
  con los mismos parámetros, para que Pixel AUROC y AUPRO sean correctos.
- `run_scenarios.py`: evalúa Image AUROC, Pixel AUROC, AUPRO y F1 para la rama
  clásica (112D) y la profunda (1536D). Soporta `--scenarios` y `--resume`
  (checkpoint tras cada escenario).

Resultados (`carpet`, Image AUROC / AUPRO):

| Escenario | Deep 1536D | Classic 112D |
|---|---|---|
| baseline | 0.9992 / 0.9222 | 0.7829 / 0.7280 |
| photometric | 0.9956 / 0.9221 | 0.7636 / 0.6539 |
| optical_sensor | 0.8696 / 0.7651 | 0.8110 / 0.7341 |
| geometric | 0.9655 / 0.9065 | 0.7624 / 0.6763 |
| mixed_moderate | 0.8736 / 0.7829 | 0.4675 / 0.2540 |
| stress_severe | 0.5702 / 0.5349 | 0.5566 / 0.0501 |

Resultados (`bottle`, Image AUROC / AUPRO):

| Escenario | Deep 1536D | Classic 112D |
|---|---|---|
| baseline | 1.0000 / 0.9428 | 0.9897 / 0.9112 |
| photometric | 1.0000 / 0.9399 | 0.9722 / 0.8761 |
| optical_sensor | 0.9921 / 0.9057 | 0.7238 / 0.3010 |
| geometric | 0.9865 / 0.9297 | 0.8794 / 0.8755 |
| mixed_moderate | 1.0000 / 0.9299 | 0.9516 / 0.8921 |
| stress_severe | 0.9659 / 0.8668 | 0.6262 / 0.5671 |

Hallazgos:

- La rama profunda es la opción segura: tolera fotométrico, geométrico y mixto
  moderado, y degrada con gracia en objetos.
- La rama clásica se rompe bajo blur/ruido en `bottle` (0.7238 / 0.3010) y bajo
  mixto/estrés en `carpet` (0.4675 / 0.2540 y 0.5566 / 0.0501).
- El estrés severo es el punto de ruptura en texturas para ambas ramas.
- En degradación severa, F1 al umbral óptimo puede seguir alto aunque AUROC se
  desplome; AUROC y AUPRO son las métricas honestas de estrés.

Comando:

```bash
python run_scenarios.py --category carpet --aupro-thresholds 20
python run_scenarios.py --category bottle --aupro-thresholds 20

# Reanudar sin repetir escenarios ya guardados
python run_scenarios.py --category carpet --scenarios stress_severe --resume
```

Notebooks:

- Sección **6.10** con la visualización de los seis escenarios y la tabla
  consolidada (Image AUROC, Pixel AUROC, AUPRO, F1) para ambas ramas.
- **Finding 7** y **conclusión 9** con la interpretación.
- Presentación con slide **5.2**.

---

## 11. Fase 3 — Familias de detectores

Implementado:

- `src/detectors.py`: `KNNBank`, `greedy_k_center`, `MahalanobisDetector`,
  `StaticTemplateDetector`, `GlobalAnomalyDetector`, `global_features`.
- `run_phase3.py`: compara 10 detectores sobre las mismas features y el mismo
  split, con checkpoint y `--resume`.
- Métodos evaluados:
  - **Baseline**: `classic_knn` (112D), `deep_knn` (1536D).
  - **Coreset**: `deep_coreset` (k-center, 2,000 centros de 10,000 candidatos).
  - **Mahalanobis**: `classic_mahalanobis`, `deep_mahalanobis`.
  - **Classical ML**: `deep_ocsvm`, `deep_iforest` sobre features globales.
  - **Static rule**: `static_template` (z-score contra imagen media).
  - **Híbridos**: `rank_fusion` (clásico + profundo), `feature_fusion`
    (parches clásicos alineados a 28x28 + profundos, banco coreset).

Resultados `bottle`:

| Método | Familia | Image | Pixel | AUPRO | F1 | Mem MB | Tiempo |
|---|---|---|---|---|---|---|---|
| classic_knn | Baseline | 0.9897 | 0.9767 | 0.9053 | 0.9764 | 20.1 | 0.9 s |
| deep_knn | Baseline | 1.0000 | 0.9840 | 0.9359 | 1.0000 | 960.1 | 10.0 s |
| deep_coreset | Coreset | 0.9984 | 0.9818 | 0.9308 | 0.9921 | 11.7 | 6.4 s |
| classic_mahalanobis | Mahalanobis | 0.4024 | 0.2101 | 0.0005 | 0.8630 | 0.0 | 0.4 s |
| deep_mahalanobis | Mahalanobis | 0.7183 | 0.8000 | 0.5719 | 0.8732 | 9.0 | 0.5 s |
| deep_ocsvm | Classical ML | 0.9905 | — | — | 0.9844 | 0.0 | 0.4 s |
| deep_iforest | Classical ML | 0.9762 | — | — | 0.9677 | 0.0 | 0.4 s |
| static_template | Static rule | 0.7825 | 0.5780 | 0.3434 | 0.8690 | 0.4 | 5.5 s |
| rank_fusion | Hybrid | 1.0000 | — | — | 1.0000 | 0.0 | 0.0 s |
| feature_fusion | Hybrid | 0.9952 | 0.9769 | 0.9181 | 0.9921 | 6.3 | 5.4 s |

Resultados `carpet`:

| Método | Familia | Image | Pixel | AUPRO | F1 | Mem MB | Tiempo |
|---|---|---|---|---|---|---|---|
| classic_knn | Baseline | 0.7829 | 0.9364 | 0.7280 | 0.8842 | 26.9 | 0.9 s |
| deep_knn | Baseline | 0.9992 | 0.9890 | 0.9222 | 0.9944 | 1286.2 | 16.8 s |
| deep_coreset | Coreset | 0.9960 | 0.9883 | 0.9199 | 0.9886 | 11.7 | 7.3 s |
| classic_mahalanobis | Mahalanobis | 0.4691 | 0.1752 | 0.0304 | 0.8641 | 0.0 | 1.2 s |
| deep_mahalanobis | Mahalanobis | 0.9932 | 0.9832 | 0.9092 | 0.9886 | 9.0 | 2.3 s |
| deep_ocsvm | Classical ML | 0.9294 | — | — | 0.9198 | 0.0 | 0.5 s |
| deep_iforest | Classical ML | 0.9378 | — | — | 0.9318 | 0.0 | 0.4 s |
| static_template | Static rule | 0.3780 | 0.5309 | 0.2391 | 0.8641 | 0.4 | 11.7 s |
| rank_fusion | Hybrid | 0.9282 | — | — | 0.9215 | 0.0 | 0.0 s |
| feature_fusion | Hybrid | 0.9992 | 0.9871 | 0.9219 | 0.9944 | 6.3 | 5.0 s |

Hallazgos:

- El **coreset** reduce la memoria del banco profundo de 960 MB a 11.7 MB
  en `bottle` (82x) y de 1,286 MB a 11.7 MB en `carpet` (110x), con una caída
  mínima de AUROC (1.0000 -> 0.9984 y 0.9992 -> 0.9960).
- **Mahalanobis global** es dependiente del dominio: en `bottle` cae a 0.7183
  (profundo) y 0.4024 (clásico), pero en `carpet` el profundo alcanza 0.9932.
  La suposición gaussiana global no captura la multimodalidad de los parches.
- **OCSVM/IsolationForest** sobre features globales son competitivos a nivel de
  imagen (bottle 0.9905/0.9762; carpet 0.9294/0.9378) pero no localizan.
- La **regla estática** (plantilla media) es débil (bottle 0.7825; carpet
  0.3780), como se esperaba de un baseline sin banco de memoria.
- La **fusión de features** es competitiva y muy eficiente en memoria
  (bottle 0.9952 / 0.9181 AUPRO; carpet 0.9992 / 0.9219) con solo 6.3 MB y ~5 s.
- La **fusión de rank** no siempre ayuda: en `bottle` mantiene 1.0000 porque el
  profundo ya es perfecto; en `carpet` baja a 0.9282 porque la rama clásica es
  débil y arrastra al ranking.
- La implementación de `feature_fusion` es memory-safe: usa un subconjunto de
  40 imágenes de train, un coreset de 1,000 centros y scoring imagen a imagen,
  evitando el OOM que crasheaba el terminal con el banco fusionado completo.

Comando:

```bash
python run_phase3.py --category bottle
python run_phase3.py --category carpet --resume
```

Pendiente:

- Cascade explícito (pre-filtro clásico + profundo) y wiring de `--folds N`. 
