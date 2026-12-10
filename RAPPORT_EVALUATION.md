# Rapport — Évaluation du modèle (issue #3)

Modèle : `yolo11n.pt` (COCO officiel, non réentraîné) — CPU, imgsz 640.
Jeu de validation : `data/validation/` (2 images, 4 objets annotés).

## 1. Contexte et objectif

L'issue #3 vise à vérifier que le pipeline d'évaluation fonctionne
de bout en bout et à documenter les performances du modèle sur le
jeu de validation :

- Vérifier les métriques d'évaluation (Precision, Recall, mAP).
- Tester le dataset de validation.
- Analyser les résultats.
- Vérifier l'affichage des résultats dans Streamlit.

**Livrable** : résultats d'évaluation vérifiés.

## 2. Environnement de test

| Composant | Version |
|---|---|
| Python | 3.11.9 |
| PyTorch | 2.0.1 (CPU) |
| Ultralytics | 8.4.233 |
| MLflow | 3.18.1 (tracking SQLite, `mlflow.db`) |
| Streamlit | (version courante, lancée via `python -m streamlit`) |

**Correctif environnement** : conflit `numpy 2.4.6` / `pandas`
(`numpy.dtype size changed`) corrigé en rétrogradant numpy à `1.26.4`.

## 3. Jeu de validation

| Élément | Valeur |
|---|---|
| Images | 2 (`image2.jpg`, `images.jpg`) |
| Objets annotés | 4 |
| Classes présentes | `person` (3), `dog` (1) |
| Format annotations | YOLO (`class_id x_center y_center width height`) |
| Fichier de config | `data/validation/data.yaml` |

⚠️ **Jeu très restreint** : les résultats ci-dessous ne sont pas
statistiquement représentatifs.

## 4. Résultats globaux

| Métrique | Valeur |
|---|---|
| Precision | 0.8912 (89.12 %) |
| Recall | 1.0000 (100 %) |
| mAP@50 | 1.0000 (100 %) |
| mAP@50-95 | 0.8190 (81.90 %) |

**Run MLflow** : `352338a0188f4bcca9c1591e414b6193`

## 5. Résultats par classe

| Classe | Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|---|
| all | 2 | 4 | 0.891 | 1.0 | 1.0 | 0.819 |
| person | 2 | 3 | 0.844 | 1.0 | 1.0 | 0.638 |
| dog | 1 | 1 | 0.938 | 1.0 | 1.0 | 1.0 |

## 6. Analyse

- **Pipeline validé** : détection → comparaison aux annotations →
  journalisation MLflow → affichage Streamlit fonctionne de bout en bout.
- **Recall = 100 %** : tous les objets annotés ont été détectés
  sur les 2 images.
- **Precision = 89.12 %** : un faux positif sur l'ensemble
  (probablement une détection non annotée dans la vérité terrain,
  à vérifier manuellement).
- **mAP@50-95 = 81.90 %** : boîtes globalement bien localisées.
  La classe `person` est moins précise (0.638) que `dog` (1.0) :
  les boîtes personnes sont plus variables.
- **mAP@50 = 100 %** : valeur anormalement parfaite, due au très
  petit échantillon (4 objets, tous des cas faciles).

## 7. Limites

- 2 images seulement → aucune conclusion statistique possible.
- Pas de cas difficiles (occlusion, nuit, petits objets, groupes).
- Le modèle est le modèle COCO officiel **non réentraîné** sur
  ce dataset : les métriques mesurent ses performances telles quelles,
  pas la qualité d'un entraînement custom.
- Les métriques valident **le pipeline d'évaluation**, pas la
  performance générale du modèle.

## 8. Vérification de l'interface Streamlit

- Lancement : `python -m streamlit run app/Home.py`
- Page **Évaluation** opérationnelle.
- Affiche correctement :
  - Les 4 métriques globales (Précision, Rappel, mAP@50, mAP@50-95).
  - L'historique MLflow des évaluations globales.
  - Les 6 visualisations : courbes PR / F1 / P / R, matrices de
    confusion (brute et normalisée).
  - Le module d'évaluation individuelle (import d'annotation YOLO).
- Avertissement affiché à l'utilisateur : jeu de validation trop
  petit pour conclure.

## 9. Artefacts générés

Dossier : `results/evaluation/yolo11n_validation/`

| Fichier | Contenu |
|---|---|
| `BoxPR_curve.png` | Courbe Precision-Recall |
| `BoxF1_curve.png` | Courbe F1 |
| `BoxP_curve.png` | Courbe Precision |
| `BoxR_curve.png` | Courbe Recall |
| `confusion_matrix.png` | Matrice de confusion brute |
| `confusion_matrix_normalized.png` | Matrice normalisée |
| `val_batch0_labels.jpg` | Vérité terrain batch 0 |
| `val_batch0_pred.jpg` | Prédictions batch 0 |
| `val_batch1_labels.jpg` | Vérité terrain batch 1 |
| `val_batch1_pred.jpg` | Prédictions batch 1 |

## 10. Pistes d'amélioration

- **Élargir le jeu de validation** (≥ 100 images avec cas variés :
  occlusion, nuit, petits objets, groupes, plusieurs espèces).
- **Vérifier/corriger les annotations** manuellement
  (cf. section 3 du `RAPPORT_DETECTION.md` — annotation erronée
  déjà corrigée sur `images.jpg`).
- **Comparer plusieurs modèles** (`yolo11n` vs `yolo11s`/`yolo11m`)
  sur le même jeu de validation, avec les mêmes paramètres.
- **Réentraîner** le modèle sur un dataset custom si l'objectif
  est une performance élevée sur des classes spécifiques.
- **Enrichir l'interface Streamlit** : affichage des métriques
  par classe, filtrage des runs MLflow, comparaison entre runs.

## 11. Conclusion

Le pipeline d'évaluation est **fonctionnel et vérifié** :

- Les métriques sont calculées et journalisées dans MLflow.
- Le dataset de validation est correctement chargé.
- Les résultats sont affichés dans Streamlit avec visualisations.
- Les artefacts (courbes, matrices de confusion) sont générés.

Les performances affichées (Precision 89.12 %, Recall 100 %,
mAP@50 100 %, mAP@50-95 81.90 %) sont **excellentes mais non
représentatives** : elles valident le bon fonctionnement du
pipeline, pas la qualité du modèle sur des cas réels. Élargir
le jeu de validation est la priorité pour la suite du projet.

**Issue #3 : ✅ terminée.**