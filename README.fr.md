# Détection d'objets RF-DETR pour annonces de seconde main

[![CI](https://github.com/youssef922/rfdetr-object-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/youssef922/rfdetr-object-detection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![Modèle](https://img.shields.io/badge/mod%C3%A8le-RF--DETR%20Medium-2E86AB)

🇬🇧 [English version](README.md)

> [!IMPORTANT]
> **Projet professionnel - code partiellement confidentiel.**
> Réalisé pour **Valoca**, start-up qui développe une application de revente locale d'objets d'occasion.
> Les données d'entraînement, les poids du modèle entraîné et le reste du pipeline de production appartiennent à
> l'entreprise et **ne sont pas publiés**.
> Ce dépôt présente **ma contribution** : le modèle de détection d'objets, réécrit sous forme de service autonome.
> La [galerie](#sur-des-photos-jamais-vues) montre le vrai modèle entraîné sur de nouvelles photos ; l'image Docker de ce
> dépôt fait tourner le même code avec les poids publics COCO.

## Le problème

Créer une annonce est le principal frein dans une application de seconde main : on photographie souvent plusieurs
objets d'un coup (une pile de vêtements, une étagère de livres), puis il faut tout découper, trier et décrire à la main.
Valoca voulait **pré-remplir les annonces automatiquement à partir des photos**. La première étape, dont j'étais
responsable, consiste à **trouver chaque objet sur la photo et sa catégorie**, pour que chacun devienne une annonce.

```mermaid
flowchart LR
    A[Photo d'annonce] --> B["<b>Détection d'objets</b><br/>RF-DETR Medium<br/>(ce dépôt)"]
    B -->|un crop par objet| C[Classification de l'article]
    C --> D[Regroupement des photos<br/>d'un même objet]
    D --> E[Annonce pré-remplie]
    style B fill:#2E86AB,color:#fff
```

<table>
<tr>
<td width="34%"><img src="docs/images/valoca_listing_screen.png" alt="Écran de création d'annonce de l'application Valoca"></td>
<td>

**Où la détection est utilisée.** Dans l'application Valoca, chaque objet trouvé sur les photos de l'utilisateur
devient un onglet « Article » avec son annonce pré-remplie : titre, catégorie, prix, et photos du même objet
regroupées. L'utilisateur n'a plus qu'à vérifier et valider.

La détection est le premier maillon de cette chaîne : un objet non détecté ne devient jamais une annonce.

<sub>Écran de création d'annonce de l'application Valoca (design Valoca, publié avec l'accord de l'entreprise).
Le front-end ne faisait pas partie de notre projet.</sub>

</td>
</tr>
</table>

## Résultats

**RF-DETR Medium** fine-tuné (33 M de paramètres), 4 classes, évalué sur **45 images de test (284 objets)** jamais
utilisées à l'entraînement. Précision, rappel et F1 avec un seuil de confiance de 0,4 et une IoU de 0,5 ; AP et mAP
calculés à la manière COCO.

| | Objets | Précision | Rappel | F1 | AP@0.5 |
|---|---:|---:|---:|---:|---:|
| **Toutes classes** | **284** | **0,923** | **0,923** | **0,923** | **0,815** (mAP) |
| vêtement | 68 | 0,893 | 0,985 | 0,937 | 0,922 |
| livre | 200 | 0,968 | 0,915 | 0,941 | 0,979 |
| meuble | 10 | 0,769 | 1,000 | 0,870 | 1,000 |
| autre | 6 | 0,286 | 0,333 | 0,308 | 0,361 |

**mAP@[.5:.95] = 0,711** · **20 images/s** sur un GPU NVIDIA T4.

<p align="center"><img src="docs/images/per_class_metrics.png" width="640" alt="Précision, rappel et AP@0.5 par classe"></p>

**Lecture des chiffres.** Les trois catégories cibles dépassent toutes 0,92 d'AP@0.5, avec un rappel proche de 1 sur
les vêtements et les meubles : le modèle rate très rarement un objet, ce qui comptait le plus pour le produit (un objet
raté, c'est une annonce en moins). Le mAP global est tiré vers le bas par `autre`, une classe fourre-tout pour tout objet
qui n'est ni un vêtement, ni un livre, ni un meuble : très hétérogène par nature et avec très peu d'exemples, c'est la
première piste d'amélioration (voir [Limites et suites](#limites-et-suites)). Avec seulement 10 meubles et 6 objets
« autre » dans le jeu de test, les scores de ces deux classes sont des indications plus que des mesures précises.

## Sur des photos jamais vues

Le modèle entraîné, appliqué à 16 photos libres de droits de Wikimedia Commons, **dont aucune ne vient des données
d'entraînement ou de test** (~80 ms par image sur un T4). Les 16 résultats, échecs compris, sont dans
[`docs/gallery/detections.json`](docs/gallery/detections.json).

**Là où ça marche**

<table>
<tr>
<td width="33%"><img src="docs/gallery/books_2.jpg" alt="13 livres empilés détectés un par un"><br><sub>13 livres empilés, trouvés un par un</sub></td>
<td width="33%"><img src="docs/gallery/clothes_2.jpg" alt="17 t-shirts pliés en rayon"><br><sub>17 t-shirts pliés en rayon</sub></td>
<td width="33%"><img src="docs/gallery/clothes_3.jpg" alt="Vêtements de bébé étalés"><br><sub>Vêtements de bébé étalés, une photo d'annonce typique</sub></td>
</tr>
<tr>
<td><img src="docs/gallery/books_3.jpg" alt="Livres empilés sur un bureau"><br><sub>Livres sur un bureau, sans confondre les lampes</sub></td>
<td><img src="docs/gallery/furniture_1.jpg" alt="Chaise"><br><sub>Une chaise, et celle coupée au bord de l'image</sub></td>
<td><img src="docs/gallery/furniture_4.jpg" alt="Canapé en cuir"><br><sub>Un canapé</sub></td>
</tr>
</table>

**Là où ça échoue**, et pourquoi

<table>
<tr>
<td width="33%"><img src="docs/gallery/mixed_3.jpg" alt="Friperie : vêtements trouvés, livres en rayon manqués"><br><sub>Friperie : les vêtements sont trouvés, <b>pas les livres rangés en rayon</b>. Les livres d'entraînement étaient posés à plat ou empilés, jamais vus de dos sur une étagère.</sub></td>
<td width="33%"><img src="docs/gallery/furniture_3.jpg" alt="Chambre : chaise trouvée, commode manquée"><br><sub>La chaise est trouvée, mais <b>la commode est manquée</b> : avec une centaine d'images de meubles seulement, les types plus rares ne sont pas encore appris.</sub></td>
<td width="33%"><img src="docs/gallery/mixed_1.jpg" alt="Salon : meubles trouvés, télévision prise pour un livre"><br><sub>Canapé, fauteuil, table basse et meuble sont justes, mais <b>la télévision est prise pour un livre</b> : hors de ses 3 classes, le modèle ne connaît qu'un rectangle plat.</sub></td>
</tr>
</table>

Ces échecs appellent la même solution que la classe `autre` : des données d'entraînement plus variées (livres en rayon,
plus de types de meubles, objets courants comme exemples négatifs).

<sub>Photos : Wikimedia Commons, voir les [crédits et licences](docs/gallery/CREDITS.md). Les versions annotées des
photos sous CC BY-SA sont partagées sous la même licence.</sub>

## RF-DETR contre YOLO, sur les mêmes données

Pour valider le choix du modèle, j'ai entraîné **YOLO11m** (Ultralytics, ~20 M de paramètres, pré-entraîné sur COCO)
sur exactement le même split d'entraînement, puis évalué les deux modèles avec le même code, sur les mêmes 45 images de
test et le même GPU T4. YOLO a eu sa recette standard et un budget plus large : jusqu'à 50 epochs avec early stopping (patience 10), contre 20
pour RF-DETR. L'entraînement s'est arrêté de lui-même à **l'epoch 41** (8 minutes sur le T4) : YOLO avait bien convergé.

<p align="center"><img src="docs/images/rfdetr_vs_yolo.png" width="640" alt="RF-DETR contre YOLO11m sur le même jeu de test"></p>

| | Précision | Rappel | F1 | mAP@0.5 | mAP@[.5:.95] | Vitesse (T4) |
|---|---:|---:|---:|---:|---:|---:|
| **RF-DETR Medium** | **0,923** | **0,923** | **0,923** | **0,815** | **0,711** | 20 img/s |
| YOLO11m | 0,862 | 0,750 | 0,802 | 0,571 | 0,445 | **52 img/s** |

- **RF-DETR est nettement plus précis**, surtout en rappel (0,92 contre 0,75) : YOLO a raté 24 des 68 vêtements,
  RF-DETR un seul. Avec environ 300 images d'entraînement, le backbone DINOv2 pré-entraîné de RF-DETR fait la différence.
- **YOLO est 2,6× plus rapide.** Pour ce produit, ça ne compte pas : une photo d'annonce n'est traitée qu'une fois, et
  50 ms par image, c'est déjà instantané pour l'utilisateur. La précision était la priorité.
- Reproductible : [`notebooks/compare_rfdetr_yolo.ipynb`](notebooks/compare_rfdetr_yolo.ipynb) (Colab, ~15 min),
  chiffres bruts dans [`docs/results/comparison.json`](docs/results/comparison.json).

## Ma contribution

- **Données** : participation à l'annotation manuelle des photos avec TagiFly (boîtes englobantes, travail réparti dans l'équipe), scripts de conversion du JSON
  TagiFly vers le format YOLO, nettoyage des annotations et constitution de **splits équilibrés**
  (313 images d'entraînement réparties à parts égales entre vêtements, livres et meubles ; 70 / 20 / 10).
- **Choix du modèle** : RF-DETR Medium a été préféré à YOLO pour deux raisons :
  - **précision** : un meilleur mAP sur les benchmarks COCO publiés, confirmé sur nos propres données
    ([comparaison ci-dessus](#rf-detr-contre-yolo-sur-les-mêmes-données) : F1 0,92 contre 0,80) ;
  - **licence** : RF-DETR est sous **Apache 2.0**, libre pour un usage commercial, alors que YOLO exige une licence
    entreprise payante pour un produit propriétaire. Pour une start-up, c'était décisif.
- **Entraînement** : fine-tuning depuis les poids COCO sur Google Colab (Tesla T4), environ une heure par run,
  en précision mixte (bf16) avec early stopping.
- **Évaluation** : script d'évaluation écrit par moi (précision, rappel, F1, IoU, AP et mAP par classe, FPS), utilisé
  pour choisir le meilleur de trois checkpoints (best total, best regular, EMA).
- **Intégration** : module de détection qui transforme la sortie du modèle en boîtes normalisées et en crops pour
  les étapes suivantes du pipeline. Ce dépôt en est une réécriture propre sous forme de service autonome
  (API REST, démo web, Docker, tests, CI).

<details>
<summary><b>Configuration d'entraînement</b></summary>

| Paramètre | Valeur |
|---|---|
| Modèle de base | RF-DETR Medium, pré-entraîné sur COCO |
| Époques | 20 (early stopping activé) |
| Batch × accumulation de gradient | 8 × 4 (32 effectif) |
| Learning rate | 1e-3 |
| Résolution | 544 |
| Précision | bf16 (précision mixte) |
| Matériel | Google Colab, NVIDIA Tesla T4 |
| Checkpoint retenu | `best_total` (meilleur F1 et meilleur mAP@[.5:.95] des trois) |

</details>

## Essayer

### 1. En local avec Docker, en une commande

```bash
docker run --rm -p 7860:7860 ghcr.io/youssef922/rfdetr-object-detection
```

L'image est construite d'avance par la CI (pas de build, pas de clone, CPU seulement). Quand le journal affiche
*Model loaded and warmed up* :

- Démo web : <http://localhost:7860>
- API REST (Swagger) : <http://localhost:7860/docs>

Sans poids fine-tunés, le service utilise les **poids publics COCO** (80 classes d'objets courants) : n'importe qui peut
lancer et examiner toute la stack. Avec un checkpoint, placez-le dans `weights/checkpoint_best_total.pth` et relancez :
il est chargé automatiquement
(ou montez-le : `docker run -p 7860:7860 -v ./weights:/app/weights:ro ghcr.io/youssef922/rfdetr-object-detection`).
Pour construire l'image vous-même : `git clone` du dépôt, puis `docker compose up --build`.

### 2. API REST

```bash
# Envoi d'un fichier
curl -X POST http://localhost:7860/api/detect/upload -F "file=@photo.jpg" -F "threshold=0.4"

# Ou en JSON, image en base64 ou par URL
curl -X POST http://localhost:7860/api/detect \
     -H "Content-Type: application/json" \
     -d '{"image_url": "https://example.com/photo.jpg", "return_crops": false}'
```

Les boîtes sont normalisées dans `[0, 1]` (centre, largeur, hauteur), comme les labels YOLO.
Avec `return_crops: true`, chaque objet est aussi renvoyé découpé en JPEG, prêt pour l'étape suivante du pipeline.
Le détail du format de réponse est dans la [version anglaise](README.md#3-rest-api) et dans le Swagger.

## Fonctionnement

| Élément | Choix |
|---|---|
| Modèle | RF-DETR Medium (backbone DINOv2, détecteur transformer sans NMS) |
| Poids | fichier local → dépôt Hugging Face privé → COCO public, dans cet ordre (`src/detector/config.py`) |
| API | FastAPI ; image en fichier, base64 ou URL ; les URL sont limitées aux hôtes publics et à 15 Mo |
| Démo web | Gradio, servie par le même serveur que l'API |
| Packaging | image Docker CPU avec healthcheck, utilisateur non-root, poids montés en volume en lecture seule |
| Qualité | pytest (le modèle est remplacé par un faux backend : les tests tournent en quelques secondes, sans poids), ruff, GitHub Actions |
| Sécurité | job de CI qui échoue si un fichier de poids est commité |

### Développement

```bash
pip install -r requirements-dev.txt
pytest
ruff check src tests
```

## Limites et suites

- **La classe `autre`** : trop hétérogène pour le nombre d'exemples. Pistes : plus de données, ou la supprimer et
  s'appuyer sur un seuil de confiance pour rejeter les objets inconnus.
- **Plus de catégories** : j'ai aussi entraîné une version à 9 classes (accessoires, électroménager, chaussures, jeux
  vidéo…). Elle atteint 0,93 de précision et 0,91 de rappel au global, mais certaines classes, comme les jouets,
  n'ont pas du tout été apprises avec les données disponibles. Étendre les catégories est surtout un problème de
  collecte et d'annotation.
- **Vitesse sur CPU** : export ONNX et quantification pour des serveurs moins coûteux.

## Contexte

Projet d'ingénierie PING à [Télécom Saint-Étienne](https://www.telecom-st-etienne.fr/) (mai – juin 2026), mené par une
équipe de quatre étudiants pour la start-up Valoca, en sprints d'une semaine, avec une preuve de concept fonctionnelle
livrée à la cliente. 👉 [Le post du projet sur LinkedIn](https://lnkd.in/p/gBMUE-VV)

## Licence

Le code de ce dépôt est publié sous [licence MIT](LICENSE). RF-DETR est développé par Roboflow sous licence Apache 2.0.
Les poids entraînés et les données d'entraînement ne font pas partie de ce dépôt.
