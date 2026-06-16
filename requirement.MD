Ce projet vise à développer un agent intelligent capable d’analyser automatiquement les données issues du Ground Penetrating Radar (GPR) afin de détecter et classifier trois types de structures souterraines :
- Cavité
- Utilities (réseaux enterrés)
- Sol intact

Les données utilisées sont des images B-scan GPR, qui représentent des coupes bidimensionnelles du sous-sol, construites à partir de l’assemblage de plusieurs A-scans acquis le long d’un profil. Ces images permettent de visualiser les réflexions des ondes électromagnétiques en fonction de la profondeur et de la position.

Le dataset contient :
- Cavité : 80 échantillons
- Intact : 75 échantillons
- Utilities : 131 échantillons

Le dataset est légèrement déséquilibré.

Objectif principal :
Développer un pipeline complet basé sur le deep learning et le transfert d’apprentissage pour la classification automatique des images GPR.

Approche demandée :

1. Prétraitement des données :
   - Réduction du bruit (filtrage)
   - Amélioration de la qualité des images
   - Normalisation et redimensionnement
   - Data augmentation

2. Apprentissage profond (Feature Learning) :
   - Utilisation de modèles pré-entraînés (ResNet et VGG16)
   - Fine-tuning des modèles pour extraire automatiquement des caractéristiques pertinentes sans ingénierie manuelle

3. Gestion du déséquilibre des classes :
   - Calcul et utilisation des class weights
   - Techniques de data augmentation ciblées

4. Ensemble Learning :
   - Entraînement de deux modèles séparés (ResNet et VGG16)
   - Combinaison des prédictions via :
     - Soft Voting
     - Weighted Voting (en fonction des performances)

5. Extraction de caractéristiques explicites (XAI - Explainable AI) :
   - Extraction d’attributs physiques et fréquentiels :
     - Profondeur estimée
     - Forme de l’hyperbole
     - Amplitude du signal
     - Largeur de la cible
     - Descripteurs de texture, de forme d’onde (waveform) et de fréquence
   - Génération d’une représentation structurée en format JSON

6. Intégration d’un système intelligent :
   - Utilisation d’un système RAG (Retrieval-Augmented Generation) pour interroger une base de connaissances scientifique
   - Couplage avec un LLM pour générer :
     - Une interprétation technique fiable
     - Des recommandations adaptées (notamment en cas de détection de cavité)

   Comportement attendu :
   - Si une cavité est détectée → fournir une interprétation détaillée et des recommandations
   - Sinon → indiquer si la zone est "intacte" ou contient des "utilities"

7. Génération de rapport automatique :
   - Images annotées
   - Résultats de classification
   - Interprétation finale
   - Recommandations

8. Évaluation :
   - Accuracy
   - Matrice de confusion
   - F1-score
   - Évaluation du système RAG avec RAGAS

Demandes :
- Fournir un pipeline complet (de A à Z)
- Donner un exemple de code (TensorFlow ou PyTorch)
- Montrer comment calculer les class weights
- Implémenter Soft Voting et Weighted Voting
- Intégrer XAI (Grad-CAM ou autre)
- Montrer comment structurer la sortie JSON
- Expliquer l’intégration RAG + LLM
- Inclure une évaluation avec RAGAS

Contraintes :
- Solution claire, structurée et pratique
- Code bien commenté
- Approche adaptée aux images GPR


pour partie rag et llm

Je développe un agent multimodal expert en interprétation 
d'images GPR (Ground Penetrating Radar) B-scan.

## Contexte
J'ai des documents PDF et DOCX structurés comme suit :
- Une image B-scan GPR
- Suivie immédiatement de son interprétation textuelle experte

Exemple d'interprétation dans mes documents :
"""
This GPR radargram covers approximately 0–9 m along the 
survey line and 0–4.5 m in depth.
A large cavity-like anomaly is visible near the center.
- Distance: 4.2–6.0 m
- Depth: 1.9–2.9 m
The anomaly appears as a strong, broad hyperbolic reflection 
with multiple high-amplitude black-and-white bands.
Characteristics:
- Large and well-defined hyperbolic diffraction pattern
- Very strong amplitude response
- Apex located at approximately 2.1 m depth
- Reflection geometry suggests a subsurface void or cavity
"""

## Architecture de l'agent (déjà implémentée)
- Classification : ResNet50 + VGG16 + ViT-B/16 (ensemble)
- Explainabilité : Grad-CAM
- Feature extraction : profondeur, amplitude, géométrie
- RAG : ChromaDB + sentence-transformers
- LLM : Gemini 1.5 Flash (Google AI Studio, gratuit)
- Agent : ReAct loop (bscan_agent.py)

## Ce que je veux

### Script 1 : Extraction depuis DOCX
- Lire tous les .docx dans un dossier
- Extraire chaque bloc de texte d'interprétation
- Un bloc = tout le texte associé à une image
- Sauvegarder en JSON :
[
  {
    "source": "doc1.docx",
    "image_index": 1,
    "interpretation": "This GPR radargram covers..."
  }
]

### Script 2 : Extraction depuis PDF
- Même chose pour les fichiers .pdf
- Même format JSON en sortie

### Script 3 : Indexation ChromaDB
- Lire les JSON des deux scripts précédents
- Indexer dans ChromaDB local persistant
- Embeddings : sentence-transformers (all-MiniLM-L6-v2)
- Metadata par chunk :
  {
    "source": "doc1.docx",
    "image_index": 1,
    "anomaly_type": "large_cavity" (si détectable)
  }

### Script 4 : Query pipeline
- Input : 
    label ResNet (ex: "large_cavity")
    + features (depth, amplitude, lateral_extent)
    + info Grad-CAM (zone suspecte)
- Construire query textuelle automatiquement
- Chercher top-3 dans ChromaDB
- Retourner les 3 interprétations pour Gemini

## Contraintes
- ChromaDB local persistant (pas de serveur)
- Sentence-transformers (pas OpenAI)
- Gemini 1.5 Flash via API key Google AI Studio
- Code commenté et modulaire
- Prêt à intégrer dans bscan_agent.py

## Format sortie final de l'agent
{
  "classification": "large_cavity",
  "confidence": 0.94,
  "depth": "1.9-2.9m",
  "location": "4.2-6.0m",
  "gradcam_zone": "center",
  "rag_context": [
      "interprétation 1...",
      "interprétation 2...",
      "interprétation 3..."
  ],
  "final_interpretation": "A large subsurface cavity..."
}

Génère les 4 scripts complets avec commentaires.