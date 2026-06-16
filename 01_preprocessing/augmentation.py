"""
Transformations torchvision pour l'entraînement et la validation.

Remarques spécifiques GPR :
  - Pas de flip vertical : la profondeur a un sens physique (haut = surface)
  - Rotation limitée à ±10° : les hyperboles sont sensibles à l'orientation
  - ColorJitter léger : les images GPR sont en niveaux de gris convertis en RGB
"""

from torchvision import transforms

# Normalisation ImageNet (valide pour ResNet/VGG pré-entraînés)
_MEAN = [0.485, 0.456, 0.406]
_STD  = [0.229, 0.224, 0.225]

TRAIN_TRANSFORMS = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=_MEAN, std=_STD),
])

VAL_TRANSFORMS = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=_MEAN, std=_STD),
])
