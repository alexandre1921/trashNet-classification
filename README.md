# TrashNet Classification

Classificação de resíduos recicláveis usando CNNs com transfer learning.

## Requisitos

```bash
pip install tensorflow numpy pillow matplotlib
```

## Download

Download Em https://www.kaggle.com/datasets/feyzazkefe/trashnet

## Uso

1. Coloque as imagens em `data/` (subpastas: cardboard, glass, metal, paper, plastic, trash)
2. Execute:

```bash
python3 trashnet_classification.py
```

## Modelos

| Modelo | Val Acc |
|--------|---------|
| MobileNetV2 (baseline) | 81.58% |
| MobileNetV2 + augmentation | 80.40% |
| EfficientNetB0 | 24.55% |

## Autor

Alexandre Leonardo Martinek - UTFPR/PPGI - Visão Computacional

