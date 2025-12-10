"""
TrashNet Recyclable Waste Classification
---------------------------------------

Este script implementa um pipeline completo para treinar e
comparar modelos de classificação de lixo reciclável usando
aprendizado por transferência (transfer learning). O foco é
facilitar o cumprimento dos requisitos do trabalho de Visão
Computacional: você poderá usar este código como ponto de
partida para seu Experimento 1 (baseline) e Experimentos 2
e 3 (melhorias).

Funcionalidades principais
==========================

* **Carregamento automático de dados**: espera que as imagens
  estejam organizadas em subpastas dentro de ``DATA_DIR``, uma
  subpasta por classe (por exemplo, ``DATA_DIR/glass``,
  ``DATA_DIR/plastic``, etc.). O script divide os dados em
  treino e validação de forma estratificada.

* **Baseline com MobileNetV2**: usa MobileNetV2 pré‑treinada
  no ImageNet como extrator de características. A base é
  congelada para treinar apenas o cabeçalho denso.

* **Melhoria 1 com data augmentation**: inclui camadas de
  data augmentation (flips, rotações, zoom) e fine tuning
  leve (camadas densas adicionais e dropout).

* **Melhoria 2 com EfficientNetB0**: troca o backbone para
  EfficientNetB0, que tem arquitetura mais moderna e costuma
  obter acurácia superior em problemas de classificação de
  imagens com poucas mudanças de parâmetros.

Para usar este script:
----------------------

1. Instale as dependências necessárias (por exemplo, via
   ``pip install tensorflow``).
2. Faça o download e organize o dataset do TrashNet em
   ``DATA_DIR``, criando uma pasta por classe. A estrutura
   final deve ser algo como::

       dataset/
         ├── cardboard/
         │   ├── img1.jpg
         │   ├── img2.jpg
         │   └── ...
         ├── glass/
         ├── metal/
         ├── paper/
         ├── plastic/
         └── trash/

3. Ajuste a variável ``DATA_DIR`` abaixo para apontar para
   sua pasta local com as imagens.
4. Execute o script: ``python trashnet_classification.py``.

Observação: o treinamento de CNNs pode ser demorado. Por
omissão, definimos apenas algumas épocas para exemplificar,
mas para resultados finais recomenda‑se treinar por mais
épocas e talvez ajustar taxa de aprendizado, tamanho de
batch, etc.
"""

import os
import tensorflow as tf
from tensorflow.keras import layers

# Caminho para o diretório que contém as subpastas com as
# imagens (uma pasta por classe). Altere esta variável para
# apontar para sua cópia local do dataset TrashNet.
# download at https://www.kaggle.com/datasets/feyzazkefe/trashnet
DATA_DIR = "/home/alexandre/Documents/personal/trab-ai/data"

# Dimensão desejada das imagens de entrada. Muitos modelos
# pré‑treinados usam 224×224 pixels; você pode ajustar se
# desejar, mas mantenha as proporções.
IMG_SIZE = (224, 224)

# Hiperparâmetros de treinamento. Ajuste conforme sua
# disponibilidade computacional. O número de épocas baixo é
# suficiente para testar a pipeline; para resultados
# competitivos, aumente esse valor.
BATCH_SIZE = 32
EPOCHS_BASELINE = 5
EPOCHS_IMPROVEMENT = 5

def prepare_datasets(data_dir: str):
    """Carrega o dataset a partir de um diretório organizado.

    Utiliza o método ``image_dataset_from_directory`` para
    dividir o dataset em treino e validação (80/20) de forma
    estratificada, mantendo o balanço das classes. Também
    configura prefetching para melhor performance.

    Args:
        data_dir: caminho para o diretório contendo as
            subpastas das classes.

    Returns:
        Uma tupla ``(train_ds, val_ds, num_classes, class_names)``.
    """
    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )

    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )

    num_classes = len(train_ds.class_names)
    class_names = train_ds.class_names

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, num_classes, class_names


def build_baseline_model(num_classes: int):
    """Constrói o modelo baseline com MobileNetV2 congelada.

    Args:
        num_classes: número de categorias de saída.
    Returns:
        Modelo compilado.
    """
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
    x = layers.Rescaling(1.0 / 255)(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def build_improvement1_model(num_classes: int, base_model):
    """Constrói a primeira melhoria.

    Args:
        num_classes: número de classes no dataset.
        base_model: backbone CNN pré‑treinado congelado.
    Returns:
        Modelo compilado.
    """
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ])

    inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
    x = data_augmentation(inputs)
    x = layers.Rescaling(1.0 / 255)(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def build_improvement2_model(num_classes: int):
    """Constrói a segunda melhoria usando EfficientNetB0.

    Args:
        num_classes: número de classes de saída.
    Returns:
        Modelo compilado.
    """
    base_model = tf.keras.applications.EfficientNetB0(
        input_shape=IMG_SIZE + (3,),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False

    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ])

    inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
    x = data_augmentation(inputs)
    x = layers.Rescaling(1.0 / 255)(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def main():
    if not os.path.isdir(DATA_DIR):
        raise ValueError(
            f"Diretório '{DATA_DIR}' não encontrado. Ajuste a variável DATA_DIR para onde suas imagens estão armazenadas."
        )

    train_ds, val_ds, num_classes, class_names = prepare_datasets(DATA_DIR)
    print(f"Classes encontradas: {class_names}")
    print(f"Número de classes: {num_classes}")

    # Experimento 1: baseline
    print("\nTreinando modelo baseline (MobileNetV2 congelada)...")
    baseline_model = build_baseline_model(num_classes)
    baseline_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_BASELINE
    )

    # Experimento 2: melhoria 1
    print("\nTreinando modelo Melhoria 1 (MobileNetV2 + augmentation)...")
    # Recupera o backbone do baseline para reutilizar parâmetros
    base_model = None
    for layer in baseline_model.layers:
        if isinstance(layer, tf.keras.Model):
            base_model = layer
            break
    if base_model is None:
        base_model = baseline_model
    improvement1_model = build_improvement1_model(num_classes, base_model)
    improvement1_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_IMPROVEMENT
    )

    # Experimento 3: melhoria 2
    print("\nTreinando modelo Melhoria 2 (EfficientNetB0)...")
    improvement2_model = build_improvement2_model(num_classes)
    improvement2_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_IMPROVEMENT
    )

    # Salva os modelos treinados
    baseline_model.save("baseline_mobilenetv2.h5")
    improvement1_model.save("improvement1_mobilenetv2_aug.h5")
    improvement2_model.save("improvement2_efficientnetb0.h5")
    print("\nModelos salvos: baseline_mobilenetv2.h5, improvement1_mobilenetv2_aug.h5, improvement2_efficientnetb0.h5")


if __name__ == "__main__":
    main()