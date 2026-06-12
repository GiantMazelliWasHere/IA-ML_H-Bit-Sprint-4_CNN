"""Organiza o HACER (Kaggle siwarammar/...) em formato ImageFolder por emocao.

Le data/raw/hacer/HACER_dataset.csv + as imagens em
data/raw/hacer/HACER_image_dataset_cropped_faces/HACER_image_dataset/
e cria data/hacer_emotion/<emocao>/<arquivo>.jpg.

A escolha de "emocao" como alvo (em vez de "activity") esta alinhada ao
contexto de saude/bem-estar do cliente parceiro Care Plus: monitorar emocao
em teleconsulta apoia diretamente o cuidado em saude mental.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd


EMOTION_NAMES = {0: "angry", 1: "disgust", 2: "happy", 3: "neutral", 4: "sad"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="data/raw/hacer",
                   help="Raiz do dataset HACER baixado")
    p.add_argument("--dest", default="data/hacer_emotion",
                   help="Saida no formato ImageFolder")
    p.add_argument("--overwrite", action="store_true",
                   help="Apagar e recriar a pasta de destino")
    args = p.parse_args()

    src = Path(args.src)
    dest = Path(args.dest)
    csv_path = src / "HACER_dataset.csv"
    img_root = src / "HACER_image_dataset_cropped_faces" / "HACER_image_dataset"

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV nao encontrado: {csv_path}")
    if not img_root.exists():
        raise FileNotFoundError(f"Pasta de imagens nao encontrada: {img_root}")

    if dest.exists() and args.overwrite:
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    copied, missing = 0, 0
    by_class: dict[str, int] = {v: 0 for v in EMOTION_NAMES.values()}

    for _, row in df.iterrows():
        emo_id = int(row["emotion"])
        emo_name = EMOTION_NAMES.get(emo_id)
        if emo_name is None:
            continue
        src_img = img_root / f"{row['file_name']}.jpg"
        if not src_img.exists():
            missing += 1
            continue
        target_dir = dest / emo_name
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / src_img.name
        if not target.exists():
            shutil.copy2(src_img, target)
        by_class[emo_name] += 1
        copied += 1

    print(f"[ok] {copied} imagens organizadas em {dest.resolve()}")
    if missing:
        print(f"[warn] {missing} arquivos do CSV nao tinham imagem correspondente")
    print("Distribuicao por classe:")
    for k, v in by_class.items():
        print(f"  {k:>8}: {v}")
    print("\nUse no treino com:")
    print(f"    python -m src.train --mode hacer --data {dest}")


if __name__ == "__main__":
    main()
