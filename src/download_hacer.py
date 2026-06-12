"""Baixa o dataset HACER do Kaggle usando credenciais em kaggle.json.

Procura kaggle.json em:
    1. argumento --creds
    2. variavel de ambiente KAGGLE_CONFIG_DIR
    3. ./assets/kaggle.json (local do projeto)
    4. ./kaggle.json (raiz - retrocompat)
    5. ~/.kaggle/kaggle.json (padrao oficial)

Uso:
    python -m src.download_hacer                  # destino padrao: data/raw/hacer
    python -m src.download_hacer --dest data/raw  # define destino
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


DATASET_SLUG = "siwarammar/hacer-human-action-and-emotion-recognition"
DEFAULT_DEST = Path("data/raw/hacer")


def find_credentials(explicit: str | None) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    env_dir = os.environ.get("KAGGLE_CONFIG_DIR")
    if env_dir:
        candidates.append(Path(env_dir) / "kaggle.json")
    candidates.append(Path.cwd() / "assets" / "kaggle.json")
    candidates.append(Path.cwd() / "kaggle.json")
    candidates.append(Path.home() / ".kaggle" / "kaggle.json")
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        "kaggle.json nao encontrado. Copie assets/kaggle.json.template para "
        "assets/kaggle.json e preencha com seu usuario + API key "
        "(Kaggle -> Settings -> Create New API Token)."
    )


def install_credentials(src: Path) -> Path:
    """Copia o kaggle.json para ~/.kaggle/ (local que a API kaggle espera)."""
    payload = json.loads(src.read_text(encoding="utf-8"))
    if payload.get("username", "").startswith("SEU_") or \
       payload.get("key", "").startswith("SUA_"):
        raise ValueError(
            "kaggle.json ainda tem os placeholders do template. "
            "Preencha com credenciais reais antes de rodar."
        )

    dest_dir = Path.home() / ".kaggle"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / "kaggle.json"
    shutil.copyfile(src, dest)
    # Em Unix definimos 0600; no Windows nao e necessario.
    try:
        os.chmod(dest, 0o600)
    except (OSError, NotImplementedError):
        pass
    return dest


def download(dest_root: Path) -> Path:
    """Tenta baixar com a CLI kaggle; se nao houver, usa kagglehub."""
    dest_root.mkdir(parents=True, exist_ok=True)

    # Estrategia 1: API oficial (pip install kaggle).
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi  # type: ignore
        api = KaggleApi()
        api.authenticate()
        print(f"[info] baixando {DATASET_SLUG} via kaggle API -> {dest_root}")
        api.dataset_download_files(DATASET_SLUG, path=str(dest_root), unzip=True)
        return dest_root
    except ImportError:
        print("[info] pacote 'kaggle' nao instalado, tentando kagglehub...")
    except Exception as exc:
        print(f"[warn] kaggle API falhou ({exc}); tentando kagglehub...")

    # Estrategia 2: kagglehub (mais leve).
    try:
        import kagglehub  # type: ignore
        print(f"[info] baixando {DATASET_SLUG} via kagglehub")
        cached = kagglehub.dataset_download(DATASET_SLUG)
        print(f"[info] cache kagglehub em: {cached}")
        # Copia/Linka o conteudo para dest_root para o train.py encontrar.
        cached_path = Path(cached)
        for item in cached_path.iterdir():
            target = dest_root / item.name
            if target.exists():
                continue
            if item.is_dir():
                shutil.copytree(item, target)
            else:
                shutil.copy2(item, target)
        return dest_root
    except ImportError:
        raise RuntimeError(
            "Nem 'kaggle' nem 'kagglehub' estao instalados. Rode:\n"
            "    pip install kaggle\n"
            "ou\n"
            "    pip install kagglehub"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--creds", default=None,
                        help="Caminho explicito para kaggle.json (opcional)")
    parser.add_argument("--dest", default=str(DEFAULT_DEST),
                        help="Pasta destino do dataset (padrao: data/raw/hacer)")
    args = parser.parse_args()

    creds = find_credentials(args.creds)
    print(f"[info] usando credenciais de: {creds}")
    installed = install_credentials(creds)
    print(f"[info] credenciais instaladas em: {installed}")

    dest = Path(args.dest)
    final = download(dest)
    print(f"\n[ok] dataset disponivel em: {final.resolve()}")
    print("Use no treino com:")
    print(f"    python -m src.train --mode hacer --data {dest}")


if __name__ == "__main__":
    main()
