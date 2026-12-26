from __future__ import annotations

import glob
import logging
import os
import shutil


logger = logging.getLogger(__name__)


def copy_embedding_files(embeddings: dict[str, str], target_dir: str) -> None:
    os.makedirs(target_dir, exist_ok=True)
    for source, destination_name in embeddings.items():
        if os.path.exists(source):
            dest = os.path.join(target_dir, destination_name)
            logger.info("[postprocess] Copy embedding: %s -> %s", source, dest)
            shutil.copy2(source, dest)
        else:
            logger.warning("[postprocess] Embedding source not found, skip: %s", source)


def copy_tokenizer_files(model_dir: str, target_dir: str) -> None:
    os.makedirs(target_dir, exist_ok=True)
    for suffix in ("*.json", "*.txt", "*.jinja", "*.yaml", "*.mvn", "*.tiktoken"):
        for file_path in glob.glob(os.path.join(glob.escape(model_dir), suffix)):
            if os.path.isfile(file_path):
                dest = os.path.join(target_dir, os.path.basename(file_path))
                logger.info("[postprocess] Copy tokenizer file: %s -> %s", file_path, dest)
                shutil.copy2(file_path, dest)
