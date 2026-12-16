import json
from pathlib import Path


def export_runtime_assets(model_dir: str, output_dir: str):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    source, target = Path(model_dir), Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    with safe_open(str(source / "model.safetensors"), framework="pt") as weights:
        save_file(
            {
                "text_embeddings": weights.get_tensor("llm.embed_tokens.weight"),
                "audio_embeddings": weights.get_tensor("audio_embeddings.weight"),
            },
            str(target / "embeddings.safetensors"),
        )
    config = json.loads((source / "config.json").read_text())
    with safe_open(str(source / "audio_tokenizer/model.safetensors"), framework="pt") as weights:
        codebooks = torch.stack(
            [
                weights.get_tensor(f"quantizer.quantizers.{i}.codebook.embed")
                for i in range(config["num_audio_codebook"])
            ]
        )
        save_file({"codebooks": codebooks}, str(target / "codebooks.safetensors"))
    (target / "model_config.json").write_text((source / "config.json").read_text())
    (target / "codec_config.json").write_text((source / "audio_tokenizer/config.json").read_text())
