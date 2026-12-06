from __future__ import annotations

import argparse
from pathlib import Path

import onnx
import onnxsim
import torch
from torch.export import Dim


def export_component(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    vision_branch: str = "generation",
) -> str:
    from tiiny_export.exporters.image_gen.sensenova.image_embedder_wrapper import NEOVisionModelWrapper
    from tiiny_export.exporters.image_gen.sensenova.loading import (
        load_generation_vision_model,
        load_reference_vision_model,
    )

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load model
    print(f"Loading model from {model_dir}...")
    if vision_branch == "generation":
        vision_model = load_generation_vision_model(model_dir)
        output_stem = f"{model_name}_sensenova_image_embedder_cpu"
    elif vision_branch == "reference":
        vision_model = load_reference_vision_model(model_dir)
        output_stem = f"{model_name}_sensenova_reference_image_embedder_cpu"
    else:
        raise ValueError(f"Unsupported SenseNova vision branch: {vision_branch!r}")
    model = NEOVisionModelWrapper.from_vision(vision_model).to("cpu")
    model.eval()

    pixel_values = torch.randn(1, 3, 512, 512, dtype=torch.float32, device="cpu")
    abs_pos_x = torch.zeros(32 * 32, dtype=torch.int64, device="cpu")
    abs_pos_y = torch.zeros(32 * 32, dtype=torch.int64, device="cpu")
    print(f"Creating dummy input with shape {pixel_values.shape}...")

    # Export to ONNX
    onnx_file = output_path / f"{output_stem}.onnx"
    print(f"Exporting model to {onnx_file}...")

    torch.onnx.export(
        model,
        (pixel_values, abs_pos_x, abs_pos_y),  # model inputs
        onnx_file,
        input_names=["pixel_values", "abs_pos_x", "abs_pos_y"],
        output_names=["image_embeds"],
        dynamic_shapes=[
            {
                # Include 736x416 outputs and retain the native reference-image side limit.
                2: Dim("image_height", min=416, max=3456),
                3: Dim("image_width", min=416, max=3456),
            },
            {0: Dim("num_patches", min=1024, max=4 * 4224)},
            {0: Dim("num_patches", min=1024, max=4 * 4224)},
        ],
        export_params=True,
        do_constant_folding=True,
        opset_version=21,
        verbose=False,
        dynamo=True,
    )

    print(f"Model exported successfully to {onnx_file}")

    # Simplify ONNX model
    print("Simplifying ONNX model...")
    onnx_model = onnx.load(str(onnx_file))
    model_opt, check_ok = onnxsim.simplify(onnx_model)

    if check_ok:
        onnx_model = model_opt
        onnx.save(
            onnx_model,
            str(onnx_file),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=f"{onnx_file.stem}.onnx.data",
        )
        print(f"Model simplified and saved to {onnx_file}")
    else:
        print("Warning: ONNX simplification failed, keeping original model")

    # Verify the model
    print("Verifying ONNX model...")
    onnx.checker.check_model(str(onnx_file))
    print("ONNX model verification passed!")

    return str(onnx_file)


def get_expected_component_onnx(
    *,
    model_name: str,
    output_dir: str,
    vision_branch: str = "generation",
) -> str:
    if vision_branch not in ("generation", "reference"):
        raise ValueError(f"Unsupported SenseNova vision branch: {vision_branch!r}")
    suffix = "image_embedder" if vision_branch == "generation" else "reference_image_embedder"
    return str(Path(output_dir) / f"{model_name}_sensenova_{suffix}_cpu.onnx")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export Sensenova Image Embedder CPU to static ONNX graph")
    parser.add_argument(
        "--model-dir",
        type=str,
        required=True,
        help="Path to the pretrained model directory",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to save the exported ONNX model",
    )
    parser.add_argument("--vision-branch", choices=["generation", "reference"], default="generation")

    args = parser.parse_args(argv)

    export_component(
        model_dir=args.model_dir,
        model_name=args.model_name,
        output_dir=args.output_dir,
        vision_branch=args.vision_branch,
    )


def get_expected_onnx_files(argv: list[str]) -> list[str]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model-name", type=str, default="")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--vision-branch", choices=["generation", "reference"], default="generation")
    args, _ = parser.parse_known_args(argv)
    return [
        get_expected_component_onnx(
            model_name=args.model_name,
            output_dir=args.output_dir,
            vision_branch=args.vision_branch,
        )
    ]


if __name__ == "__main__":
    main()
