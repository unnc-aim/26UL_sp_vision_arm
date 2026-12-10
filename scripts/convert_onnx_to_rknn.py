#!/usr/bin/env python3
"""
Convert a RoboMaster YOLO ONNX model to RK3588 .rknn (rknn-toolkit2==2.3.2).
Supports:
  - Automatic topological sort & opset downgrade for Ultralytics FP16 ONNX exports
  - Hybrid quantization (INT8 backbone + FP16 output tail, recommended for armor 4-point models)
  - Pure FP16 or pure INT8 export

Usage (run inside x86_64 Linux / Docker rknn-toolkit2:2.3.2-cpu):
  python3 scripts/convert_onnx_to_rknn.py \
      --onnx model.onnx \
      --output assets/model_hybrid.rknn \
      --dataset dataset.txt \
      --mode hybrid
"""
import argparse
import os
import sys
import tempfile
import onnx
import ruamel.yaml
from rknn.api import RKNN


def prepare_onnx(src_path: str, work_dir: str) -> str:
    m = onnx.load(src_path)
    available = set(i.name for i in m.graph.input) | set(i.name for i in m.graph.initializer)
    remaining = list(m.graph.node)
    sorted_nodes = []
    while remaining:
        progressed = False
        for n in list(remaining):
            if all((inp == "" or inp in available) for inp in n.input):
                sorted_nodes.append(n)
                for out in n.output:
                    if out:
                        available.add(out)
                remaining.remove(n)
                progressed = True
        if not progressed:
            raise RuntimeError(f"ONNX graph topological sort failed ({len(remaining)} nodes left)")

    del m.graph.node[:]
    m.graph.node.extend(sorted_nodes)
    if m.opset_import and m.opset_import[0].version > 19:
        m.opset_import[0].version = 19
        m.ir_version = 9
    onnx.checker.check_model(m)

    out_path = os.path.join(work_dir, "prepared.onnx")
    onnx.save(m, out_path)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Convert YOLO ONNX to RK3588 RKNN (v2.3.2)")
    parser.add_argument("--onnx", required=True, help="Input .onnx model path")
    parser.add_argument("--output", required=True, help="Output .rknn model path")
    parser.add_argument("--dataset", default=None, help="Calibration image list (.txt)")
    parser.add_argument(
        "--mode",
        choices=["hybrid", "int8", "fp16"],
        default="hybrid",
        help="Quantization mode: hybrid (INT8 backbone + FP16 tail, recommended), int8, or fp16",
    )
    parser.add_argument("--platform", default="rk3588", help="Target platform (default: rk3588)")
    args = parser.parse_args()

    if args.mode in ("hybrid", "int8") and not args.dataset:
        sys.exit(f"Error: --dataset is required for --mode {args.mode}")

    with tempfile.TemporaryDirectory() as tmpdir:
        clean_onnx = prepare_onnx(args.onnx, tmpdir)
        rknn = RKNN(verbose=False)

        assert (
            rknn.config(
                mean_values=[[0, 0, 0]],
                std_values=[[255, 255, 255]],
                target_platform=args.platform,
                optimization_level=3,
                quantized_dtype="w8a8",
            )
            == 0
        )
        assert rknn.load_onnx(model=clean_onnx) == 0

        if args.mode == "hybrid":
            orig_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                assert rknn.hybrid_quantization_step1(dataset=os.path.abspath(args.dataset), proposal=False) == 0
                cfg_file = "prepared.quantization.cfg"
                yaml = ruamel.yaml.YAML()
                with open(cfg_file, "r") as f:
                    cfg = yaml.load(f)
                qkeys = list(cfg["quantize_parameters"].keys())
                tail_keys = [
                    k
                    for k in qkeys
                    if (k.startswith("output0") or "Concat_1_output" in k or "Concat_2_output" in k)
                    and not k.endswith("_int8")
                ]
                print("Keeping output tail layers in float16:", tail_keys)
                cfg["custom_quantize_layers"] = {k: "float16" for k in tail_keys}
                with open(cfg_file, "w") as f:
                    yaml.dump(cfg, f)
                assert (
                    rknn.hybrid_quantization_step2(
                        model_input="prepared.model",
                        data_input="prepared.data",
                        model_quantization_cfg=cfg_file,
                    )
                    == 0
                )
            finally:
                os.chdir(orig_cwd)
        else:
            assert rknn.build(do_quantization=(args.mode == "int8"), dataset=args.dataset) == 0

        assert rknn.export_rknn(args.output) == 0
        rknn.release()
        print(f"Exported RKNN model successfully: {args.output}")


if __name__ == "__main__":
    main()
