#!/usr/bin/env python3
"""Convert an exported actor (policy.onnx: Gemm/ELU layers) into a .npz for rebot_lab.policy_io.NumpyMLPPolicy and
check that both give the same actions. Uses ONNX's reference evaluator if onnxruntime is absent:

    python tools/onnx_to_npz.py deploy/policies/bounce_v5_it2999.onnx
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab.policy_io import NumpyMLPPolicy  # noqa: E402


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("--bounce-span", type=str, default=None,
                        help="Optional comma-separated per-joint bounce span (rad) to embed as metadata")
    args = parser.parse_args()
    src = args.src
    m = onnx.load(str(src))
    init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    W, b = [], []
    acts = []
    for n in m.graph.node:
        if n.op_type == "Gemm":
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
            if attrs.get("transA", 0) or attrs.get("alpha", 1.0) != 1.0 or attrs.get("beta", 1.0) != 1.0:
                raise SystemExit(f"unsupported Gemm attributes {attrs}")
            w = init[n.input[1]]
            W.append(w if attrs.get("transB", 0) else w.T)
            b.append(init[n.input[2]])
        elif n.op_type == "Elu":
            acts.append(n.op_type)
        else:
            raise SystemExit(f"unsupported op {n.op_type}: only Gemm + Elu MLPs")
    if len(acts) != len(W) - 1:
        raise SystemExit("expected an ELU after every layer but the last")
    out = src.with_suffix(".npz")
    payload = {**{f"W{i}": w for i, w in enumerate(W)}, **{f"b{i}": x for i, x in enumerate(b)}}
    if args.bounce_span:
        payload["bounce_span"] = np.array([float(v) for v in args.bounce_span.split(",")], dtype=np.float64)
    np.savez(out, **payload)
    try:
        import onnxruntime as ort
    except ModuleNotFoundError as exc:
        if exc.name != "onnxruntime":
            raise
        from onnx.reference import ReferenceEvaluator

        sess = ReferenceEvaluator(m)
    else:
        sess = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    pol = NumpyMLPPolicy(out)
    rng = np.random.default_rng(0)
    err = 0.0
    for _ in range(200):
        o = rng.normal(0, 1, W[0].shape[1]).astype(np.float32)
        a_ref = sess.run(None, {m.graph.input[0].name: o[None]})[0][0]
        err = max(err, float(np.abs(pol(o) - a_ref).max()))
    print(f"{out}: {len(W)} layers {[w.shape for w in W]}, max |numpy - {type(sess).__name__}| = {err:.2e}")
    if err > 1e-4:
        raise SystemExit("MISMATCH")


if __name__ == "__main__":
    main()
