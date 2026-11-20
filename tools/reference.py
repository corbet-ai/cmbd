#!/usr/bin/env python3
"""Record the conformance reference: the full-precision (fp32) ONNX model run
with onnxruntime on CPU over fixtures/texts.json, written as a .cmbv file
(layout documented in crates/cmbd/src/file.rs).

usage: reference.py MODEL_DIR OUT.cmbv      (needs onnxruntime, tokenizers, numpy)
MODEL_DIR holds tokenizer.json and onnx/model.onnx(+_data)."""
import json, struct, sys, pathlib
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer

model_dir, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
root = pathlib.Path(__file__).resolve().parent.parent
texts = [t["text"] for t in json.loads((root / "fixtures/texts.json").read_text())]
tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
o = ort.SessionOptions(); o.intra_op_num_threads = 4
s = ort.InferenceSession(str(model_dir / "onnx/model.onnx"), o, providers=["CPUExecutionProvider"])
vecs = []
for t in texts:
    ids = np.array([tok.encode(t).ids[:8192]], dtype=np.int64)
    v = s.run(["sentence_embedding"], {
        "input_ids": ids, "attention_mask": np.ones_like(ids),
        "image_features": np.zeros((0, 512), np.float32),
        "video_features": np.zeros((0, 512), np.float32),
        "audio_features": np.zeros((0, 512), np.float32)})[0][0].astype("<f4")
    vecs.append(v / np.linalg.norm(v))
header = json.dumps({"provenance": {"model": "google/embeddinggemma-2", "backend": "onnx-fp32",
    "prompt": "none", "dims": 768, "format": "f32"}, "count": len(vecs)}).encode()
out.write_bytes(b"CMBV" + bytes([1, 0, 0, 0]) + struct.pack("<I", len(header)) + header
                + b"".join(v.astype("<f4").tobytes() for v in vecs))
print("wrote", out, len(vecs), "vectors")
