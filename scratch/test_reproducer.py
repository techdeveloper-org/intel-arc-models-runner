import tempfile
import json
from pathlib import Path
import openvino as ov
import openvino.opset13 as ops
import openvino_genai

# Dynamic shape model with wrong output name
param1 = ops.parameter([-1, -1], ov.Type.i64, name="input_ids")
param2 = ops.parameter([-1, -1], ov.Type.i64, name="attention_mask")
param3 = ops.parameter([-1], ov.Type.i32, name="beam_idx")
bias = ops.constant(1, ov.Type.i64)
add = ops.add(param1, bias, name="add")
res = ops.result(add, name="wrong_output")
model = ov.Model([res], [param1, param2, param3], "dummy_model")

with tempfile.TemporaryDirectory() as tmp_dir:
    tmp_path = Path(tmp_dir)
    ov.save_model(model, tmp_path / "openvino_model.xml")
    
    config = {
        "model_type": "custom",
        "vocab_size": 32000
    }
    with open(tmp_path / "config.json", "w") as f:
        json.dump(config, f)
        
    models_dir = Path("models")
    tok_xml = list(models_dir.glob("**/openvino_tokenizer.xml"))
    if tok_xml:
        tok_dir = tok_xml[0].parent
        for f in tok_dir.glob("openvino_tokenizer.*"):
            (tmp_path / f.name).write_bytes(f.read_bytes())
        for f in tok_dir.glob("tokenizer*"):
            (tmp_path / f.name).write_bytes(f.read_bytes())
        for f in tok_dir.glob("special_tokens_map.json"):
            (tmp_path / f.name).write_bytes(f.read_bytes())
        
        print("[*] Instantiating LLMPipeline...")
        try:
            pipe = openvino_genai.LLMPipeline(str(tmp_path), "CPU")
            print("[*] Calling generate()...")
            out = pipe.generate("Hello world", max_new_tokens=5)
            print("[*] Output:", out)
        except Exception as ex:
            print("[!] Caught exception:")
            print(type(ex), ex)
