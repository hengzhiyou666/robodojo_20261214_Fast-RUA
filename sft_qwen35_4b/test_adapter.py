"""CPU-only wiring test with a tiny randomly initialized network. No pretrained weights."""
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / ".smoke-deps"), str(HERE / "smoke")]
import run
import torch
from transformers import AutoProcessor, Qwen3_5Config, Qwen3_5ForConditionalGeneration


def fake_base():
    torch.manual_seed(443)
    cfg = json.loads((HERE.parent / "1_models/Qwen3.5-4B/config.json").read_text())
    cfg["text_config"].update(num_hidden_layers=2, layer_types=["linear_attention","full_attention"],
                             hidden_size=32, intermediate_size=64, head_dim=16, num_attention_heads=2,
                             num_key_value_heads=1, linear_num_key_heads=1, linear_num_value_heads=1,
                             linear_key_head_dim=8, linear_value_head_dim=8, dtype="float32",
                             rope_parameters={"mrope_section":[1,1,2],"rope_type":"default","rope_theta":10000.0,
                                              "partial_rotary_factor":0.5})
    cfg["vision_config"].update(hidden_size=32, intermediate_size=64, num_heads=2, depth=1,
                               out_hidden_size=32, deepstack_visual_indexes=[])
    return Qwen3_5ForConditionalGeneration(Qwen3_5Config(**cfg))


if __name__ == "__main__":
    proc=AutoProcessor.from_pretrained(HERE.parent/"1_models/Qwen3.5-4B",local_files_only=True)
    train,val=run.read_samples(proc)
    with TemporaryDirectory() as folder:
        report=run.fit(fake_base(),train,val,Path(folder))
        run.reload_and_check(fake_base(),Path(folder),report,val)
        assert len(report["training"])==3
        print("CPU_FIXTURE_OK")
