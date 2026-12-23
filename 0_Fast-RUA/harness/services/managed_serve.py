"""Local Transformers entry point for the managed Fast-RUA policy."""
import os
from pathlib import Path
import sys

adapter_path = os.environ.get("RUA_HARNESS_MODEL_ADAPTER")
if adapter_path and (deps := os.environ.get("RUA_HARNESS_MODEL_ADAPTER_DEPS")):
    sys.path.append(deps)

from transformers import LogitsProcessorList
from transformers.cli import transformers
from transformers.cli.serving import chat_completion, model_manager

sys.path.insert(0, str(Path(__file__).resolve().parent))
from function_generation import ToolHeader


def release_idle_cache(cuda, *, threshold_mib=512):
    """Return unused inference blocks to the simulator and wrist services between decisions."""
    if not cuda.is_initialized():
        return
    mib = 1024 ** 2
    reserved = cuda.memory_reserved()
    live = cuda.memory_allocated()
    if reserved - live >= threshold_mib * mib:
        cuda.empty_cache()
        print(f"[compute cache] live {live // mib} MiB, reserved {reserved // mib} -> "
              f"{cuda.memory_reserved() // mib} MiB", flush=True)


class AdapterModelManager(model_manager.ModelManager):
    def _load_model(self, model_id_and_revision, **kwargs):
        model = super()._load_model(model_id_and_revision, **kwargs)
        model.load_adapter(adapter_path, adapter_name="robodojo_lora")
        model.set_adapter("robodojo_lora")
        model.eval()
        print(f"[model] {model.dtype}, {model.get_memory_footprint() // 2**20} MiB", flush=True)
        print(f"[LoRA active] {adapter_path}", flush=True)
        return model


class ManagedChat(chat_completion.ChatCompletionHandler):
    def _build_generation_config(self, body, model_generation_config, use_cb=False):
        config = super()._build_generation_config(body, model_generation_config, use_cb=use_cb)
        # The server creates an independent generation config per request.
        # Keep the list there only until handing inputs to the generation thread.
        if body.get("tools"):
            if use_cb:
                raise ValueError("Managed tool constraints require non-batched generation.")
            config._rua_tools = {item["function"]["name"]: item["function"].get("parameters", {})
                                 for item in body["tools"]}
        return config

    @staticmethod
    def _constrain(processor, inputs, config):
        specs = vars(config).pop("_rua_tools", None)
        if specs is None:
            return inputs
        tokenizer = getattr(processor, "tokenizer", processor)
        empty = {name for name, spec in specs.items()
                 if spec.get("additionalProperties") is False and not spec.get("properties")}
        header = ToolHeader(specs, lambda text: tokenizer.encode(text, add_special_tokens=False),
                            inputs["input_ids"].shape[-1], no_arguments=empty)
        return dict(inputs, logits_processor=LogitsProcessorList([header]))

    def _streaming(self, request_id, model, processor, model_id, inputs, gen_config, **kwargs):
        inputs = self._constrain(processor, inputs, gen_config)
        return super()._streaming(request_id, model, processor, model_id, inputs, gen_config, **kwargs)

    async def _non_streaming(self, request_id, model, processor, model_id, inputs, gen_config, **kwargs):
        import torch

        inputs = self._constrain(processor, inputs, gen_config)
        try:
            return await super()._non_streaming(request_id, model, processor, model_id, inputs, gen_config, **kwargs)
        finally:
            release_idle_cache(torch.cuda)


if __name__ == "__main__":
    # Serve imports the handler on startup. Only this process uses the subclass.
    chat_completion.ChatCompletionHandler = ManagedChat
    if adapter_path:
        model_manager.ModelManager = AdapterModelManager
    transformers.main()
