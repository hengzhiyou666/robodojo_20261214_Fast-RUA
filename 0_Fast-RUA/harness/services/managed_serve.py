"""Local Transformers 5.17 entry point for the managed Fast-RUA policy only."""
from pathlib import Path
import sys

from transformers import LogitsProcessorList
from transformers.cli import transformers
from transformers.cli.serving import chat_completion

sys.path.insert(0, str(Path(__file__).resolve().parent))
from function_generation import ToolHeader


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
        inputs = self._constrain(processor, inputs, gen_config)
        return await super()._non_streaming(request_id, model, processor, model_id, inputs, gen_config, **kwargs)


if __name__ == "__main__":
    # Serve imports the handler on startup. Only this process uses the subclass.
    chat_completion.ChatCompletionHandler = ManagedChat
    transformers.main()
