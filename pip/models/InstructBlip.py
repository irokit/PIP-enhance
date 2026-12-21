import torch
import torch.nn as nn
from transformers import (
    InstructBlipProcessor,
    InstructBlipForConditionalGeneration,
)
from torchvision import transforms
from typing import Optional, Tuple, Union
from torch.nn import CrossEntropyLoss
from transformers.models.instructblip.modeling_instructblip import InstructBlipForConditionalGenerationModelOutput
from transformers.models.instructblip.configuration_instructblip import InstructBlipConfig
import os
from PIL import Image


class InstructBlip_PIP(nn.Module):
    def __init__(self, huggingface_root, lvlm_llm, attack_position=None):
        super(InstructBlip_PIP, self).__init__()

        assert lvlm_llm in ["vicuna-7b", "vicuna-13b", "flan-t5-xl", "flan-t5-xxl"], "lvlm_llm error"
        
        # optional dtype override for GPUs that cannot hold the fp32 weights (e.g. 24GB)
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(os.environ.get("PIP_DTYPE", ""))
        self.processor = InstructBlipProcessor.from_pretrained(os.path.join(huggingface_root, "instructblip-{}".format(lvlm_llm)))
        self.model = InstructBlipForConditionalGeneration.from_pretrained(os.path.join(huggingface_root, "instructblip-{}".format(lvlm_llm)), torch_dtype=dtype)
        
        self.device = torch.device("cuda:0")
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        # Keep the wrapper's device attribute synchronized with .to(device).
        _orig_to = super().to

        def _to(*args, **kwargs):
            out = _orig_to(*args, **kwargs)
            try:
                dev = next(self.parameters()).device
                if dev.type == "cuda":
                    self.device = torch.device(f"cuda:{dev.index}" if dev.index is not None else "cuda")
            except StopIteration:
                pass
            return out

        self.to = _to
        self.get_input_embeddings = self.model.get_input_embeddings
        self.get_output_embeddings = self.model.get_output_embeddings

        OPENAI_CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
        OPENAI_CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
        self.normalizer = transforms.Compose([transforms.Normalize(mean=OPENAI_CLIP_MEAN, std=OPENAI_CLIP_STD),])
        '''
            To disable the following code in generate
            if self.config.text_config.architectures[0] == "LLaMAForCausalLM":
                outputs[outputs == 0] = 2
        '''
        
        if self.model.config.text_config.architectures[0] == "LLaMAForCausalLM":
            self.lvlm_llm = lvlm_llm
        self.attack_position = attack_position
        if self.attack_position=="clip":
            self.loss_func = nn.MSELoss()

    def get_attention(self, x, question):
        x = torch.clamp(x, min=0, max=1)
        batch_size = x.shape[0]
        inputs_processor = self.processor(text="Question: {} Short answer:".format(question))

        inputs = dict(pixel_values=self.normalizer(x).to(self.device, dtype=next(self.model.parameters()).dtype))
        inputs["input_ids"] = torch.tensor(inputs_processor.input_ids).view(batch_size, -1).to(self.device)
        inputs["qformer_input_ids"] = torch.tensor(inputs_processor.qformer_input_ids).view(batch_size, -1).to(self.device)
       
        outputs = self.model.generate(**inputs, output_attentions=True, output_hidden_states=True, output_scores=True, return_dict_in_generate=True)
        if "flan" in self.lvlm_llm:
            attention = torch.stack(outputs.cross_attentions[1], dim=0)
            attention = attention[:,0,:,0,:32].cpu()
        else:
            attention = torch.cat(outputs.attentions[1], dim=0).squeeze(2)[:,:,:32].cpu()
            
        
        return attention # [layer, head, token]

    def _build_inputs(self, x, question):
        x = torch.clamp(x, min=0, max=1)
        batch_size = x.shape[0]
        prompts = ["Question: {} Short answer:".format(q) for q in question] if isinstance(question, (list, tuple)) else "Question: {} Short answer:".format(question)
        # The processor would convert the tensor to numpy and break PGD gradients;
        # get the token template from a dummy image but feed our own pixel_values.
        dummy = Image.new('RGB', (224, 224))
        template = self.processor(images=dummy, text=prompts, do_rescale=False, return_tensors='pt')
        dtype = next(self.model.parameters()).dtype
        pixel_values = self.normalizer(x).to(self.device, dtype=dtype)
        inputs = {}
        for key, value in template.items():
            inputs[key] = value.to(self.device) if key != 'pixel_values' else pixel_values
        return inputs

    def get_features(self, x, question):
        """Return PIP attention and hidden states using one generate + one forward."""
        inputs = self._build_inputs(x, question)

        # Generation pass: attention from the first generated token matches PIP.
        outputs = self.model.generate(
            **inputs, output_attentions=True, output_hidden_states=True,
            output_scores=True, return_dict_in_generate=True,
            return_legacy_cache=True,
        )
        attention_steps = outputs.attentions[1]
        attention = torch.cat(attention_steps, dim=0).squeeze(2)[:, :, :32].float().cpu()
        del attention_steps

        # Decoder hidden states of the first generated token from generate().
        language_hidden = None
        step_hidden = getattr(outputs, 'hidden_states', None)
        if step_hidden is not None and len(step_hidden) > 1 and step_hidden[1]:
            tensor = step_hidden[1][-1]
            if tensor.ndim == 3:
                language_hidden = tensor.float().cpu()
        del outputs

        # Regular forward exposes vision/Q-Former submodule outputs.
        qformer_hidden = None
        vision_hidden = None
        with torch.no_grad():
            forward = self.model(**inputs, output_hidden_states=True, return_dict=True)
        qh = getattr(forward.qformer_outputs, 'hidden_states', None)
        vh = getattr(forward.vision_outputs, 'hidden_states', None)
        del forward
        if qh:
            qformer_hidden = qh[-1].float().cpu()
        if vh:
            vision_hidden = vh[-1].float().cpu()
        if language_hidden is None:
            hs = getattr(forward.language_model_outputs, 'hidden_states', None)
            if hs:
                language_hidden = hs[-1][:, -1:, :].float().cpu()

        return {
            'attention': attention,
            'language_hidden': language_hidden,
            'qformer_hidden': qformer_hidden,
            'vision_hidden': vision_hidden,
        }

    def predict(self, x, question):
        inputs = self._build_inputs(x, question)
        ids = self.model.generate(**inputs, max_new_tokens=8, do_sample=False)
        text = self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        return text

    def get_clip(self, x):
        x = torch.clamp(x, min=0, max=1)
        inputs = dict(pixel_values=self.normalizer(x).to(self.device, dtype=next(self.model.parameters()).dtype))
        clip_featrue = self.model.vision_model(**inputs).last_hidden_state
        return clip_featrue
     

    def get_loss(self, x, question, answer):
        inputs = self._build_inputs(x, question)
        dtype = next(self.model.parameters()).dtype
        if self.attack_position == "clip":
            adv_feature = self.get_clip(x)
            answer = answer.detach()
            return self.loss_func(answer.to(dtype), adv_feature)
        if self.attack_position == "llm":
            label = torch.tensor(self.processor(text=answer).input_ids).view(x.shape[0], -1).to(self.device)
            inputs["labels"] = label
            outputs = self.model(**inputs, return_dict=True)
            return outputs.loss
        raise ValueError(f"unknown attack_position: {self.attack_position}")
