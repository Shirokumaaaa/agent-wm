import os


if os.environ.get("SWEGYM_LLAMAFACTORY_COMPAT") == "1":
    from llamafactory.train.sft.trainer import CustomSeq2SeqTrainer

    original_create_optimizer = CustomSeq2SeqTrainer.create_optimizer

    def create_optimizer_compat(self, model=None):
        return original_create_optimizer(self)

    CustomSeq2SeqTrainer.create_optimizer = create_optimizer_compat

if os.environ.get("SWEGYM_SPARSE_LOGITS") == "1":
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    from transformers.models.qwen3_moe.modeling_qwen3_moe import (
        MoeCausalLMOutputWithPast,
        Qwen3MoeForCausalLM,
        load_balancing_loss_func,
    )

    original_qwen3_forward = Qwen3MoeForCausalLM.forward

    def qwen3_sparse_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_router_logits=None,
        logits_to_keep=0,
        **kwargs,
    ):
        if (
            os.environ.get("SWEGYM_STRIP_SINGLE_SEQUENCE_PADDING") == "1"
            and attention_mask is not None
            and getattr(attention_mask, "ndim", None) == 2
            and attention_mask.shape[0] == 1
        ):
            valid_length = int(attention_mask[0].bool().sum().item())
            total_length = int(attention_mask.shape[1])
            if (
                0 < valid_length <= total_length
                and bool(attention_mask[0, :valid_length].bool().all())
                and not bool(attention_mask[0, valid_length:].bool().any())
            ):
                if input_ids is not None:
                    input_ids = input_ids[:, :valid_length]
                if inputs_embeds is not None:
                    inputs_embeds = inputs_embeds[:, :valid_length]
                if labels is not None:
                    labels = labels[:, :valid_length]
                if position_ids is not None and getattr(position_ids, "ndim", None) == 2:
                    position_ids = position_ids[:, :valid_length]
                attention_mask = None
        if labels is None:
            return original_qwen3_forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_router_logits=output_router_logits,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )

        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.output_router_logits
        )
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_router_logits=output_router_logits,
            **kwargs,
        )
        hidden_states = outputs[0]
        shifted_labels = F.pad(labels, (0, 1), value=-100)[..., 1:].contiguous()
        flat_labels = shifted_labels.view(-1)
        valid_labels = flat_labels.ne(-100)
        selected_labels = flat_labels[valid_labels]
        selected_hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])[valid_labels]
        if selected_labels.numel() == 0:
            loss = hidden_states.sum() * 0.0
        else:
            loss_chunks = []
            for start in range(0, selected_labels.numel(), 1024):
                end = min(start + 1024, selected_labels.numel())

                def compute_chunk(hidden_chunk, label_chunk):
                    chunk_logits = self.lm_head(hidden_chunk).float()
                    return F.cross_entropy(chunk_logits, label_chunk, reduction="sum")

                loss_chunks.append(
                    checkpoint(
                        compute_chunk,
                        selected_hidden_states[start:end],
                        selected_labels[start:end],
                        use_reentrant=False,
                    )
                )

            loss_sum = torch.stack(loss_chunks).sum()
            num_items_in_batch = kwargs.get("num_items_in_batch")
            if num_items_in_batch is None:
                loss = loss_sum / selected_labels.numel()
            else:
                if torch.is_tensor(num_items_in_batch):
                    num_items_in_batch = num_items_in_batch.to(loss_sum.device)
                loss = loss_sum / num_items_in_batch

        aux_loss = None
        if output_router_logits:
            aux_loss = load_balancing_loss_func(
                outputs.router_logits,
                self.num_experts,
                self.num_experts_per_tok,
                attention_mask,
            )
            loss += self.router_aux_loss_coef * aux_loss.to(loss.device)

        return MoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=aux_loss,
            logits=None,
            past_key_values=getattr(outputs, "past_key_values", None),
            hidden_states=getattr(outputs, "hidden_states", None),
            attentions=getattr(outputs, "attentions", None),
            router_logits=getattr(outputs, "router_logits", None),
        )

    Qwen3MoeForCausalLM.forward = qwen3_sparse_forward

if os.environ.get("SWEGYM_SANITIZE_LORA_GRADS") == "1":
    import torch
    import torch.distributed as distributed
    from llamafactory.train.sft.trainer import CustomSeq2SeqTrainer

    original_training_step = CustomSeq2SeqTrainer.training_step

    def training_step_with_finite_lora_grads(self, model, inputs, num_items_in_batch=None):
        loss = original_training_step(self, model, inputs, num_items_in_batch)
        replaced = 0
        for parameter in model.parameters():
            if parameter.requires_grad and parameter.grad is not None:
                finite = torch.isfinite(parameter.grad)
                if not bool(finite.all()):
                    replaced += int((~finite).sum().item())
                    torch.nan_to_num_(parameter.grad, nan=0.0, posinf=0.0, neginf=0.0)
        if replaced:
            rank = os.environ.get("RANK", "0")
            clip_device = torch.device("cuda", torch.cuda.current_device())
            squared_norm = torch.zeros((), dtype=torch.float64, device=clip_device)
            gradients = []
            for parameter in model.parameters():
                if parameter.requires_grad and parameter.grad is not None:
                    gradients.append(parameter.grad)
                    squared_norm += parameter.grad.detach().to(device=clip_device, dtype=torch.float64).square().sum()
            if distributed.is_available() and distributed.is_initialized():
                distributed.all_reduce(squared_norm)
            preclip_norm = float(squared_norm.sqrt().item())
            max_norm = float(self.args.max_grad_norm)
            if preclip_norm > max_norm:
                scale = max_norm / preclip_norm
                for gradient in gradients:
                    gradient.mul_(scale)
            print(
                f"SWEGYM_NONFINITE_LORA_GRADIENTS rank={rank} replaced={replaced} preclip_norm={preclip_norm}",
                flush=True,
            )
        return loss

    CustomSeq2SeqTrainer.training_step = training_step_with_finite_lora_grads


if os.environ.get("SWEGYM_SAVE_ACTIVATIONS_ON_CPU") == "1":
    import torch
    from llamafactory.train.sft.trainer import CustomSeq2SeqTrainer

    original_training_step_for_cpu_offload = CustomSeq2SeqTrainer.training_step

    def training_step_with_cpu_activation_offload(
        self, model, inputs, num_items_in_batch=None
    ):
        with torch.autograd.graph.save_on_cpu(pin_memory=True):
            return original_training_step_for_cpu_offload(
                self, model, inputs, num_items_in_batch
            )

    CustomSeq2SeqTrainer.training_step = training_step_with_cpu_activation_offload
