from __future__ import annotations

from typing import Any

import torch
from torch import nn
from transformers import AutoModel

from .common import MODEL_NAME, ROSETTA_TARGETS


class ESM2RosettaRegressor(nn.Module):
    """
    ESM-2 encoder plus a multi-target Rosetta regression head.

    Pooling is strictly residue-only mean pooling:
      * exclude <cls>
      * exclude <eos>
      * exclude padding
    """

    def __init__(
        self,
        *,
        condition: str,
        local_files_only: bool,
        gradient_checkpointing: bool,
    ) -> None:
        super().__init__()

        self.condition = condition.upper()
        if self.condition not in {"GENTLE", "L2SP", "PARTIAL"}:
            raise ValueError(f"Unsupported condition: {condition}")

        self.encoder = AutoModel.from_pretrained(
            MODEL_NAME,
            local_files_only=local_files_only,
        )

        if gradient_checkpointing:
            if not hasattr(self.encoder, "gradient_checkpointing_enable"):
                raise RuntimeError("Loaded ESM model does not support gradient checkpointing.")
            self.encoder.gradient_checkpointing_enable()
            self.encoder.config.use_cache = False

        hidden_size = int(self.encoder.config.hidden_size)
        self.head = nn.Linear(hidden_size, len(ROSETTA_TARGETS))

        self._l2sp_anchor: dict[str, torch.Tensor] = {}
        self._configure_trainable_parameters()

        if self.condition == "L2SP":
            # Anchors are intentionally not registered buffers. They should not
            # be serialized into checkpoints or mistaken for trainable weights.
            self._l2sp_anchor = {
                name: parameter.detach().to(dtype=torch.float32).cpu().clone()
                for name, parameter in self.encoder.named_parameters()
                if parameter.requires_grad
            }

    def _configure_trainable_parameters(self) -> None:
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(True)

        for parameter in self.head.parameters():
            parameter.requires_grad_(True)

        if self.condition != "PARTIAL":
            return

        encoder_stack = getattr(self.encoder, "encoder", None)
        layers = getattr(encoder_stack, "layer", None)

        if layers is None or len(layers) != 33:
            raise RuntimeError(
                "Expected Hugging Face ESM-2 encoder.encoder.layer with 33 layers; "
                f"observed {None if layers is None else len(layers)}."
            )

        # Freeze all ESM components first, including token embeddings.
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)

        # ESM-2 t33: final 25% is defined here as the last nine layers.
        for layer in layers[-9:]:
            for parameter in layer.parameters():
                parameter.requires_grad_(True)

        final_norm = getattr(encoder_stack, "emb_layer_norm_after", None)
        if final_norm is None:
            raise RuntimeError(
                "Expected ESM final normalization at encoder.emb_layer_norm_after."
            )

        for parameter in final_norm.parameters():
            parameter.requires_grad_(True)

        for parameter in self.head.parameters():
            parameter.requires_grad_(True)

    def move_l2sp_anchor_to(self, device: torch.device) -> None:
        if self.condition != "L2SP":
            return

        self._l2sp_anchor = {
            name: anchor.to(device=device, non_blocking=True)
            for name, anchor in self._l2sp_anchor.items()
        }

    def l2sp_penalty(self) -> torch.Tensor:
        """
        Normalized squared displacement from pretrained encoder weights:

            sum_i ||theta_i - theta0_i||^2 / number_of_trainable_encoder_params
        """
        if self.condition != "L2SP":
            return torch.zeros((), device=next(self.parameters()).device)

        squared_sum: torch.Tensor | None = None
        parameter_count = 0

        for name, parameter in self.encoder.named_parameters():
            if not parameter.requires_grad:
                continue

            anchor = self._l2sp_anchor[name]
            displacement = parameter.float() - anchor
            term = displacement.square().sum()

            squared_sum = term if squared_sum is None else squared_sum + term
            parameter_count += parameter.numel()

        if squared_sum is None or parameter_count == 0:
            raise RuntimeError("L2SP has no trainable encoder parameters.")

        return squared_sum / parameter_count

    def encoder_trainable_parameters(self) -> list[nn.Parameter]:
        return [
            parameter
            for parameter in self.encoder.parameters()
            if parameter.requires_grad
        ]

    def parameter_summary(self) -> dict[str, int]:
        encoder_trainable = sum(
            parameter.numel()
            for parameter in self.encoder.parameters()
            if parameter.requires_grad
        )
        encoder_frozen = sum(
            parameter.numel()
            for parameter in self.encoder.parameters()
            if not parameter.requires_grad
        )
        head_trainable = sum(parameter.numel() for parameter in self.head.parameters())

        return {
            "encoder_trainable_parameters": encoder_trainable,
            "encoder_frozen_parameters": encoder_frozen,
            "head_trainable_parameters": head_trainable,
            "total_trainable_parameters": encoder_trainable + head_trainable,
        }

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        output = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )

        hidden = output.last_hidden_state

        residue_mask = attention_mask.bool()

        special_ids = {
            self.encoder.config.pad_token_id,
            self.encoder.config.bos_token_id,
            self.encoder.config.eos_token_id,
        }

        for token_id in special_ids:
            if token_id is not None:
                residue_mask &= input_ids.ne(token_id)

        denominator = residue_mask.sum(dim=1)

        if torch.any(denominator == 0):
            raise RuntimeError("Encountered sequence with zero residue tokens after masking.")

        pooled = (
            hidden * residue_mask.unsqueeze(-1).to(hidden.dtype)
        ).sum(dim=1) / denominator.unsqueeze(-1).to(hidden.dtype)

        return self.head(pooled)
