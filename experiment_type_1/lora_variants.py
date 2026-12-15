"""
Custom LoRA variants that plug into HuggingFace PEFT through its custom-module hook.

Column-scaled LoRA ("colscale"): standard LoRA factors and initialisation plus one learnable
row vector c ∈ R^in that rescales the columns of the adapter delta,

    ΔW = s · B A diag(c)          forward:  y = W_base x + s · B ( A (c ⊙ x) )

c starts at 1 (raw parametrisation) or γ = 0 with c = exp(γ) (exp parametrisation), so the
model starts exactly at standard LoRA. Column j of the delta is c_j · (BA)[:, j], which gives
FFT's column-magnitude profile its own degree of freedom instead of spending rank on it.

Usage (the config carries the mapping, so get_peft_model / add_adapter build the layer):

    config = LoraConfig(r=8, lora_alpha=16, target_modules=[...])
    register_colscale_lora(config, colscale_param="raw")
    model = get_peft_model(model, config)

The extra parameter lives in `module.lora_colscale[adapter_name]` (name contains "lora_" so
PEFT marks it trainable and the experiment script's "lora_" filters pick it up), and is listed
in `adapter_layer_names`, so PEFT's device/dtype moves, set_adapter and requires_grad handling
treat it like lora_A / lora_B. get_delta_weight is overridden, so merge()/unmerge() work.
"""

import functools

import torch
from torch import nn
from peft.tuners.lora.layer import Linear, LoraLayer


class ColScaleLoraLinear(Linear):
    """PEFT lora.Linear with a learnable per-input-feature (column) scale in front of A."""

    adapter_layer_names = Linear.adapter_layer_names + ("lora_colscale",)

    def __init__(self, base_layer, adapter_name, config, r=0, lora_alpha=1,
                 is_target_conv_1d_layer=False, colscale_param="raw", **kwargs):
        # Mirrors lora.Linear.__init__, with the colscale ParameterDict created before
        # update_layer() runs (nn.Module attributes can only be set after nn.Module.__init__).
        nn.Module.__init__(self)
        LoraLayer.__init__(self, base_layer, **kwargs)
        self.lora_colscale = nn.ParameterDict({})
        self.colscale_param = colscale_param
        self.fan_in_fan_out = config.fan_in_fan_out
        self._active_adapter = adapter_name
        self.update_layer(adapter_name, r, lora_alpha=lora_alpha, config=config, **kwargs)
        self.is_target_conv_1d_layer = is_target_conv_1d_layer

    def update_layer(self, adapter_name, r, lora_alpha, config, **kwargs):
        super().update_layer(adapter_name, r, lora_alpha=lora_alpha, config=config, **kwargs)
        assert adapter_name not in self.lora_variant, (
            f"colscale LoRA cannot be combined with a PEFT LoRA variant ({self.lora_variant[adapter_name]})"
        )
        if self.colscale_param == "raw":
            init = torch.ones(self.in_features)
        elif self.colscale_param == "exp":
            init = torch.zeros(self.in_features)
        else:
            raise ValueError(f"Unknown colscale_param {self.colscale_param!r}")
        self.lora_colscale[adapter_name] = nn.Parameter(init)
        self._move_adapter_to_device_of_base_layer(adapter_name)
        self.set_adapter(self.active_adapters, inference_mode=config.inference_mode)

    def col_scale(self, adapter_name):
        """The column-scale vector c (shape (in,)) for one adapter."""
        if self.colscale_param == "raw":
            return self.lora_colscale[adapter_name]
        elif self.colscale_param == "exp":
            return torch.exp(self.lora_colscale[adapter_name])
        else:
            raise ValueError(f"Unknown colscale_param {self.colscale_param!r}")

    def get_delta_weight(self, adapter):
        """ΔW = scaling · B (A diag(c)) — used by PEFT's merge()/unmerge()."""
        weight_A = self.lora_A[adapter].weight * self.col_scale(adapter)[None, :]
        weight_B = self.lora_B[adapter].weight
        assert not self.fan_in_fan_out, "colscale LoRA is only implemented for nn.Linear (fan_in_fan_out=False)"
        return (weight_B @ weight_A) * self.scaling[adapter]

    def forward(self, x, *args, **kwargs):
        self._check_forward_args(x, *args, **kwargs)
        if kwargs.pop("adapter_names", None) is not None:
            raise NotImplementedError("colscale LoRA does not support mixed-batch adapter_names")
        if self.disable_adapters:
            if self.merged:
                self.unmerge()
            return self.base_layer(x, *args, **kwargs)
        if self.merged:
            return self.base_layer(x, *args, **kwargs)

        result = self.base_layer(x, *args, **kwargs)
        torch_result_dtype = result.dtype
        for active_adapter in self.active_adapters:
            if active_adapter not in self.lora_A.keys():
                continue
            lora_A = self.lora_A[active_adapter]
            lora_B = self.lora_B[active_adapter]
            dropout = self.lora_dropout[active_adapter]
            scaling = self.scaling[active_adapter]
            x_a = self._cast_input_dtype(x, lora_A.weight.dtype)
            result = result + lora_B(lora_A(dropout(x_a) * self.col_scale(active_adapter))) * scaling
        return result.to(torch_result_dtype)

    def __repr__(self):
        return "colscale." + nn.Module.__repr__(self)


def register_colscale_lora(lora_config, colscale_param):
    """Make every nn.Linear target of `lora_config` become a ColScaleLoraLinear.

    PEFT's custom-module dispatcher is consulted before its built-in dispatchers (first match
    wins), and instantiates the mapped callable as cls(target, adapter_name, config=..., **kwargs),
    so a partial carrying the parametrisation choice is enough.
    """
    lora_config._register_custom_module(
        {nn.Linear: functools.partial(ColScaleLoraLinear, colscale_param=colscale_param)}
    )
    return lora_config


def _scale_init(param, n):
    """Initial value of a raw (c=1) or exp (γ=0, c=exp(γ)) scale vector of length n."""
    if param == "raw":
        return torch.ones(n)
    elif param == "exp":
        return torch.zeros(n)
    else:
        raise ValueError(f"Unknown scale parametrisation {param!r}")


def _scale_value(param, tensor):
    if param == "raw":
        return tensor
    elif param == "exp":
        return torch.exp(tensor)
    else:
        raise ValueError(f"Unknown scale parametrisation {param!r}")


class RowColScaleLoraLinear(ColScaleLoraLinear):
    """ColScaleLoraLinear plus a learnable per-output-feature (row) scale after B.

        ΔW = s · diag(rw) B A diag(c)      forward:  y = W_base x + s · rw ⊙ ( B ( A (c ⊙ x) ) )

    rw ∈ R^out starts at 1 (raw) or γ = 0 with rw = exp(γ) (exp), so the layer starts at
    standard LoRA. Entry (i, j) of the delta is rw_i · c_j · (sBA)_ij: rows and columns each get
    their own magnitude degree of freedom. The extra parameter is `module.lora_rowscale[name]`.
    """

    adapter_layer_names = ColScaleLoraLinear.adapter_layer_names + ("lora_rowscale",)

    def __init__(self, base_layer, adapter_name, config, r=0, lora_alpha=1,
                 is_target_conv_1d_layer=False, colscale_param="raw", rowscale_param="raw", **kwargs):
        nn.Module.__init__(self)
        LoraLayer.__init__(self, base_layer, **kwargs)
        self.lora_colscale = nn.ParameterDict({})
        self.lora_rowscale = nn.ParameterDict({})
        self.colscale_param = colscale_param
        self.rowscale_param = rowscale_param
        self.fan_in_fan_out = config.fan_in_fan_out
        self._active_adapter = adapter_name
        self.update_layer(adapter_name, r, lora_alpha=lora_alpha, config=config, **kwargs)
        self.is_target_conv_1d_layer = is_target_conv_1d_layer

    def update_layer(self, adapter_name, r, lora_alpha, config, **kwargs):
        super().update_layer(adapter_name, r, lora_alpha=lora_alpha, config=config, **kwargs)
        self.lora_rowscale[adapter_name] = nn.Parameter(_scale_init(self.rowscale_param, self.out_features))
        self._move_adapter_to_device_of_base_layer(adapter_name)
        self.set_adapter(self.active_adapters, inference_mode=config.inference_mode)

    def row_scale(self, adapter_name):
        """The row-scale vector rw (shape (out,)) for one adapter."""
        return _scale_value(self.rowscale_param, self.lora_rowscale[adapter_name])

    def get_delta_weight(self, adapter):
        """ΔW = scaling · diag(rw) B (A diag(c)) — used by PEFT's merge()/unmerge()."""
        return self.row_scale(adapter)[:, None] * super().get_delta_weight(adapter)

    def forward(self, x, *args, **kwargs):
        self._check_forward_args(x, *args, **kwargs)
        if kwargs.pop("adapter_names", None) is not None:
            raise NotImplementedError("rowcolscale LoRA does not support mixed-batch adapter_names")
        if self.disable_adapters:
            if self.merged:
                self.unmerge()
            return self.base_layer(x, *args, **kwargs)
        if self.merged:
            return self.base_layer(x, *args, **kwargs)

        result = self.base_layer(x, *args, **kwargs)
        torch_result_dtype = result.dtype
        for active_adapter in self.active_adapters:
            if active_adapter not in self.lora_A.keys():
                continue
            lora_A = self.lora_A[active_adapter]
            lora_B = self.lora_B[active_adapter]
            dropout = self.lora_dropout[active_adapter]
            scaling = self.scaling[active_adapter]
            x_a = self._cast_input_dtype(x, lora_A.weight.dtype)
            h = lora_B(lora_A(dropout(x_a) * self.col_scale(active_adapter)))
            result = result + h * self.row_scale(active_adapter) * scaling
        return result.to(torch_result_dtype)

    def __repr__(self):
        return "rowcolscale." + nn.Module.__repr__(self)


def register_rowcolscale_lora(lora_config, colscale_param, rowscale_param):
    """Make every nn.Linear target of `lora_config` become a RowColScaleLoraLinear."""
    lora_config._register_custom_module(
        {nn.Linear: functools.partial(RowColScaleLoraLinear, colscale_param=colscale_param,
                                      rowscale_param=rowscale_param)}
    )
    return lora_config
