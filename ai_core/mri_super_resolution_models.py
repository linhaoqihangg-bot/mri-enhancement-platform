from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Tuple


def strip_state_dict_prefixes(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    cleaned: Dict[str, Any] = {}
    prefixes = ("module.", "_orig_mod.", "model.", "net.", "generator.")
    for key, value in state_dict.items():
        new_key = key
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix):]
                    changed = True
        cleaned[new_key] = value
    return cleaned


def extract_state_dict(loaded: Any) -> Dict[str, Any] | None:
    if not isinstance(loaded, dict):
        return None

    candidate_keys = (
        "state_dict",
        "model_state_dict",
        "generator_state_dict",
        "net_g",
        "params",
        "params_ema",
    )
    for key in candidate_keys:
        value = loaded.get(key)
        if isinstance(value, dict):
            return strip_state_dict_prefixes(value)

    if loaded and all(hasattr(value, "shape") for value in loaded.values()):
        return strip_state_dict_prefixes(loaded)

    return None


def infer_rrdb_count(state_dict: Dict[str, Any]) -> int:
    indexes = []
    for key in state_dict:
        match = re.match(r"rrdb_trunk\.(\d+)\.", key)
        if match:
            indexes.append(int(match.group(1)))
    return max(indexes) + 1 if indexes else 3


def build_mri_super_resolution_model(model_file: Path, state_dict: Dict[str, Any]) -> Tuple[Any, str]:
    import torch
    import torch.nn as nn

    filename = model_file.name.lower()
    keys = set(state_dict)

    class ResidualDenseBlock(nn.Module):
        def __init__(self, in_channels: int, growth_channels: int):
            super().__init__()
            self.leaky_relu = nn.LeakyReLU(0.2, True)
            self.conv1 = nn.Conv2d(in_channels, growth_channels, kernel_size=3, stride=1, padding=1)
            self.conv2 = nn.Conv2d(in_channels + growth_channels, growth_channels, kernel_size=3, stride=1, padding=1)
            self.conv3 = nn.Conv2d(in_channels + growth_channels * 2, growth_channels, kernel_size=3, stride=1, padding=1)
            self.conv4 = nn.Conv2d(in_channels + growth_channels * 3, growth_channels, kernel_size=3, stride=1, padding=1)
            self.conv5 = nn.Conv2d(in_channels + growth_channels * 4, in_channels, kernel_size=3, stride=1, padding=1)

        def forward(self, x):
            x1 = self.leaky_relu(self.conv1(x))
            x2 = self.leaky_relu(self.conv2(torch.cat((x, x1), 1)))
            x3 = self.leaky_relu(self.conv3(torch.cat((x, x1, x2), 1)))
            x4 = self.leaky_relu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
            x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
            return x + x5 * 0.2

    class RRDB(nn.Module):
        def __init__(self, in_channels: int, growth_channels: int):
            super().__init__()
            self.rdb1 = ResidualDenseBlock(in_channels, growth_channels)
            self.rdb2 = ResidualDenseBlock(in_channels, growth_channels)
            self.rdb3 = ResidualDenseBlock(in_channels, growth_channels)

        def forward(self, x):
            out = self.rdb1(x)
            out = self.rdb2(out)
            out = self.rdb3(out)
            return x + out * 0.2

    class Generator(nn.Module):
        def __init__(self, in_channels: int = 1, channels: int = 64, growth_channels: int = 32, rrdb_count: int = 3):
            super().__init__()
            self.leaky_relu = nn.LeakyReLU(0.2, inplace=True)
            self.conv1 = nn.Conv2d(in_channels, channels, kernel_size=3, stride=1, padding=1)
            self.rrdb_trunk = nn.Sequential(*[RRDB(channels, growth_channels) for _ in range(rrdb_count)])
            self.trunk_conv = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
            self.conv_hr = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
            self.conv_last = nn.Conv2d(channels, 1, kernel_size=3, stride=1, padding=1)

        def forward(self, x):
            identity = self.conv1(x)
            trunk = self.trunk_conv(self.rrdb_trunk(identity))
            x = identity + trunk
            x = self.leaky_relu(self.conv_hr(x))
            return self.conv_last(x)

    class FSRCNN(nn.Module):
        def __init__(self, in_channels: int = 1, d: int = 56, s: int = 12, out_channels: int = 1):
            super().__init__()
            self.feature_extraction = nn.Sequential(
                nn.Conv2d(in_channels, d, kernel_size=5, stride=1, padding=2),
                nn.PReLU(d),
            )
            self.shrink = nn.Sequential(
                nn.Conv2d(d, s, kernel_size=1, stride=1, padding=0),
                nn.PReLU(s),
            )
            self.mapping = nn.Sequential(
                nn.Conv2d(s, s, kernel_size=3, stride=1, padding=1),
                nn.PReLU(s),
                nn.Conv2d(s, s, kernel_size=3, stride=1, padding=1),
                nn.PReLU(s),
                nn.Conv2d(s, s, kernel_size=3, stride=1, padding=1),
                nn.PReLU(s),
                nn.Conv2d(s, s, kernel_size=3, stride=1, padding=1),
                nn.PReLU(s),
            )
            self.expand = nn.Sequential(
                nn.Conv2d(s, d, kernel_size=1, stride=1, padding=0),
                nn.PReLU(d),
            )
            self.output = nn.Conv2d(d, out_channels, kernel_size=5, stride=1, padding=2)

        def forward(self, x):
            out = self.feature_extraction(x)
            out = self.shrink(out)
            out = self.mapping(out)
            out = self.expand(out)
            return self.output(out)

    is_fsrcnn = filename.startswith("fsrcnn") or any(key.startswith("feature_extraction.") for key in keys)
    if is_fsrcnn:
        return FSRCNN(), "MRI-Super-Resolution FSRCNN"

    is_esrgan = (
        filename.startswith(("generator", "pretrain", "esrgan"))
        or any(key.startswith("rrdb_trunk.") for key in keys)
        or {"conv1.weight", "trunk_conv.weight", "conv_last.weight"}.issubset(keys)
    )
    if is_esrgan:
        rrdb_count = infer_rrdb_count(state_dict)
        return Generator(rrdb_count=rrdb_count), f"MRI-Super-Resolution ESRGAN/RRDB x{rrdb_count}"

    raise ValueError("无法从权重文件名或 state_dict 结构判断是 ESRGAN 还是 FSRCNN。")
