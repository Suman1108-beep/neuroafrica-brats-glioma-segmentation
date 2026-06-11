import os

import numpy as np
import torch
from torch import nn

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.variants.network_architecture.swin_unetr import (
    SwinUNETR,
)
from nnunetv2.utilities.plans_handling.plans_handler import (
    ConfigurationManager,
    PlansManager,
)


class nnUNetTrainer_SwinUNETR(nnUNetTrainer):
    @staticmethod
    def build_network_architecture(
        plans_manager: PlansManager,
        configuration_manager: ConfigurationManager,
        num_input_channels,
        num_output_channels: int,
        enable_deep_supervision: bool = False,
    ) -> nn.Module:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"enable_deep_supervision: {enable_deep_supervision}")
        print("USING nnUNetTrainer_SwinUNETR")
        model = SwinUNETR(
            img_size=(128, 128, 128),
            in_channels=num_input_channels,
            out_channels=num_output_channels,
            feature_size=48,
            use_checkpoint=True,
            deep_supervision=enable_deep_supervision,
        ).to(device)
        return model

    def set_deep_supervision_enabled(self, enabled: bool):
        self.network.deep_supervision = enabled

    def _get_deep_supervision_scales(self):
        return list(
            list(i)
            for i in 1
            / np.cumprod(np.vstack(self.configuration_manager.pool_op_kernel_sizes), axis=0)
        )[:-1]
