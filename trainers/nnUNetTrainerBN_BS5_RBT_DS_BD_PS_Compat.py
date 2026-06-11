from dynamic_network_architectures.architectures.unet import (
    PlainConvUNet,
    ResidualEncoderUNet,
)
from dynamic_network_architectures.building_blocks.helper import get_matching_batchnorm
from dynamic_network_architectures.initialization.weight_init import (
    InitWeights_He,
    init_last_bn_before_add_to_0,
)
import numpy as np
import torch
from torch import nn

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.plans_handling.plans_handler import (
    ConfigurationManager,
    PlansManager,
)


class nnUNetTrainerBN_BS5_RBT_DS_BD_PS(nnUNetTrainer):
    @staticmethod
    def build_network_architecture(
        plans_manager: PlansManager,
        configuration_manager: ConfigurationManager,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ) -> nn.Module:
        print("USING nnUNetTrainerBN_BS5_RBT_DS_BD_PS")
        conv_op = nn.Conv3d
        network_class_name = configuration_manager.UNet_class_name
        mapping = {
            "PlainConvUNet": PlainConvUNet,
            "ResidualEncoderUNet": ResidualEncoderUNet,
        }
        network_class = mapping[network_class_name]
        kwargs = {
            "conv_bias": True,
            "norm_op": get_matching_batchnorm(conv_op),
            "norm_op_kwargs": {"eps": 1e-5, "affine": True},
            "dropout_op": None,
            "dropout_op_kwargs": None,
            "nonlin": nn.LeakyReLU,
            "nonlin_kwargs": {"inplace": True},
        }
        conv_or_blocks_per_stage = {
            (
                "n_conv_per_stage"
                if network_class != ResidualEncoderUNet
                else "n_blocks_per_stage"
            ): configuration_manager.n_conv_per_stage_encoder,
            "n_conv_per_stage_decoder": configuration_manager.n_conv_per_stage_decoder,
        }
        model = network_class(
            input_channels=num_input_channels,
            n_stages=len(configuration_manager.conv_kernel_sizes),
            features_per_stage=[
                min(
                    configuration_manager.UNet_base_num_features * 2**i,
                    configuration_manager.unet_max_num_features,
                )
                for i in range(len(configuration_manager.conv_kernel_sizes))
            ],
            conv_op=conv_op,
            kernel_sizes=configuration_manager.conv_kernel_sizes,
            strides=configuration_manager.pool_op_kernel_sizes,
            num_classes=num_output_channels,
            deep_supervision=enable_deep_supervision,
            **conv_or_blocks_per_stage,
            **kwargs,
        )
        model.apply(InitWeights_He(1e-2))
        if network_class == ResidualEncoderUNet:
            model.apply(init_last_bn_before_add_to_0)
        return model

    def _get_deep_supervision_scales(self):
        return list(
            list(i)
            for i in 1
            / np.cumprod(np.vstack(self.configuration_manager.pool_op_kernel_sizes), axis=0)
        )[:-1]

