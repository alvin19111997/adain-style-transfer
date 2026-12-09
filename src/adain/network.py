"""End-to-end AdaIN style transfer network."""

from __future__ import annotations

from typing import NamedTuple

from torch import Tensor, nn

from adain.adain import AdaIN
from adain.config import ModelConfig, PathsConfig
from adain.decoder import Decoder
from adain.vgg_encoder import EncoderFeatures, EncoderWeights, VGGEncoder


class TransferFeatures(NamedTuple):
    """Intermediate tensors required by the training objective."""

    target: Tensor
    style_features: EncoderFeatures


class StyleTransferNet(nn.Module):
    """Encoder, AdaIN and decoder composed into a feed-forward stylisation network.

    Only the decoder holds trainable parameters.
    """

    def __init__(self, encoder: VGGEncoder, decoder: Decoder, eps: float = 1e-5) -> None:
        super().__init__()
        self.encoder = encoder
        self.adain = AdaIN(eps)
        self.decoder = decoder

    @classmethod
    def from_config(
        cls, model: ModelConfig, paths: PathsConfig, *, weights: EncoderWeights | None = None
    ) -> StyleTransferNet:
        """Build a network from configuration.

        Encoder weights resolve in priority order: explicit ``weights`` argument,
        ``paths.vgg_weights``, then ImageNet weights if ``model.pretrained_encoder``.
        """
        if weights is None:
            if paths.vgg_weights is not None:
                weights = paths.vgg_weights
            elif model.pretrained_encoder:
                weights = "imagenet"
        encoder = VGGEncoder(weights, reflection_padding=model.reflection_padding)
        decoder = Decoder(reflection_padding=model.reflection_padding)
        return cls(encoder, decoder, eps=model.eps)

    def transfer(self, content: Tensor, style: Tensor, alpha: float = 1.0) -> TransferFeatures:
        """Encode both images and compute the AdaIN target ``t``."""
        content_feat = self.encoder.encode(content)
        style_feats = self.encoder(style)
        target = self.adain(content_feat, style_feats.relu4_1, alpha)
        return TransferFeatures(target=target, style_features=style_feats)

    def forward(self, content: Tensor, style: Tensor, alpha: float = 1.0) -> Tensor:
        """Stylise ``content`` with ``style``; returns unclamped RGB of the content's shape."""
        out: Tensor = self.decoder(self.transfer(content, style, alpha).target)
        return out
