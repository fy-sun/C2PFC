import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):

    def __init__(self, input_dim=2048, embed_dim=768):
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        x = self.proj(x)
        return x


class DecoderHead(nn.Module):

    def __init__(self,
                 in_channels=[64, 128, 320, 512],
                 num_classes=40,
                 dropout_ratio=0.1,
                 norm_layer=nn.BatchNorm2d,
                 embed_dim=768,
                 align_corners=False):
        super(DecoderHead, self).__init__()
        self.num_classes = num_classes
        self.dropout_ratio = dropout_ratio
        self.align_corners = align_corners
        self.in_channels = in_channels

        self.dropout = nn.Dropout2d(dropout_ratio) if dropout_ratio > 0 else nn.Identity()

        c1_in_channels, c2_in_channels, c3_in_channels, c4_in_channels = self.in_channels
        embedding_dim = embed_dim
        self.linear_c4 = MLP(input_dim=c4_in_channels, embed_dim=embedding_dim)
        self.linear_c3 = MLP(input_dim=c3_in_channels, embed_dim=embedding_dim)
        self.linear_c2 = MLP(input_dim=c2_in_channels, embed_dim=embedding_dim)
        self.linear_c1 = MLP(input_dim=c1_in_channels, embed_dim=embedding_dim)

        self.linear_fuse = nn.Sequential(
            nn.Conv2d(in_channels=embedding_dim * 4, out_channels=embedding_dim, kernel_size=1),
            norm_layer(embedding_dim),
            nn.ReLU(inplace=True)
        )

        self.linear_pred = nn.Conv2d(embedding_dim, self.num_classes, kernel_size=1)

    def forward(self, inputs):
        c1, c2, c3, c4 = inputs
        n = c4.shape[0]

        _c4 = self.linear_c4(c4).permute(0, 2, 1).reshape(n, -1, c4.shape[2], c4.shape[3])
        _c4 = F.interpolate(_c4, size=c1.shape[2:], mode='bilinear', align_corners=self.align_corners)

        _c3 = self.linear_c3(c3).permute(0, 2, 1).reshape(n, -1, c3.shape[2], c3.shape[3])
        _c3 = F.interpolate(_c3, size=c1.shape[2:], mode='bilinear', align_corners=self.align_corners)

        _c2 = self.linear_c2(c2).permute(0, 2, 1).reshape(n, -1, c2.shape[2], c2.shape[3])
        _c2 = F.interpolate(_c2, size=c1.shape[2:], mode='bilinear', align_corners=self.align_corners)

        _c1 = self.linear_c1(c1).permute(0, 2, 1).reshape(n, -1, c1.shape[2], c1.shape[3])

        feat = self.linear_fuse(torch.cat([_c4, _c3, _c2, _c1], dim=1))
        logits = self.linear_pred(self.dropout(feat))
        return logits, feat


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, norm_layer=nn.BatchNorm2d):
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False),
            norm_layer(out_channels),
            nn.ReLU(inplace=True),
        )


class FPNDecoderHead(nn.Module):

    def __init__(self,
                 in_channels=[64, 128, 320, 512],
                 num_classes=40,
                 dropout_ratio=0.1,
                 norm_layer=nn.BatchNorm2d,
                 embed_dim=64,
                 align_corners=False):
        super().__init__()
        self.in_channels = list(in_channels)
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.align_corners = align_corners
        self.dropout = nn.Dropout2d(dropout_ratio) if dropout_ratio > 0 else nn.Identity()

        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(ch, embed_dim, kernel_size=1) for ch in self.in_channels
        ])
        self.fpn_convs = nn.ModuleList([
            ConvBNReLU(embed_dim, embed_dim, kernel_size=3, norm_layer=norm_layer)
            for _ in self.in_channels
        ])
        self.linear_fuse = nn.Sequential(
            nn.Conv2d(embed_dim * 4, embed_dim, kernel_size=1, bias=False),
            norm_layer(embed_dim),
            nn.ReLU(inplace=True),
        )
        self.linear_pred = nn.Conv2d(embed_dim, num_classes, kernel_size=1)

    def forward(self, inputs):
        c1, c2, c3, c4 = inputs
        laterals = [conv(x) for conv, x in zip(self.lateral_convs, [c1, c2, c3, c4])]

        for i in range(3, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i],
                size=laterals[i - 1].shape[2:],
                mode='bilinear',
                align_corners=self.align_corners,
            )

        pyramid = [conv(x) for conv, x in zip(self.fpn_convs, laterals)]
        out_size = pyramid[0].shape[2:]
        pyramid = [
            pyramid[0],
            F.interpolate(pyramid[1], size=out_size, mode='bilinear', align_corners=self.align_corners),
            F.interpolate(pyramid[2], size=out_size, mode='bilinear', align_corners=self.align_corners),
            F.interpolate(pyramid[3], size=out_size, mode='bilinear', align_corners=self.align_corners),
        ]

        feat = self.linear_fuse(torch.cat(pyramid, dim=1))
        logits = self.linear_pred(self.dropout(feat))
        return logits, feat


def build_decoder(decoder_type,
                  in_channels,
                  num_classes,
                  norm_layer=nn.BatchNorm2d,
                  embed_dim=64,
                  dropout_ratio=0.1,
                  align_corners=False):
    decoder_type = str(decoder_type).lower()
    if decoder_type == 'mlp':
        return DecoderHead(
            in_channels=in_channels,
            num_classes=num_classes,
            norm_layer=norm_layer,
            embed_dim=embed_dim,
            dropout_ratio=dropout_ratio,
            align_corners=align_corners,
        )
    if decoder_type == "fpn":
        return FPNDecoderHead(
            in_channels=in_channels,
            num_classes=num_classes,
            norm_layer=norm_layer,
            embed_dim=embed_dim,
            dropout_ratio=dropout_ratio,
            align_corners=align_corners,
        )
    raise ValueError(f"Unsupported decoder_type={decoder_type}. Use 'mlp' or 'fpn'.")
