import torch
from torch import nn

from network.nn import ConvDropoutNormReLU, MTrans, BaBLayer


class MTNet(nn.Module):
    def __init__(self, in_channels, out_channels, **kwargs):
        super().__init__()

        mt_heads = kwargs.get('mt_heads', 1)
        ba_heads = kwargs.get('ba_heads', 2)

        self.in_layer = nn.Sequential(
            ConvDropoutNormReLU(in_channels, 32, (3, 3, 3), (1, 1, 1), groups=2),
            ConvDropoutNormReLU(32, 32, (3, 3, 3), (1, 1, 1), groups=2)
        )

        self.encoders = nn.ModuleList([
            nn.Sequential(
                ConvDropoutNormReLU(32, 64, (3, 3, 3), (2, 2, 2), groups=2)),
            nn.Sequential(
                ConvDropoutNormReLU(64, 128, (3, 3, 3), (2, 2, 2), groups=2),
                ConvDropoutNormReLU(128, 128, (3, 3, 3), (1, 1, 1), groups=2)),
            nn.Sequential(
                MTrans(64, 64, num_heads=mt_heads),
                ConvDropoutNormReLU(256, 256, (3, 3, 3), (2, 2, 2), groups=2),
                ConvDropoutNormReLU(256, 256, (3, 3, 3), (1, 1, 1), groups=2)),
            nn.Sequential(
                MTrans(128, 128, num_heads=mt_heads),
                ConvDropoutNormReLU(512, 512, (3, 3, 3), (2, 2, 2)),
                ConvDropoutNormReLU(512, 512, (3, 3, 3), (1, 1, 1))),
            nn.Sequential(
                ConvDropoutNormReLU(512, 512, (3, 3, 3), (2, 2, 1)),
                ConvDropoutNormReLU(512, 512, (3, 3, 3), (1, 1, 1)))
        ])

        self.stages = nn.ModuleList([
            nn.Sequential(ConvDropoutNormReLU(1024, 512, (3, 3, 3), (1, 1, 1)),
                          ConvDropoutNormReLU(512, 512, (3, 3, 3), (1, 1, 1))),
            nn.Sequential(ConvDropoutNormReLU(512, 256, (3, 3, 3), (1, 1, 1)),
                          ConvDropoutNormReLU(256, 256, (3, 3, 3), (1, 1, 1))),
            nn.Sequential(ConvDropoutNormReLU(256, 128, (3, 3, 3), (1, 1, 1)),
                          ConvDropoutNormReLU(128, 128, (3, 3, 3), (1, 1, 1))),
            nn.Sequential(ConvDropoutNormReLU(128, 64, (3, 3, 3), (1, 1, 1)),
                          ConvDropoutNormReLU(64, 64, (3, 3, 3), (1, 1, 1))),
            nn.Sequential(ConvDropoutNormReLU(64, 32, (3, 3, 3), (1, 1, 1)),
                          ConvDropoutNormReLU(32, 32, (3, 3, 3), (1, 1, 1))),
        ])

        self.trans_convs = nn.ModuleList([
            nn.ConvTranspose3d(512, 512, kernel_size=(2, 2, 1), stride=(2, 2, 1)),
            nn.ConvTranspose3d(512, 256, kernel_size=(2, 2, 2), stride=(2, 2, 2)),
            nn.ConvTranspose3d(256, 128, kernel_size=(2, 2, 2), stride=(2, 2, 2)),
            nn.ConvTranspose3d(128, 64, kernel_size=(2, 2, 2), stride=(2, 2, 2)),
            nn.ConvTranspose3d(64, 32, kernel_size=(2, 2, 2), stride=(2, 2, 2))
        ])

        self.seg_layers = nn.ModuleList([
            nn.Conv3d(512, out_channels, kernel_size=(1, 1, 1), stride=(1, 1, 1)),
            nn.Conv3d(256, out_channels, kernel_size=(1, 1, 1), stride=(1, 1, 1)),
            nn.Conv3d(128, out_channels, kernel_size=(1, 1, 1), stride=(1, 1, 1)),
            nn.Conv3d(64, out_channels, kernel_size=(1, 1, 1), stride=(1, 1, 1)),
            nn.Conv3d(32, out_channels, kernel_size=(1, 1, 1), stride=(1, 1, 1))
        ])

        # boundary attention backwards
        self.bab_layer = BaBLayer(ba_heads)

        # expand boundary
        self.bnd_ex = nn.ModuleList([
            nn.Sequential(
                ConvDropoutNormReLU(1, 32, (1, 1, 1), (1, 1, 1), (0, 0, 0)),
                ConvDropoutNormReLU(32, 32, (1, 1, 1), (1, 1, 1), (0, 0, 0))
            ),
            nn.Sequential(
                ConvDropoutNormReLU(1, 64, (1, 1, 1), (1, 1, 1), (0, 0, 0)),
                ConvDropoutNormReLU(64, 64, (1, 1, 1), (1, 1, 1), (0, 0, 0))
            )
        ])

        # boundary fusion
        self.bnd_fuse = nn.ModuleList([
            nn.Sequential(
                ConvDropoutNormReLU(64, 32, (1, 1, 1), (1, 1, 1), (0, 0, 0)),
                ConvDropoutNormReLU(32, 32, (1, 1, 1), (1, 1, 1), (0, 0, 0))
            ),
            nn.Sequential(
                ConvDropoutNormReLU(128, 64, (1, 1, 1), (1, 1, 1), (0, 0, 0)),
                ConvDropoutNormReLU(64, 64, (1, 1, 1), (1, 1, 1), (0, 0, 0))
            )
        ])

        self.sup_depth = 4
        self.bab_early = 0
        self.__deep_supervision = False
        print('MTNet initialized')

    @property
    def deep_supervision(self):
        return self.__deep_supervision

    @deep_supervision.setter
    def deep_supervision(self, value):
        self.__deep_supervision = value
        self.bab_layer.deep_supervision = value

    def forward_frag(self, x0, ex_bnds):
        skips = [x0]
        t = x0
        for encoder in self.encoders:
            t1 = encoder(t)
            if len(torch.where(torch.isnan(t1[0, 0]))[0]) > 0:
                t = encoder(t)
            else:
                t = t1
            skips.append(t)

        seg_outputs = []
        lup_inp = skips[-1]
        for i in range(len(self.stages)):
            x = self.trans_convs[i](lup_inp)
            x = torch.cat((x, skips[-(i + 2)]), 1)
            x = self.stages[i](x)
            if i >= 3:
                x = self.bnd_fuse[4 - i](torch.cat((x, ex_bnds[4 - i]), 1))
            seg_outputs.append(self.seg_layers[i](x))
            lup_inp = x
        return seg_outputs[::-1]

    def forward(self, x, **kwargs):
        epoch = kwargs.get('epoch')

        x0 = self.in_layer(x)
        bnd_outputs = self.bab_layer(x, x0, epoch)
        ex_bnds = [ex(b) for ex, b in zip(self.bnd_ex, bnd_outputs)]

        if epoch is None or epoch < self.bab_early:
            with torch.no_grad():
                seg_outputs = self.forward_frag(x0, ex_bnds)
        else:
            seg_outputs = self.forward_frag(x0, ex_bnds)

        return [seg_outputs, bnd_outputs] if self.__deep_supervision else seg_outputs[0]


if __name__ == '__main__':
    import torch
    dev = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
    data = torch.randn([1, 2, 96, 96, 64]).to(dev)
    net = MTNet(2, 166).to(dev)
    pred = net(data, **{'epoch': 50})
