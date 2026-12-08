import torch
import torch.nn as nn
import tinycudann as tcnn


class ShadowMLP(nn.Module):
    HINT_DIMS = 5

    def __init__(self, hidden_size=32, hidden_layers=3, frequency=4, neural_material_size=6):
        super().__init__()
        self.encoding = tcnn.Encoding(3, {
            "otype": "Frequency",
            "n_frequencies": frequency,
        })
        self.network = tcnn.Network(
            neural_material_size + 2 * self.encoding.n_output_dims + self.HINT_DIMS, 1, {
                "otype": "FullyFusedMLP",
                "activation": "LeakyReLU",
                "output_activation": "Sigmoid",
                "n_neurons": hidden_size,
                "n_hidden_layers": hidden_layers,
            })

    def forward(self, wi, pos, neural_material, hint):
        x = torch.cat([self.encoding(wi), self.encoding(pos), neural_material, hint], dim=-1)
        return torch.relu(self.network(x) - 1e-5)
