import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Import your graph functions
from Connectome_Reader import Connectome_Reader
from functions.neuron_neuron import s_to_i_and_m, na_to_s_and_m, m_to_s_and_na
from functions.interneuron import s_to_s, na_to_na, m_to_m
from functions.reservoir import s_to_i_and_m_reservoir, na_to_s_and_m_reservoir, m_to_s_and_na_reservoir

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)

class ElegansCifarRecon(nn.Module):
    def __init__(self, path_connectome='celegans/celegans.graphml.xml', patch_pattern=14, factor=1):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.patch_pattern = patch_pattern
        self.factor = factor
        self.act_fun = "relu"
        self.unique_name = 0
        
        # 1. ENCODER (Upgraded for 3-Channel RGB)
        self.enc_res1 = ResidualBlock(3, 8 * self.factor) # <--- 3 color channels
        self.enc_res2 = ResidualBlock(8 * self.factor, 8 * self.factor)
        
        # CIFAR is 32x32. After two max_pools, it is 8x8.
        self.fc0 = nn.Linear(8 * self.factor * 8 * 8, self.patch_pattern)
        
        self.ln_s_init = nn.LayerNorm(self.patch_pattern)
        self.ln_e = nn.LayerNorm(self.patch_pattern)
        self.ln_x = nn.LayerNorm(self.patch_pattern)
        self.flux_norm = nn.LayerNorm(self.patch_pattern)
        
        # 2. DECODER
        self.fc1 = nn.Linear(self.patch_pattern, self.patch_pattern)
        self.fc2 = nn.Linear(self.patch_pattern, 512)
        self.fc3 = nn.Linear(512, 256)
        self.fc4 = nn.Linear(256, 128)
        self.bn = nn.BatchNorm2d(8)
        self.dec_res1 = ResidualBlock(8, 8 * self.factor)
        self.dec_res2 = ResidualBlock(8 * self.factor, 16 * self.factor)
        
        # Output is 3 channels to reconstruct the RGB colors
        self.conv_out = nn.Conv2d(16 * self.factor, 3, kernel_size=3, padding=1) # <--- 3 color channels

        # 3. CONNECTOME
        self.elegans_graph = Connectome_Reader(path_connectome)
        self.gg = self.elegans_graph.read(1, 0, 0)
        self.matrix = np.zeros((self.gg.vcount(), self.gg.vcount()))
        self.synapses = nn.ModuleDict()
        self._build_topology()

    def t_n(self, label, synapse_type, node_a, node_b):
        self.unique_name += 1
        return f"{label}_{self.unique_name}{synapse_type}_{node_a}_{node_b}"

    def net_tensor_track(self, i, j, el=None):
        if el == "E":
            self.matrix[i][j] = 1
            self.matrix[j][i] = 1
        else:
            self.matrix[i][j] = 1

    def _build_topology(self):
        N = self.gg.vcount() + 1
        sensors, interneurons, motors = [None] * N, [None] * N, [None] * N

        s_to_i_and_m_reservoir(self.gg, sensors, motors, interneurons, self.patch_pattern, self.act_fun, True, self.net_tensor_track, self.t_n, self.synapses, mode="build", verbose=False)
        na_to_s_and_m_reservoir(self.gg, sensors, motors, interneurons, self.patch_pattern, self.act_fun, True, self.net_tensor_track, self.t_n, self.synapses, mode="build", verbose=False)
        m_to_s_and_na_reservoir(self.gg, sensors, motors, interneurons, self.patch_pattern, self.act_fun, True, self.net_tensor_track, self.t_n, self.synapses, mode="build", verbose=False)

        s_to_s(self.gg, sensors, motors, self.net_tensor_track, mode="build", verbose=False)
        na_to_na(self.gg, interneurons, self.net_tensor_track, mode="build", verbose=False)
        m_to_m(self.gg, motors, sensors, self.net_tensor_track, mode="build", verbose=False)

        self.mot_tag_count = sum(1 for key in self.synapses.keys() if key.startswith("M_"))
        
        D = self.patch_pattern
        num_heads = min(max(1, self.mot_tag_count), D)
        while num_heads > 1 and (D % num_heads != 0): num_heads -= 1
            
        self.multihead_attn = nn.MultiheadAttention(embed_dim=D, num_heads=max(1, num_heads), batch_first=True)
        self.attn_layer_norm = nn.LayerNorm(D)

    def _execute_latent_graph(self, x_node):
        self.unique_name = 0 
        N = self.gg.vcount() + 1
        sensors, interneurons, motors = [None] * N, [None] * N, [None] * N

        roles = self.gg.vs()['role']
        for i, role in enumerate(roles):
            if role in ['S', 0]: sensors[i] = x_node

        s_to_i_and_m_reservoir(self.gg, sensors, motors, interneurons, self.patch_pattern, self.act_fun, True, self.net_tensor_track, self.t_n, self.synapses, mode="forward", verbose=False)
        na_to_s_and_m_reservoir(self.gg, sensors, motors, interneurons, self.patch_pattern, self.act_fun, True, self.net_tensor_track, self.t_n, self.synapses, mode="forward", verbose=False)
        m_to_s_and_na_reservoir(self.gg, sensors, motors, interneurons, self.patch_pattern, self.act_fun, True, self.net_tensor_track, self.t_n, self.synapses, mode="forward", verbose=False)

        s_to_s(self.gg, sensors, motors, self.net_tensor_track, mode="forward", verbose=False)
        na_to_na(self.gg, interneurons, self.net_tensor_track, mode="forward", verbose=False)
        m_to_m(self.gg, motors, sensors, self.net_tensor_track, mode="forward", verbose=False)

        mot_feats = [m for m in motors if m is not None]
        if not mot_feats: return x_node.unsqueeze(1)

        merged_m1 = torch.stack(mot_feats, dim=1) 
        q = x_node.unsqueeze(1) 
        output_tensor, _ = self.multihead_attn(q, merged_m1, merged_m1)
        return self.attn_layer_norm(output_tensor) 

    def forward(self, x):
        # 1. ENCODER
        x = F.max_pool2d(self.enc_res1(x), 2)
        x = F.max_pool2d(self.enc_res2(x), 2)

        xp = torch.flatten(x, start_dim=1) 
        xp = F.relu(self.fc0(xp))
        xp = self.ln_s_init(xp)
        xp = torch.tanh(xp) # NaN Armor 1

        # 2. CONNECTOME
        xe = self._execute_latent_graph(xp)
        if isinstance(xe, torch.Tensor) and xe.dim() == 3: xe = xe.squeeze(1)
        xe = torch.nan_to_num(xe, nan=0.0, posinf=10.0, neginf=-10.0) # NaN Armor 2

        # FLUX ALIGNMENT
        flux_x = self.ln_x(xp)
        flux_e = self.ln_e(xe)
        encoded = self.flux_norm(flux_e * flux_x)

        # 3. DECODER
        encoded = F.relu(self.fc1(encoded))
        encoded = F.relu(self.fc2(encoded))
        encoded = F.relu(self.fc3(encoded))
        encoded = F.relu(self.fc4(encoded))

        # Reshape back to 4x4 spatial layout
        encoded = encoded.view(encoded.size(0), 8, 4, 4)
        encoded = self.bn(encoded)

        # Upsample 4x4 -> 8x8
        x = F.interpolate(self.dec_res1(encoded), scale_factor=2, mode="nearest")
        
        # Upsample 8x8 -> 16x16
        x = F.interpolate(self.dec_res2(x), scale_factor=2, mode="nearest")
        
        # Final Upsample 16x16 -> 32x32 (Natural CIFAR dimension)
        x = F.interpolate(x, scale_factor=2, mode="nearest") 

        # Using Sigmoid to ensure the 3 RGB output channels stay strictly between 0 and 1
        return torch.sigmoid(self.conv_out(x))