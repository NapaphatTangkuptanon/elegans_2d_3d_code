import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Import your graph functions
from Connectome_Reader import Connectome_Reader
from functions.neuron_neuron import s_to_i_and_m, na_to_s_and_m, m_to_s_and_na
from functions.interneuron import s_to_s, na_to_na, m_to_m
from functions.reservoir import s_to_i_and_m_reservoir, na_to_s_and_m_reservoir, m_to_s_and_na_reservoir

class ElegansTimeSeries(nn.Module):
    def __init__(self, path_connectome='celegans/celegans.graphml.xml', input_features=1, seq_length=50, patch_pattern=14):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.patch_pattern = patch_pattern
        self.act_fun = "relu"
        self.unique_name = 0
        self.seq_length = seq_length
        self.input_features = input_features
        
        # 1. ENCODER: LSTM (Reads the time sequence)
        self.lstm_enc = nn.LSTM(input_size=input_features, hidden_size=64, batch_first=True)
        self.fc0 = nn.Linear(64, self.patch_pattern)
        
        # Norms
        self.ln_s_init = nn.LayerNorm(self.patch_pattern)
        self.ln_e = nn.LayerNorm(self.patch_pattern)
        self.ln_x = nn.LayerNorm(self.patch_pattern)
        self.flux_norm = nn.LayerNorm(self.patch_pattern)
        
        # 2. READ CONNECTOME
        self.elegans_graph = Connectome_Reader(path_connectome)
        self.gg = self.elegans_graph.read(1, 0, 0)
        self.matrix = np.zeros((self.gg.vcount(), self.gg.vcount()))
        
        # 3. DECODER: MLP back to Time Series shape
        self.fc1 = nn.Linear(self.patch_pattern, 128)
        self.fc2 = nn.Linear(128, 256)
        self.fc_out = nn.Linear(256, seq_length * input_features) # Rebuild the whole sequence
        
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
        while num_heads > 1 and (D % num_heads != 0):
            num_heads -= 1
            
        self.multihead_attn = nn.MultiheadAttention(embed_dim=D, num_heads=max(1, num_heads), batch_first=True)
        self.attn_layer_norm = nn.LayerNorm(D)

    def _execute_latent_graph(self, x_node):
        self.unique_name = 0 
        N = self.gg.vcount() + 1
        sensors, interneurons, motors = [None] * N, [None] * N, [None] * N

        roles = self.gg.vs()['role']
        for i, role in enumerate(roles):
            if role in ['S', 0]:
                sensors[i] = x_node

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

    def forward(self, x_seq):
        # 1. ENCODER (Read Time Series)
        lstm_out, _ = self.lstm_enc(x_seq)
        xp = lstm_out[:, -1, :] # Grab the final time step's memory
        
        xp = self.fc0(xp)
        xp = F.relu(xp)
        xp = self.ln_s_init(xp)
        
        # NaN-Armor
        xp = torch.tanh(xp)

        # 2. CONNECTOME
        xe = self._execute_latent_graph(xp)
        if isinstance(xe, torch.Tensor) and xe.dim() == 3:
            xe = xe.squeeze(1)

        xe = torch.nan_to_num(xe, nan=0.0, posinf=10.0, neginf=-10.0)

        # FLUX ALIGNMENT
        flux_x = self.ln_x(xp)
        flux_e = self.ln_e(xe)
        encoded = flux_e * flux_x
        encoded = self.flux_norm(encoded)

        # 3. DECODER
        encoded = F.relu(self.fc1(encoded))
        encoded = F.relu(self.fc2(encoded))
        
        # Output and Reshape back to [Batch, Time, Features]
        out = self.fc_out(encoded)
        out = out.view(out.size(0), self.seq_length, self.input_features)
        
        return out