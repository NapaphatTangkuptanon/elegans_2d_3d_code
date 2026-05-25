import torch
import torch.nn as nn
import torch.nn.functional as F

def apply_activation(x, act_fun):
    if act_fun == "relu": return F.relu(x)
    elif act_fun == "tanh": return torch.tanh(x)
    elif act_fun == "sigmoid": return torch.sigmoid(x)
    return x

def s_to_i_and_m_reservoir(gg, sensors, motors, interneurons, patch_pattern, act_fun, use_bias, net_tensor_track, t_n, synapses, mode="build", verbose=False, **kwargs):
    for edge in gg.es:
        src, tgt = edge.source, edge.target
        if gg.vs[src]['role'] in ['S', 0] and gg.vs[tgt]['role'] in ['NA', 1, 'M', 2]:
            name = t_n("S_to_IM", "res", src, tgt)
            if mode == "build":
                synapses[name] = nn.Linear(patch_pattern, patch_pattern, bias=use_bias)
                synapses[name].weight.requires_grad = False
                if use_bias: synapses[name].bias.requires_grad = False
                net_tensor_track(src, tgt, "E")
            elif mode == "forward" and sensors[src] is not None:
                out = apply_activation(synapses[name](sensors[src]), act_fun)
                if gg.vs[tgt]['role'] in ['NA', 1]:
                    interneurons[tgt] = out if interneurons[tgt] is None else interneurons[tgt] * out
                else:
                    motors[tgt] = out if motors[tgt] is None else motors[tgt] * out

def na_to_s_and_m_reservoir(gg, sensors, motors, interneurons, patch_pattern, act_fun, use_bias, net_tensor_track, t_n, synapses, mode="build", verbose=False, **kwargs):
    for edge in gg.es:
        src, tgt = edge.source, edge.target
        if gg.vs[src]['role'] in ['NA', 1] and gg.vs[tgt]['role'] in ['S', 0, 'M', 2]:
            name = t_n("NA_to_SM", "res", src, tgt)
            if mode == "build":
                synapses[name] = nn.Linear(patch_pattern, patch_pattern, bias=use_bias)
                synapses[name].weight.requires_grad = False
                if use_bias: synapses[name].bias.requires_grad = False
                net_tensor_track(src, tgt, "E")
            elif mode == "forward" and interneurons[src] is not None:
                out = apply_activation(synapses[name](interneurons[src]), act_fun)
                if gg.vs[tgt]['role'] in ['S', 0]:
                    sensors[tgt] = out if sensors[tgt] is None else sensors[tgt] * out
                else:
                    motors[tgt] = out if motors[tgt] is None else motors[tgt] * out

def m_to_s_and_na_reservoir(gg, sensors, motors, interneurons, patch_pattern, act_fun, use_bias, net_tensor_track, t_n, synapses, mode="build", verbose=False, **kwargs):
    for edge in gg.es:
        src, tgt = edge.source, edge.target
        if gg.vs[src]['role'] in ['M', 2] and gg.vs[tgt]['role'] in ['S', 0, 'NA', 1]:
            name = t_n("M_to_SNA", "res", src, tgt)
            if mode == "build":
                synapses[name] = nn.Linear(patch_pattern, patch_pattern, bias=use_bias)
                synapses[name].weight.requires_grad = False
                if use_bias: synapses[name].bias.requires_grad = False
                net_tensor_track(src, tgt, "E")
            elif mode == "forward" and motors[src] is not None:
                out = apply_activation(synapses[name](motors[src]), act_fun)
                if gg.vs[tgt]['role'] in ['S', 0]:
                    sensors[tgt] = out if sensors[tgt] is None else sensors[tgt] * out
                else:
                    interneurons[tgt] = out if interneurons[tgt] is None else interneurons[tgt] * out