def s_to_s(gg, sensors, motors, net_tensor_track, mode="build", verbose=False, **kwargs):
    for edge in gg.es:
        src, tgt = edge.source, edge.target
        if gg.vs[src]['role'] in ['S', 0] and gg.vs[tgt]['role'] in ['S', 0]:
            if mode == "build":
                net_tensor_track(src, tgt, "E")
            elif mode == "forward" and sensors[src] is not None:
                sensors[tgt] = sensors[src] if sensors[tgt] is None else sensors[tgt] * sensors[src]

def na_to_na(gg, interneurons, net_tensor_track, mode="build", verbose=False, **kwargs):
    for edge in gg.es:
        src, tgt = edge.source, edge.target
        if gg.vs[src]['role'] in ['NA', 1] and gg.vs[tgt]['role'] in ['NA', 1]:
            if mode == "build":
                net_tensor_track(src, tgt, "E")
            elif mode == "forward" and interneurons[src] is not None:
                interneurons[tgt] = interneurons[src] if interneurons[tgt] is None else interneurons[tgt] * interneurons[src]

def m_to_m(gg, motors, sensors, net_tensor_track, mode="build", verbose=False, **kwargs):
    for edge in gg.es:
        src, tgt = edge.source, edge.target
        if gg.vs[src]['role'] in ['M', 2] and gg.vs[tgt]['role'] in ['M', 2]:
            if mode == "build":
                net_tensor_track(src, tgt, "E")
            elif mode == "forward" and motors[src] is not None:
                motors[tgt] = motors[src] if motors[tgt] is None else motors[tgt] * motors[src]