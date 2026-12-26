Keep sticky contact matches whose margin-adjusted gap opens by no more than
`contact_matching_pos_threshold`, so resting contacts that jitter open by microns keep their friction
anchors. Lowering this threshold also shrinks the matching radius and the allowed witness drift,
so contacts can lose their friction history sooner.
