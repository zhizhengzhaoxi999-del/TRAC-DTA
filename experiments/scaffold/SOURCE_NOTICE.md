LightDTA upstream: https://github.com/Huang-zilin/LightDTA-final
Commit: 1f2503d65fcc1c618f8f02bd427594c6fbb76963
Paper DOI: https://doi.org/10.1007/s11030-025-11451-9

lightdta_official.py: models/Model.py with attribution header only.
lightdta_graph.py: atom_features, one_of_k_encoding, one_of_k_encoding_unk,
smile_to_graph from create_data.py; function bodies unmodified.
The training harness adapts dataset loading, validation selection and per-split
teacher retraining for controlled KIBA scaffold evaluation. No upstream
supervised checkpoints are included.

TRAC-DTA source: user-provided trac_dta_v31_tcmf_tapc_rm2 (1)(7).py, adapted
previously for KIBA scaffold splitting and corrected rm2. This package preserves
that standalone model/training implementation unchanged.
