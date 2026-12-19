# Validation performed

- Syntax compilation of all bundled Python files.
- AST equality: RWNet/TDNet and atom/SMILES feature functions match upstream commit.
- Byte equality: bundled TRAC-DTA standalone matches the previously delivered fixed-seed version.
- Synthetic feature audit with PPI sequence dictionary deliberately out of node order.
- Real CPU LightDTA teacher optimization, train-only teacher prediction cache, student KD optimization and test export for seeds 1, 42, 222; one epoch per stage.
- Completed LightDTA seed restart skips training; missing target mapping fails explicitly.
- Real CPU TRAC-DTA Stage1/Stage2 and test export for all three seeds, with reduced hidden/PLM widths, one epoch per stage, compile off. Those overrides are confined to the test harness, not the delivered model.
- Final comparison rejects altered test pair indices; checks exact entity IDs, original KIBA labels and common metric definitions.
- Job-plan order and stop-on-failure checked with mocked long GPU jobs.

No real KIBA performance is claimed. Large official feature files, real PLM embeddings, CUDA execution, GPU memory use and full-length training remain to be verified on the user's server.
