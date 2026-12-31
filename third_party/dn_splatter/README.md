Copied from https://github.com/maturk/dn-splatter (Apache-2.0, see LICENSE), commit 4fa5410a49906ae08034cbea78c2cbf953d89f35:
`dn_splatter/scripts/dsine/{dsine,submodules,rotations,dsine_predictor}.py` (DSINE normal predictor, Bae & Davison 2024).
Changes: import paths, and `dsine.py` builds the encoder with `pretrained=False` (the strict DSINE state dict overwrites it),
which skips an ImageNet download. Used by `scripts/dn_priors.py` for the monocular normal priors of the DN-Splatter baseline.
