"""Per-experiment CLI defaults and behavioural quirks.

The nine original scripts had drifted apart. To keep every experiment reproducible, the
differences that can change results are recorded here, in one place, instead of being buried
in copy-pasted code. Anything not listed is identical across scripts.
"""

_COMMON = dict(poly=8192, middle_prime=40, outer=60, seed=42, num_rounds=60, device="gpu",
               exp_name="round20_experiments", embs_path="../embs.json")

# (he, float_16) defaults of each original script, plus the few exp_name overrides.
DEFAULTS = {
    ("fedper", "femnist"):      dict(_COMMON, he=True,  float_16=False),
    ("fedper", "celebA"):       dict(_COMMON, he=True,  float_16=True),
    ("fedper", "sentiment"):    dict(_COMMON, he=True,  float_16=False),
    ("ditto", "femnist"):       dict(_COMMON, he=True,  float_16=True),
    ("ditto", "celebA"):        dict(_COMMON, he=False, float_16=True),
    ("ditto", "sentiment"):     dict(_COMMON, he=True,  float_16=False),
    ("fine_tuning", "femnist"): dict(_COMMON, he=True,  float_16=False),
    ("fine_tuning", "celebA"):  dict(_COMMON, he=True,  float_16=False, exp_name="round60_experiments"),
    ("fine_tuning", "sentiment"): dict(_COMMON, he=True, float_16=False),
}

# Behaviour that differs between the original scripts (kept as-is for reproducibility).
QUIRKS = {
    # fine-tuning/FEMNIST re-seeds inside clients/strategy and does not set the cudnn flags.
    ("fine_tuning", "femnist"): dict(reseed_client_init=True, reseed_strategy=True, cudnn_deterministic=False),
    # fine-tuning/Sentiment re-seeds when the HE strategy is built and on every aggregation.
    ("fine_tuning", "sentiment"): dict(reseed_strategy=True),
    # FedPer/Sentiment seeds the server model with a hard-coded 42 instead of --seed.
    ("fedper", "sentiment"): dict(server_seed=42),
    # Ditto/Sentiment: 90/10 client split (the others use 80/20) and results outside <exp_name>/.
    ("ditto", "sentiment"): dict(test_size=0.1, exp_name_in_path=False),
    # Ditto and FedPer on CelebA re-seed numpy/random every time a client builds its loaders.
    ("ditto", "celebA"): dict(reseed_loader_rng=True),
    ("fedper", "celebA"): dict(reseed_loader_rng=True),
}
