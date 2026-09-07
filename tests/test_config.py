"""Every shipped config must actually build the thing it configures.

These are cheap and they catch a specific, recurring failure: a field is renamed
in the code, the YAML keeps the old name, and the mismatch is not discovered
until a queued GPU job dies on it minutes after being scheduled.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from engine.diagnostics import CollapseThresholds
from engine.pretrain import build_model, build_schedules
from main import CONFIG_ROOT, load_config
from models.masking import MASK_GENERATORS

CONFIGS = sorted(CONFIG_ROOT.rglob("*.yaml"))


class TestShippedConfigs(unittest.TestCase):
    def test_configs_exist(self):
        self.assertGreater(len(CONFIGS), 0, "no configs found")

    def test_every_config_loads_and_resolves_its_base_chain(self):
        for path in CONFIGS:
            with self.subTest(config=path.name):
                config = load_config(path)
                for key in ("model", "data", "mask", "train"):
                    self.assertIn(key, config)

    def test_diagnostics_thresholds_match_the_dataclass(self):
        """The failure this file exists for."""
        for path in CONFIGS:
            thresholds = load_config(path).get("diagnostics", {}).get("thresholds", {})
            with self.subTest(config=path.name):
                CollapseThresholds(**thresholds)

    def test_mask_source_names_are_registered(self):
        for path in CONFIGS:
            source = load_config(path)["mask"]["source"]
            with self.subTest(config=path.name):
                self.assertIn(source, MASK_GENERATORS)

    def test_schedules_build_from_every_config(self):
        for path in CONFIGS:
            with self.subTest(config=path.name):
                ratio, fraction = build_schedules(load_config(path))
                self.assertGreaterEqual(ratio.at(0), 0.0)
                self.assertLessEqual(fraction.at(0), 1.0)

    def test_smoke_config_builds_a_model_for_every_registered_source(self):
        """Constructing each source through the real config path, which is where
        a constructor-argument mismatch would surface."""
        config = load_config("smoke.yaml")
        ratio, fraction = build_schedules(config)
        for name in sorted(MASK_GENERATORS):
            config["mask"]["source"] = name
            config["mask"]["kwargs"] = dict(config["mask"].get("kwargs", {}))
            if name in ("permuted", "inverted"):
                config["mask"]["kwargs"]["wrapped"] = "mlp"
            with self.subTest(source=name):
                model = build_model(config, ratio, fraction)
                self.assertEqual(model.mask_source, name)


if __name__ == "__main__":
    unittest.main()
