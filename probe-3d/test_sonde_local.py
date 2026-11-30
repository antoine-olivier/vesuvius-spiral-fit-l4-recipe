"""Local tests of sonde_tpu_3d.py (CPU, no dependency beyond jax/numpy if already present).

Run from the repository root:
  python probe-3d/test_sonde_local.py

Final output: `TESTS n/N passed (k skipped)`. If jax is missing locally, the tests that launch the probe
check the error path (RESULT with "error", exit code 0) and the compute tests are skipped and counted as such.
"""
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SONDE = os.path.join(HERE, "sonde_tpu_3d.py")
HAS_JAX = importlib.util.find_spec("jax") is not None

spec = importlib.util.spec_from_file_location("sonde_tpu_3d", SONDE)
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

_CACHE = {}


def run_sonde(*args, timeout=110):
    key = args
    if key not in _CACHE:
        t0 = time.perf_counter()
        p = subprocess.run([sys.executable, "-X", "utf8", SONDE, *args],
                           capture_output=True, text=True, timeout=timeout)
        lines = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
        res = json.loads(lines[-1][len("RESULT "):]) if lines else None
        _CACHE[key] = (p.returncode, len(lines), res, p.stdout, p.stderr, time.perf_counter() - t0)
    return _CACHE[key]


class TestLogiquePure(unittest.TestCase):
    def test_params_unet_dans_20_30M(self):
        n = S.param_count(S.unet_shapes(S.make_cfg("A", False)))
        self.assertTrue(20e6 <= n <= 30e6, n)

    def test_params_vit_proche_86M(self):
        n = S.param_count(S.vit_shapes(S.make_cfg("B", False)))
        self.assertTrue(80e6 <= n <= 92e6, n)
        self.assertLess(abs(n - 86e6), 2e6, n)

    def test_vit_tokens_128_patch8(self):
        self.assertEqual((128 // 8) ** 3, 4096)

    def test_throughput_arithmetique(self):
        sps, vps = S.throughput(30, 6.0, 2, 128)
        self.assertAlmostEqual(sps, 5.0)
        self.assertAlmostEqual(vps, 5.0 * 2 * 128 ** 3)

    def test_sanitize_nan_inf(self):
        out = S.sanitize({"a": float("nan"), "b": [float("inf"), 1.5], "c": {"d": -float("inf")}})
        self.assertEqual(out, {"a": None, "b": [None, 1.5], "c": {"d": None}})
        json.dumps(out, allow_nan=False)

    def test_classification_oom(self):
        self.assertTrue(S.is_oom("RESOURCE_EXHAUSTED: Out of memory while trying to allocate 9.0GiB"))
        self.assertTrue(S.is_oom("jaxlib.xla_extension.XlaRuntimeError: Failed to allocate request"))
        self.assertFalse(S.is_oom("ValueError: shapes mismatch"))

    def test_simulate_parse_et_noms(self):
        self.assertEqual(S.parse_simulate("A192"), ("A192", False))
        self.assertEqual(S.parse_simulate("A192:noremat"), ("A192", True))
        self.assertEqual(S.parse_simulate(""), (None, False))
        self.assertEqual(S.parse_config_name("B128-bfloat16"), ("B", "128", "bfloat16"))
        with self.assertRaises(ValueError):
            S.parse_config_name("C128-float32")

    def test_configs_par_defaut(self):
        self.assertEqual(len(S.DEFAULT_CONFIGS), 6)
        self.assertEqual(len(set(S.DEFAULT_CONFIGS)), 6)
        for n in S.DEFAULT_CONFIGS:
            S.parse_config_name(n)

    def test_arg_invalide_code_2(self):
        p = subprocess.run([sys.executable, "-X", "utf8", SONDE, "--configs", "Z1-x"],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 2)


class TestSondeBoutEnBout(unittest.TestCase):
    def test_tiny_code0_une_ligne_result(self):
        code, nres, res, out, err, dur = run_sonde("--tiny")
        self.assertEqual(code, 0, err[-500:])
        self.assertEqual(nres, 1)
        self.assertLess(dur, 120)
        if not HAS_JAX:
            self.assertIn("error", res)
            return
        self.assertEqual(len(res["configs"]), 6)
        self.assertEqual({c["status"] for c in res["configs"]}, {"ok"}, res["configs"])
        for k in ("jax_version", "devices", "platform"):
            self.assertIn(k, res)

    @unittest.skipUnless(HAS_JAX, "jax absent locally")
    def test_mesures_presentes_et_coherentes(self):
        _, _, res, *_ = run_sonde("--tiny")
        for c in res["configs"]:
            self.assertGreater(c["compile_sec"], 0)
            self.assertGreater(c["steps_per_sec"], 0)
            self.assertGreaterEqual(c["steps_measured"], 3)
            b, s = c["batch"], c["size_actual"]
            self.assertAlmostEqual(c["voxels_per_sec"] / (c["steps_per_sec"] * b * s ** 3), 1.0, places=2)
            self.assertTrue(c["loss_finite"])
            self.assertTrue(c["param_count_formula_ok"])
            self.assertIn("peak_gib", c)

    @unittest.skipUnless(HAS_JAX, "jax absent locally")
    def test_dtypes_reels_poids_et_activations(self):
        _, _, res, *_ = run_sonde("--tiny")
        for c in res["configs"]:
            want = c["dtype_requested"]
            self.assertEqual(c["param_dtype"], [want], c["name"])
            self.assertEqual(c["activation_dtype"], want, c["name"])
            self.assertEqual(c["input_dtype"], want, c["name"])
            self.assertEqual(c["opt_state_dtype"], "float32")

    @unittest.skipUnless(HAS_JAX, "jax absent locally")
    def test_echec_oom_note_et_run_continue(self):
        code, nres, res, *_ = run_sonde("--tiny", "--configs", "A128-bfloat16,B128-bfloat16",
                                        "--simulate-fail", "A128")
        self.assertEqual((code, nres), (0, 1))
        a, b = res["configs"]
        self.assertEqual(a["status"], "failed")
        self.assertTrue(a["oom"])
        self.assertEqual(len(a["attempts"]), 2)  # without remat, then with remat
        self.assertEqual(b["status"], "ok")

    @unittest.skipUnless(HAS_JAX, "jax absent locally")
    def test_reprise_avec_remat_si_oom_sans_remat(self):
        _, _, res, *_ = run_sonde("--tiny", "--configs", "A128-float32", "--simulate-fail", "A128:noremat")
        c = res["configs"][0]
        self.assertEqual(c["status"], "ok")
        self.assertTrue(c["remat_used"])
        self.assertEqual(len(c["attempts"]), 2)

    @unittest.skipUnless(HAS_JAX, "jax absent locally: the import fails before the hard stop")
    def test_arret_dur_imprime_result_partiel(self):
        t0 = time.perf_counter()
        code, nres, res, out, *_ = run_sonde("--tiny", "--hard-sec", "0.5")
        self.assertEqual(code, 0)
        self.assertEqual(nres, 1)
        self.assertTrue(res["hard_limit_hit"])
        self.assertIn("WATCHDOG", out)
        self.assertLess(time.perf_counter() - t0, 100)

    @unittest.skipUnless(HAS_JAX, "jax absent locally")
    def test_cpu_refuse_en_run_complet(self):
        # without --tiny, on CPU: must stop before any computation (protects compute units)
        code, nres, res, *_ = run_sonde("--expect", "tpu", "--hard-sec", "60")
        self.assertEqual((code, nres), (0, 1))
        self.assertIn("error", res)
        self.assertEqual(res["configs"], [])


def main():
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    r = unittest.TextTestRunner(verbosity=2).run(suite)
    total = r.testsRun
    skipped = len(r.skipped)
    bad = len(r.failures) + len(r.errors)
    passed = total - bad - skipped
    mode = "jax present" if HAS_JAX else "jax ABSENT: error path + pure logic only"
    print(f"TESTS {passed}/{total} passed ({skipped} skipped, {bad} failed) [{mode}]")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
