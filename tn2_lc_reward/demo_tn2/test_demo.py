import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from app import HERE, default_run_dir, make_server, validate_request
import engine
from engine import attach_adapters, messages_for, verify_artifacts


class EvidenceTests(unittest.TestCase):
    def test_all_pairs_and_aggregate_match_report(self):
        data = json.loads((HERE / "saved_examples.json").read_text(encoding="utf-8"))
        examples = data["examples"]
        self.assertEqual(len(examples), 60)
        self.assertEqual(len({row["group_id"] for row in examples}), 30)
        self.assertEqual(len({row["row_id"] for row in examples}), 60)
        for arm, count in [("without_lc", 13), ("with_lc", 15)]:
            self.assertEqual(sum(row[arm]["correct"] for row in examples), count)
            for metric, field in [("lc_word_score_pct", "lc_score"), ("format_pct", "format_ok")]:
                actual = sum(row[arm][field] for row in examples) * 100 / 60
                self.assertAlmostEqual(actual, data["metrics"][arm][metric])
        for row in examples:
            self.assertEqual(row["without_lc"]["row_id"], row["with_lc"]["row_id"])
            self.assertEqual(row["without_lc"]["seed"], row["with_lc"]["seed"])
        edge = next(row for row in examples if row["row_id"] == "mgsm_050_zh")
        self.assertEqual(edge["without_lc"]["lc_score"], 0)
        self.assertEqual(edge["with_lc"]["lc_score"], 1)
        self.assertFalse(edge["without_lc"]["correct"])
        self.assertFalse(edge["with_lc"]["correct"])

    def test_original_scorer_and_local_checkpoint_hashes(self):
        data = json.loads((HERE / "saved_examples.json").read_text(encoding="utf-8"))
        self.assertEqual(hashlib.sha256((HERE / "lc_reward_utils.py").read_bytes()).hexdigest(), data["reward_sha256"])
        self.assertEqual(default_run_dir(), HERE / "artifacts" / "tn2")
        self.assertEqual(verify_artifacts(default_run_dir())["rl_steps"], 600)

    @unittest.skipUnless(importlib.util.find_spec("jieba") and importlib.util.find_spec("langdetect"), "Optional scorer libraries not installed")
    def test_rescore_all_120_original_outputs(self):
        from lc_reward_utils import response_features
        examples = json.loads((HERE / "saved_examples.json").read_text(encoding="utf-8"))["examples"]
        for row in examples:
            for arm in ("without_lc", "with_lc"):
                expected = row[arm]
                actual = response_features(expected["output"], row["answer_number"], row["target_lang"], independent=True, context=row["question"])
                for field in ("correct", "prediction", "format_ok", "lc_score", "prose_present", "detected_language"):
                    self.assertEqual(actual[field], expected[field], (row["row_id"], arm, field))

    def test_prompt_has_no_gold_answer_or_extra_system_prompt(self):
        messages = messages_for("How many apples remain?", "en")
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["role"], "user")
        self.assertTrue(messages[0]["content"].startswith("How many apples remain?\n\n"))
        self.assertNotIn("answer_number", messages[0]["content"])
        self.assertNotIn("\u0110\u00e1p \u00e1n chu\u1ea9n", messages[0]["content"])

    def test_sft_is_merged_before_loading_either_rl_adapter(self):
        events = []
        common = object()
        class Wrapper:
            def merge_and_unload(self, safe_merge):
                self_test.assertTrue(safe_merge)
                events.append("merge")
                return common
            def load_adapter(self, path, **kwargs):
                events.append(("load", kwargs["adapter_name"]))
        class FakePeft:
            @staticmethod
            def from_pretrained(base, path, **kwargs):
                events.append(("from", Path(path).name, kwargs.get("adapter_name")))
                if "adapter_name" in kwargs:
                    self_test.assertIs(base, common)
                return Wrapper()
        self_test = self
        attach_adapters(object(), FakePeft, Path("run"))
        self.assertEqual(events, [("from", "common_cold_adapter", None), "merge", ("from", "adapter", "without_lc"), ("load", "with_lc")])

    def test_bad_or_unbounded_requests(self):
        valid = {"question": "2+2?", "language": "en"}
        self.assertIsNone(validate_request(valid)[2])
        for change in [{"language": "vi"}, {"question": ""}, {"seed": -1}, {"seed": True}, {"max_new_tokens": 999999}, {"answer": []}]:
            with self.assertRaises(ValueError):
                validate_request({**valid, **change})

    def test_lfs_pointer_is_not_treated_as_model_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "models" / "base"
            model.mkdir(parents=True)
            (model / "config.json").write_text("{}", encoding="utf-8")
            (model / "model.safetensors").write_text("version https://git-lfs.github.com/spec/v1\noid sha256:example\nsize 988097824\n", encoding="utf-8")
            with patch.object(engine, "HERE", root):
                with self.assertRaisesRegex(ValueError, "Git LFS"):
                    engine.bundled_base_model()

    def test_copied_repository_works_without_original_parent_folders(self):
        # Simulate a fresh checkout without .venv, the original project, or large LFS weights.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "standalone"
            root.mkdir()
            for name in ("app.py", "engine.py", "lc_reward_utils.py", "check_bundle.py", "bundle_manifest.json", "saved_examples.json"):
                shutil.copyfile(HERE / name, root / name)
            shutil.copytree(HERE / "artifacts", root / "artifacts")
            script = "from app import default_run_dir,make_server; from engine import verify_artifacts; assert verify_artifacts(default_run_dir())['rl_steps']==600; s=make_server(port=0); s.server_close(); print('standalone OK')"
            result = subprocess.run([sys.executable, "-c", script], cwd=root, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("standalone OK", result.stdout)
            result = subprocess.run([sys.executable, "check_bundle.py", "--skip-base"], cwd=root, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = make_server(port=0)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=3)

    def test_page_and_replay_are_available_without_ml_dependencies(self):
        with urlopen(self.url) as response:
            self.assertIn("TN2".encode(), response.read())
        with urlopen(self.url + "/api/info") as response:
            info = json.load(response)
            self.assertFalse(info["live_enabled"])
            self.assertEqual(len(info["examples"]), 60)
        with urlopen(self.url + "/api/replay?id=mgsm_050_zh") as response:
            data = json.load(response)
            self.assertEqual(data["mode"], "replay")
            self.assertEqual(data["without_lc"]["lc_score"], 0)

    def test_unknown_example_and_live_disabled(self):
        with self.assertRaises(HTTPError) as caught:
            urlopen(self.url + "/api/replay?id=missing")
        self.assertEqual(caught.exception.code, 404)
        caught.exception.close()
        request = Request(self.url + "/api/generate", data=b"{}", headers={"Content-Type": "application/json"})
        with self.assertRaises(HTTPError) as caught:
            urlopen(request)
        self.assertEqual(caught.exception.code, 409)
        caught.exception.close()


if __name__ == "__main__":
    unittest.main()
