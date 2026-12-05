"""End-to-end tests that need NO MongoDB / S3 / network (both are faked in memory).

Run from the project root:   python -m unittest discover -s tests -t . -v
"""
import os
import pickle
import random
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import pandas as pd

from src.components.data_ingestion import DataIngestion
from src.components.data_validation import DataValidation
from src.entity.artifact_entity import DataIngestionArtifact
from src.entity.config_entity import (DataIngestionConfig, DataValidationConfig,
                                      TrainingPipelineConfig)
from src.cloud_storage.local_storage import LocalStorageService
from src.exception import SpamhamException
from src.ml.metric import calculate_metric
from src.ml.text_preprocessing import clean_text
from src.pipeline.prediction_pipeline import PredictionPipeline
from src.pipeline.train_pipeline import TrainPipeline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_dataset(n: int = 1600, seed: int = 0) -> pd.DataFrame:
    rnd = random.Random(seed)
    spam = ["WINNER!! Claim your free prize of £{a} now, call {b} or visit http://win{a}.example.com",
            "URGENT: your account is suspended, verify now at www.bank{a}.example.org and win ${b}",
            "Congratulations! You have been selected for a FREE cash reward {a}. Text STOP to {b}",
            "Buy cheap pills online no prescription limited offer {a} click http://pills{b}.example.net"]
    ham = ["are we still meeting for lunch at {a} tomorrow, text me when you leave",
           "can you send me the project report before {a} pm, thanks {b}",
           "the meeting notes are attached, see you in the office on monday at {a}",
           "I will call you later about dinner, did you get the keys from {b}"]
    rows = []
    for i in range(n):
        is_spam = rnd.random() < 0.25
        t = rnd.choice(spam if is_spam else ham).format(a=rnd.randint(1, 9999), b=rnd.randint(10000, 99999))
        rows.append((f"{t} #{i}", "spam" if is_spam else "ham"))
    return pd.DataFrame(rows, columns=["Message", "Label"])


class FakeS3:
    store, fail, fail_upload, fail_check = {}, False, False, False

    def s3_key_path_available(self, bucket_name, s3_key):
        if FakeS3.fail or FakeS3.fail_check:
            raise RuntimeError("AccessDenied (simulated)")
        return (bucket_name, s3_key) in FakeS3.store

    def load_model(self, model_name, bucket_name, model_dir=None):
        return pickle.loads(FakeS3.store[(bucket_name, model_name)])

    def upload_file(self, from_filename, to_filename, bucket_name, remove=True):
        if FakeS3.fail or FakeS3.fail_upload:
            raise RuntimeError("AccessDenied on upload (simulated)")
        with open(from_filename, "rb") as fh:
            FakeS3.store[(bucket_name, to_filename)] = fh.read()


class FakeSpamhamData:
    frame = None

    def export_collection_as_dataframe(self, collection_name, database_name=None):
        return FakeSpamhamData.frame.copy()


class PipelineTests(unittest.TestCase):
    def setUp(self):
        FakeS3.store, FakeS3.fail, FakeS3.fail_upload, FakeS3.fail_check = {}, False, False, False
        FakeSpamhamData.frame = make_dataset()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = mock.patch.dict(os.environ, {"STORAGE_BACKEND": "s3"})  # S3-only behaviour
        env.start()
        self.addCleanup(env.stop)
        for target, fake in (("src.ml.model.s3_estimator.SimpleStorageService", FakeS3),
                             ("src.components.data_ingestion.SpamhamData", FakeSpamhamData)):
            patcher = mock.patch(target, fake)
            patcher.start()
            self.addCleanup(patcher.stop)
        PredictionPipeline.refresh()
        self.addCleanup(PredictionPipeline.refresh)

    def run_training(self):
        return TrainPipeline(TrainingPipelineConfig(artifact_root=self.tmp.name)).run_pipeline()

    # ------------------------------------------------------------ unit-ish
    def test_clean_text_normalises_urls_numbers_money(self):
        out = clean_text("WIN £500 now!! call 07123456789 or http://x.co/a <b>hi</b> me@x.com 42")
        for token in ("currencytoken", "longnumtoken", "urltoken", "emailtoken", "numtoken"):
            self.assertIn(token, out)
        self.assertNotIn("http", out)
        self.assertEqual(clean_text(None), "")

    def test_metrics_expose_what_accuracy_hides(self):
        class AlwaysHam:
            def predict(self, x):
                return [0] * len(x)

        y = [0] * 8 + [1] * 2  # 80% ham
        m = calculate_metric(AlwaysHam(), ["x"] * 10, y)
        self.assertAlmostEqual(m.accuracy, 0.8)
        self.assertAlmostEqual(m.micro_f1_score, m.accuracy)   # micro-F1 == accuracy (single-label)
        self.assertEqual(m.f1_score, 0.0)                      # spam F1: the model finds no spam
        self.assertAlmostEqual(m.macro_f1_score, (2 * 0.8 / 1.8) / 2, places=4)  # ~0.44, not 0.8
        self.assertEqual(m.confusion_matrix, {"tn": 8, "fp": 0, "fn": 2, "tp": 0})

    def test_split_is_deterministic_and_disjoint(self):
        cfg = DataIngestionConfig(TrainingPipelineConfig(artifact_root=self.tmp.name))
        df = DataIngestion.clean_dataframe(make_dataset())
        a_train, a_test = DataIngestion(cfg).split_data_as_train_test(df)
        b_train, b_test = DataIngestion(cfg).split_data_as_train_test(df.sample(frac=1, random_state=1))
        self.assertEqual(set(a_test.Message), set(b_test.Message))  # same rows regardless of order
        self.assertFalse(set(a_train.Message) & set(a_test.Message))
        self.assertAlmostEqual(len(a_test) / len(df), 0.2, delta=0.04)

    def test_validation_detects_train_test_overlap(self):
        cfg = TrainingPipelineConfig(artifact_root=self.tmp.name)
        df = DataIngestion.clean_dataframe(make_dataset(900))
        train, test = df.iloc[:700], df.iloc[650:]  # 50 shared rows
        ing = DataIngestionConfig(cfg)
        os.makedirs(ing.ingested_data_dir, exist_ok=True)
        train.to_csv(ing.training_file_path, index=False)
        test.to_csv(ing.testing_file_path, index=False)
        result = DataValidation(DataIngestionArtifact(ing.training_file_path, ing.testing_file_path),
                                DataValidationConfig(cfg)).initiate_data_validation()
        self.assertFalse(result.validation_status)
        self.assertIn("no_train_test_overlap", result.message)

    # ------------------------------------------------------------- end to end
    def test_first_run_pushes_and_api_predicts(self):
        summary = self.run_training()
        self.assertTrue(summary["accepted"] and summary["pushed"])
        self.assertGreater(summary["test_f1"], 0.9)
        self.assertEqual(len(FakeS3.store), 1)
        for key in ("test_macro_f1", "test_micro_f1", "test_accuracy", "cv_macro_f1"):
            self.assertGreater(summary[key], 0.9, key)
        self.assertAlmostEqual(summary["test_micro_f1"], summary["test_accuracy"])
        self.assertEqual(set(summary["test_confusion_matrix"]), {"tn", "fp", "fn", "tp"})
        import json
        report = json.load(open(os.path.join(summary["artifact_dir"], "model_trainer", "training_report.json")))
        self.assertEqual({m["model"] for m in report["model_comparison"]},
                         {"MultinomialNB", "GaussianNB", "LinearSVC", "LogisticRegression"})

        pred = PredictionPipeline().run_pipeline(
            ["WINNER!! Claim your free prize of £5000 now, call 98765 or visit http://win1.example.com",
             "are we still meeting for lunch at 5 tomorrow, text me when you leave"])
        self.assertEqual(list(pred), [1, 0])

    def test_second_run_without_improvement_keeps_production_model(self):
        first = self.run_training()
        before = dict(FakeS3.store)
        second = self.run_training()
        self.assertTrue(first["pushed"])
        self.assertFalse(second["accepted"])
        self.assertFalse(second["pushed"])
        self.assertEqual(before, FakeS3.store)

    def test_s3_error_is_not_treated_as_missing_model(self):
        FakeS3.fail = True
        with self.assertRaises(SpamhamException):
            self.run_training()
        self.assertEqual(FakeS3.store, {})  # nothing was pushed

    def test_missing_columns_stop_the_pipeline(self):
        FakeSpamhamData.frame = make_dataset().rename(columns={"Label": "Tag"})
        with self.assertRaises(SpamhamException):
            self.run_training()

    def test_pickled_model_loads_in_a_fresh_interpreter(self):
        self.run_training()
        blob_path = os.path.join(self.tmp.name, "model.pkl")
        with open(blob_path, "wb") as fh:
            fh.write(next(iter(FakeS3.store.values())))
        code = ("import pickle,sys; m=pickle.load(open(sys.argv[1],'rb')); "
                "print([int(v) for v in m.predict(['WINNER!! free prize £5000 call 98765 http://x.co'])])")
        out = subprocess.run([sys.executable, "-c", code, blob_path], cwd=ROOT, capture_output=True,
                             text=True, env={**os.environ, "PYTHONPATH": ROOT})
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "[1]")


class LocalBackendTests(unittest.TestCase):
    """STORAGE_BACKEND=local: the model lives in a folder; no AWS involved."""

    def setUp(self):
        FakeSpamhamData.frame = make_dataset()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.model_dir = os.path.join(self.tmp.name, "model_store")
        env = mock.patch.dict(os.environ, {"STORAGE_BACKEND": "local", "LOCAL_MODEL_DIR": self.model_dir})
        env.start()
        self.addCleanup(env.stop)
        data = mock.patch("src.components.data_ingestion.SpamhamData", FakeSpamhamData)
        data.start()
        self.addCleanup(data.stop)
        PredictionPipeline.refresh()
        self.addCleanup(PredictionPipeline.refresh)

    def run_training(self):
        return TrainPipeline(TrainingPipelineConfig(artifact_root=self.tmp.name)).run_pipeline()

    def test_model_is_saved_to_folder_and_served(self):
        first = self.run_training()
        self.assertTrue(first["pushed"])
        self.assertTrue(os.path.isfile(os.path.join(self.model_dir, "spamham_model_v2.pkl")))
        self.assertEqual([f for f in os.listdir(self.model_dir) if f.endswith(".tmp")], [])  # no leftovers
        pred = PredictionPipeline().run_pipeline(
            ["WINNER!! Claim your free prize of \u00a35000 now, call 98765 or visit http://win1.example.com",
             "are we still meeting for lunch at 5 tomorrow, text me when you leave"])
        self.assertEqual([int(p) for p in pred], [1, 0])
        second = self.run_training()  # same data -> no improvement -> keep the saved model
        self.assertFalse(second["pushed"])

    def test_missing_model_gives_a_clear_error(self):
        with self.assertRaises(FileNotFoundError):
            LocalStorageService(self.model_dir).load_model("spamham_model_v2.pkl")

    def test_unsafe_keys_are_rejected(self):
        store = LocalStorageService(self.model_dir)
        keys = ["../evil.pkl", "", os.path.abspath(os.sep + "evil.pkl")]
        if os.name == "nt":  # a backslash only separates folders on Windows
            keys.append("..\\evil.pkl")
        for key in keys:
            with self.assertRaises(ValueError, msg=repr(key)):
                store.s3_key_path_available(s3_key=key)

    def test_unknown_backend_is_an_error(self):
        from src.ml.model.s3_estimator import make_storage
        with mock.patch.dict(os.environ, {"STORAGE_BACKEND": "dropbox"}):
            with self.assertRaises(ValueError):
                make_storage()


class MetricTests(unittest.TestCase):
    def test_macro_micro_and_spam_f1_on_a_mixed_case(self):
        from src.ml.metric import calculate_metric

        class Fixed:
            def predict(self, x):
                return [0, 0, 0, 0, 0, 0, 0, 1, 1, 0]  # misses 1 of 3 spam, 0 false alarms

        y = [0, 0, 0, 0, 0, 0, 0, 1, 1, 1]
        m = calculate_metric(Fixed(), ["x"] * 10, y)
        self.assertAlmostEqual(m.f1_score, 0.8, places=6)           # spam class
        self.assertAlmostEqual(m.micro_f1_score, 0.9, places=6)     # == accuracy
        self.assertAlmostEqual(m.accuracy, m.micro_f1_score)
        self.assertLess(m.macro_f1_score, m.micro_f1_score)         # imbalance shows up in macro
        self.assertGreater(m.macro_f1_score, m.f1_score)
        self.assertEqual(m.confusion_matrix, {"tn": 7, "fp": 0, "fn": 1, "tp": 2})


class DualBackendTests(unittest.TestCase):
    """STORAGE_BACKEND=both: AWS S3 + local folder; the local copy survives an AWS shutdown."""

    def setUp(self):
        FakeS3.store, FakeS3.fail, FakeS3.fail_upload, FakeS3.fail_check = {}, False, False, False
        FakeSpamhamData.frame = make_dataset()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.model_dir = os.path.join(self.tmp.name, "model_store")
        env = mock.patch.dict(os.environ, {"STORAGE_BACKEND": "both", "LOCAL_MODEL_DIR": self.model_dir})
        env.start()
        self.addCleanup(env.stop)
        for target, fake in (("src.ml.model.s3_estimator.SimpleStorageService", FakeS3),
                             ("src.components.data_ingestion.SpamhamData", FakeSpamhamData)):
            patcher = mock.patch(target, fake)
            patcher.start()
            self.addCleanup(patcher.stop)
        PredictionPipeline.refresh()
        self.addCleanup(PredictionPipeline.refresh)

    def run_training(self):
        return TrainPipeline(TrainingPipelineConfig(artifact_root=self.tmp.name)).run_pipeline()

    def local_file(self):
        return os.path.join(self.model_dir, "spamham_model_v2.pkl")

    SPAM = "WINNER!! Claim your free prize of \u00a35000 now, call 98765 or visit http://win1.example.com"
    HAM = "are we still meeting for lunch at 5 tomorrow, text me when you leave"

    def test_model_is_written_to_both_places(self):
        summary = self.run_training()
        self.assertTrue(summary["pushed"])
        self.assertEqual(summary["storage"], {"local": True, "s3": True, "s3_error": None})
        self.assertEqual(summary["s3_state"], "absent")  # S3 was reachable and empty
        self.assertTrue(os.path.isfile(self.local_file()))
        self.assertEqual(len(FakeS3.store), 1)
        for key in ("test_macro_f1", "test_micro_f1", "test_confusion_matrix"):
            self.assertIn(key, summary)

    def test_s3_upload_fails_but_run_succeeds_with_local_copy(self):
        FakeS3.fail_upload = True  # e.g. the free plan has ended
        summary = self.run_training()
        self.assertTrue(summary["pushed"])
        self.assertTrue(summary["storage"]["local"])
        self.assertFalse(summary["storage"]["s3"])
        self.assertIn("AccessDenied", summary["storage"]["s3_error"])
        self.assertTrue(os.path.isfile(self.local_file()))
        self.assertEqual(FakeS3.store, {})

    def test_after_aws_expires_the_api_and_training_keep_working(self):
        self.run_training()                      # AWS still alive: both copies written
        FakeS3.fail = True                       # ...then AWS stops working
        PredictionPipeline.refresh()
        pred = PredictionPipeline().run_pipeline([self.SPAM, self.HAM])  # served from the local copy
        self.assertEqual([int(p) for p in pred], [1, 0])
        again = self.run_training()              # baseline comes from the local copy; no crash
        self.assertFalse(again["pushed"])

    def test_s3_client_cannot_even_be_created(self):
        class NoCredentials:
            def __init__(self):
                raise Exception("Environment variable AWS_ACCESS_KEY_ID is not set.")
        with mock.patch("src.ml.model.s3_estimator.SimpleStorageService", NoCredentials):
            summary = self.run_training()  # AWS is the main path, but a broken AWS must not stop the project
        self.assertTrue(summary["pushed"])
        self.assertEqual(summary["s3_state"], "unreachable")
        self.assertTrue(summary["storage"]["local"])
        self.assertFalse(summary["storage"]["s3"])
        self.assertTrue(os.path.isfile(self.local_file()))

    def test_s3_down_during_comparison_never_overwrites_s3(self):
        self.run_training()                       # v1 is now in S3 and in the local folder
        s3_before = dict(FakeS3.store)
        os.remove(self.local_file())              # no local baseline either
        FakeS3.fail_check = True                  # S3 cannot be checked, although uploads would still work
        summary = self.run_training()
        self.assertTrue(summary["pushed"])        # saved locally...
        self.assertEqual(summary["s3_state"], "unreachable")
        self.assertFalse(summary["storage"]["s3"])
        self.assertIn("left untouched", summary["storage"]["s3_error"])
        self.assertEqual(FakeS3.store, s3_before)  # ...but the S3 model, which may be better, was NOT overwritten
        self.assertTrue(os.path.isfile(self.local_file()))

    def test_empty_s3_is_seeded_from_an_existing_local_model(self):
        # a model was trained before AWS was set up (local-only run) ...
        with mock.patch.dict(os.environ, {"STORAGE_BACKEND": "local"}):
            self.run_training()
        self.assertEqual(FakeS3.store, {})
        # ... now AWS works but is still empty: the same data gives no "better" model, yet S3 must get the model
        summary = self.run_training()
        self.assertFalse(summary["accepted"])
        self.assertEqual(summary["s3_state"], "absent")
        self.assertTrue(summary["storage"]["seeded_s3_from_local"])
        self.assertEqual(len(FakeS3.store), 1)
        again = self.run_training()               # S3 now holds it: nothing more to do
        self.assertIsNone(again["storage"])

    def test_seeding_never_overwrites_something_already_in_s3(self):
        self.run_training()
        s3_before = dict(FakeS3.store)
        from src.cloud_storage.dual_storage import DualStorageService
        from src.cloud_storage.local_storage import LocalStorageService
        from src.constant.s3_bucket import TRAINING_BUCKET_NAME
        service = DualStorageService(lambda: FakeS3(), LocalStorageService(self.model_dir))
        self.assertFalse(service.seed_s3_from_local("spamham_model_v2.pkl", TRAINING_BUCKET_NAME)["seeded"])
        self.assertEqual(FakeS3.store, s3_before)

    def test_nothing_is_lost_when_s3_is_up_but_empty_and_local_has_model(self):
        self.run_training()
        FakeS3.store.clear()                     # S3 answers "not there"
        PredictionPipeline.refresh()
        pred = PredictionPipeline().run_pipeline([self.SPAM])
        self.assertEqual([int(p) for p in pred], [1])  # falls back to the local copy


class DataSourceTests(unittest.TestCase):
    """DATA_SOURCE = mongo | csv | auto"""

    class MongoDown:
        calls = 0

        def export_collection_as_dataframe(self, collection_name, database_name=None):
            DataSourceTests.MongoDown.calls += 1
            raise RuntimeError("SSL handshake failed (simulated)")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.csv_path = os.path.join(self.tmp.name, "data.csv")
        make_dataset().to_csv(self.csv_path, index=False)
        DataSourceTests.MongoDown.calls = 0
        env = mock.patch.dict(os.environ, {"STORAGE_BACKEND": "local",
                                           "LOCAL_MODEL_DIR": os.path.join(self.tmp.name, "model_store"),
                                           "CSV_DATA_PATH": self.csv_path})
        env.start()
        self.addCleanup(env.stop)
        patcher = mock.patch("src.components.data_ingestion.SpamhamData", DataSourceTests.MongoDown)
        patcher.start()
        self.addCleanup(patcher.stop)
        PredictionPipeline.refresh()
        self.addCleanup(PredictionPipeline.refresh)

    def run_training(self):
        return TrainPipeline(TrainingPipelineConfig(artifact_root=self.tmp.name)).run_pipeline()

    def test_csv_source_never_touches_mongodb(self):
        with mock.patch.dict(os.environ, {"DATA_SOURCE": "csv"}):
            summary = self.run_training()
        self.assertEqual(summary["data_source"], "csv")
        self.assertTrue(summary["pushed"])
        self.assertEqual(DataSourceTests.MongoDown.calls, 0)

    def test_auto_falls_back_to_csv_when_mongodb_is_down(self):
        with mock.patch.dict(os.environ, {"DATA_SOURCE": "auto"}):
            summary = self.run_training()
        self.assertEqual(summary["data_source"], "csv")
        self.assertIn("SSL handshake", summary["data_fallback_reason"])
        self.assertEqual(DataSourceTests.MongoDown.calls, 1)

    def test_mongo_source_stays_strict(self):
        with mock.patch.dict(os.environ, {"DATA_SOURCE": "mongo"}):
            with self.assertRaisesRegex(SpamhamException, "SSL handshake"):
                self.run_training()

    def test_default_is_mongodb_first_with_csv_only_as_fallback(self):
        env = {k: v for k, v in os.environ.items() if k != "DATA_SOURCE"}
        with mock.patch.dict(os.environ, env, clear=True):
            summary = self.run_training()
        self.assertEqual(DataSourceTests.MongoDown.calls, 1)      # MongoDB was tried first
        self.assertEqual(summary["data_source"], "csv")            # and only then the CSV
        self.assertIsNotNone(summary["data_fallback_reason"])

    def test_csv_source_reports_no_fallback_reason(self):
        with mock.patch.dict(os.environ, {"DATA_SOURCE": "csv"}):
            self.assertIsNone(self.run_training()["data_fallback_reason"])

    def test_missing_csv_and_bad_value_give_clear_errors(self):
        with mock.patch.dict(os.environ, {"DATA_SOURCE": "csv", "CSV_DATA_PATH": os.path.join(self.tmp.name, "nope.csv")}):
            with self.assertRaisesRegex(SpamhamException, "CSV data file not found"):
                self.run_training()
        with mock.patch.dict(os.environ, {"DATA_SOURCE": "excel"}):
            with self.assertRaisesRegex(SpamhamException, "must be 'mongo', 'csv' or 'auto'"):
                self.run_training()


if __name__ == "__main__":
    unittest.main()
