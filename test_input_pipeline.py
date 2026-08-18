import copy
import os
import tempfile
import unittest
from unittest.mock import patch

import mongomock
from fastapi.testclient import TestClient

import main as app_main
from application_loader import load_application
from input_normalizer import normalize_application
from json_io import load_json_file, write_json_file
from local_data_provider import load_application_from_json, update_policy_result_in_json
from mongo_repository import ApplicationNotFoundError, MongoRepository


class FailingRepo:
    def __init__(self, exc):
        self._exc = exc

    def get_application(self, application_id):
        raise self._exc


class InputPipelineTests(unittest.TestCase):
    def setUp(self):
        self.base_app = {
            "application_id": "APP-2026-0001",
            "loan_application": {
                "bank_name": "HDFC BANK",
                "loan_type": "PERSONAL_LOAN",
                "loan_amount": 500000,
                "loan_tenure_months": 60,
            },
            "candidate": {
                "date_of_birth": "10/05/1998",
                "age": 28,
                "occupation": "Software Engineer",
                "employer": "Infosys",
                "designation": "Software Engineer",
                "employment_type": "Full-Time",
                "joining_date": "10/01/2022",
                "monthly_income": 68000,
                "annual_income": 780000,
                "credit_score": None,
            },
            "documents": ["AADHAAR", "PAN", "PAYSLIP", "FORM16", "BANK_STATEMENT"],
            "verification_result": {"score": 100, "status": "PASS"},
        }

    def _tmp_json(self, payload):
        fd, path = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        write_json_file(path, payload)
        return path

    def test_01_mongodb_available_uses_mongodb(self):
        client = mongomock.MongoClient()
        coll = client["loan_processing"]["applications"]
        coll.insert_one(copy.deepcopy(self.base_app))
        repo = MongoRepository(database="loan_processing", collection="applications", client=client)

        local_path = self._tmp_json({"application_id": "APP-OTHER"})
        app, source = load_application("APP-2026-0001", repo, local_path)
        self.assertEqual(source, "mongodb")
        self.assertEqual(app["application_id"], "APP-2026-0001")

    def test_02_mongodb_unavailable_uses_local_fallback(self):
        repo = FailingRepo(ConnectionError("mongo down"))
        local_path = self._tmp_json(copy.deepcopy(self.base_app))
        app, source = load_application("APP-2026-0001", repo, local_path)
        self.assertEqual(source, "local_fallback")
        self.assertEqual(app["application_id"], "APP-2026-0001")

    def test_03_mongo_not_found_uses_local_fallback(self):
        repo = FailingRepo(ApplicationNotFoundError("not found"))
        local_path = self._tmp_json(copy.deepcopy(self.base_app))
        app, source = load_application("APP-2026-0001", repo, local_path)
        self.assertEqual(source, "local_fallback")
        self.assertEqual(app["application_id"], "APP-2026-0001")

    def test_04_single_object_local_json(self):
        path = self._tmp_json(copy.deepcopy(self.base_app))
        loaded = load_application_from_json(path, "APP-2026-0001")
        self.assertEqual(loaded["application_id"], "APP-2026-0001")

    def test_05_multi_application_json(self):
        payload = [
            {"application_id": "APP-X"},
            copy.deepcopy(self.base_app),
        ]
        path = self._tmp_json(payload)
        loaded = load_application_from_json(path, "APP-2026-0001")
        self.assertEqual(loaded["application_id"], "APP-2026-0001")

    def test_06_nested_json_structure(self):
        nested = {"data": {"applications": [{"meta": 1}, copy.deepcopy(self.base_app)]}}
        path = self._tmp_json(nested)
        loaded = load_application_from_json(path, "APP-2026-0001")
        self.assertEqual(loaded["application_id"], "APP-2026-0001")

    def test_07_normalizer_handles_camel_case(self):
        payload = {
            "applicationId": "APP-2026-0009",
            "loanApplication": {
                "bankName": "hdfc bank",
                "loanType": "personal loan",
                "loanAmount": "500000",
                "loanTenureMonths": "60",
            },
            "candidate": {
                "dateOfBirth": "1998-05-10",
                "monthlyIncome": "68000",
                "creditScore": "742",
            },
            "documents": ["pan card", "aadhar"],
        }
        n = normalize_application(payload, "APP-2026-0009")
        self.assertEqual(n["bank_name"], "HDFC BANK")
        self.assertEqual(n["loan_type"], "PERSONAL_LOAN")
        self.assertEqual(n["loan_amount"], 500000)
        self.assertIn("PAN", n["documents"])
        self.assertEqual(n["candidate"]["credit_score"], 742)

    def test_08_normalizer_handles_snake_case(self):
        n = normalize_application(copy.deepcopy(self.base_app), "APP-2026-0001")
        self.assertEqual(n["loan_type"], "PERSONAL_LOAN")
        self.assertEqual(n["candidate"]["monthly_income"], 68000)

    def test_09_missing_optional_fields(self):
        payload = copy.deepcopy(self.base_app)
        del payload["candidate"]["credit_score"]
        n = normalize_application(payload, "APP-2026-0001")
        self.assertIsNone(n["candidate"]["credit_score"])

    def test_10_missing_mandatory_field_gives_input_incomplete(self):
        payload = copy.deepcopy(self.base_app)
        payload["loan_application"].pop("bank_name")
        client = TestClient(app_main.app)

        class DummyRepo:
            def save_policy_rag_result(self, *_args, **_kwargs):
                return {"mongodb": False, "local_json": True}

            def close(self):
                return None

        with patch("main.MongoRepository", return_value=DummyRepo()), patch(
            "main.load_application", return_value=(payload, "local_fallback")
        ):
            response = client.post("/policy-rag/evaluate", json={"application_id": "APP-2026-0001"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["rag_status"], "INPUT_INCOMPLETE")

    def test_11_missing_bank(self):
        payload = copy.deepcopy(self.base_app)
        payload["loan_application"]["bank_name"] = None
        n = normalize_application(payload, "APP-2026-0001")
        self.assertIsNone(n["bank_name"])

    def test_12_missing_loan_type(self):
        payload = copy.deepcopy(self.base_app)
        payload["loan_application"].pop("loan_type")
        n = normalize_application(payload, "APP-2026-0001")
        self.assertIsNone(n["loan_type"])

    def test_13_unicode_json_load(self):
        payload = copy.deepcopy(self.base_app)
        payload["candidate"]["occupation"] = "Analyste é"
        path = self._tmp_json(payload)
        loaded = load_json_file(path)
        self.assertEqual(loaded["candidate"]["occupation"], "Analyste é")

    def test_14_successful_mongodb_write(self):
        client = mongomock.MongoClient()
        coll = client["loan_processing"]["applications"]
        coll.insert_one(copy.deepcopy(self.base_app))
        repo = MongoRepository(database="loan_processing", collection="applications", client=client)
        ok = repo.update_policy_result_in_mongodb("APP-2026-0001", {"ok": True})
        self.assertTrue(ok)

    def test_15_successful_local_json_update(self):
        payload = copy.deepcopy(self.base_app)
        path = self._tmp_json(payload)
        ok = update_policy_result_in_json(path, "APP-2026-0001", {"result": 1})
        self.assertTrue(ok)
        loaded = load_json_file(path)
        self.assertEqual(loaded["policyRagResult"], {"result": 1})

    def test_16_identical_policy_result_in_mongo_and_local(self):
        client = mongomock.MongoClient()
        coll = client["loan_processing"]["applications"]
        coll.insert_one(copy.deepcopy(self.base_app))
        repo = MongoRepository(database="loan_processing", collection="applications", client=client)

        path = self._tmp_json(copy.deepcopy(self.base_app))
        repo._local_json_path = path

        result = {"application_id": "APP-2026-0001", "policy_status": "ELIGIBLE", "score": 90}
        statuses = repo.save_policy_rag_result("APP-2026-0001", result, self.base_app)
        self.assertTrue(statuses["mongodb"])
        self.assertTrue(statuses["local_json"])

        mongo_doc = coll.find_one({"application_id": "APP-2026-0001"})
        local_doc = load_json_file(path)
        self.assertEqual(mongo_doc["policyRagResult"], local_doc["policyRagResult"])


if __name__ == "__main__":
    unittest.main()
