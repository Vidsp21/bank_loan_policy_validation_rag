"""
Tests for the C2-facing /policy-rag/evaluate contract: dual input shapes
(legacy application_id vs. C2 inline envelope), the stable output schema,
and error/edge-case handling (INPUT_INCOMPLETE, POLICY_NOT_FOUND,
MongoDB-unavailable, malformed input, and document quantity/period
verification). These are additive tests; test_input_pipeline.py's existing
coverage is untouched.
"""
import copy
import os
import tempfile
import unittest
from unittest.mock import patch

import mongomock
from fastapi.testclient import TestClient

import main as app_main
from mongo_repository import MongoRepository
from rules_engine import evaluate_documents, STATUS_MATCH, STATUS_FAIL, STATUS_UNAVAILABLE

REQUIRED_DOCS_PL = [
    {"document": "Latest 3 salary slips", "source": {"document": "x.pdf", "page": 1}},
    {"document": "Latest 6 months bank statement showing salary credits",
     "source": {"document": "x.pdf", "page": 1}},
]


class DummyRepo:
    """No-op persistence stand-in for endpoint tests that don't need Mongo/local IO."""
    def save_policy_rag_result(self, *_args, **_kwargs):
        return {"mongodb": False, "local_json": True}

    def close(self):
        return None


class C2EndpointTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app_main.app)
        self.legacy_app = {
            "application_id": "APP-3001",
            "loan_application": {
                "bank_name": "HDFC BANK",
                "loan_type": "PERSONAL_LOAN",
                "loan_amount": 500000,
                "loan_tenure_months": 60,
            },
            "candidate": {
                "age": 28,
                "monthly_income": 68000,
                "credit_score": 742,
                "joining_date": "10/01/2020",
            },
            "documents": ["AADHAAR", "PAN", "PAYSLIP", "FORM16", "BANK_STATEMENT"],
        }
        self.c2_app = {
            "schemaVersion": "1.0",
            "application": {
                "applicationId": "APP-3002",
                "loanApplication": {
                    "bankName": "HDFC Bank",
                    "loanType": "Personal Loan",
                    "loanAmount": 500000,
                    "loanTenureMonths": 60,
                },
                "candidate": {
                    "dateOfBirth": "10/05/1998",
                    "age": 28,
                    "monthlyIncome": 68000,
                    "annualIncome": 780000,
                    "occupation": "Engineer",
                    "employer": "Acme",
                    "designation": "SDE",
                    "employmentType": "Full-Time",
                    "joiningDate": "10/01/2020",
                    "creditScore": 742,
                    "existingEmiBurden": None,
                },
                "documents": ["AADHAAR", "PAN", "PAYSLIP", "FORM16", "BANK_STATEMENT"],
            },
        }

    # ---- 1. normal (legacy) request ----------------------------------
    def test_normal_legacy_request(self):
        client = mongomock.MongoClient()
        client["loan_processing"]["applications"].insert_one(copy.deepcopy(self.legacy_app))
        repo = MongoRepository(database="loan_processing", collection="applications", client=client)
        # Redirect local-JSON fallback writes to a scratch file so this test
        # never mutates the tracked sample_mongo_document_clean.json fixture.
        fd, tmp_path = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        with open(tmp_path, "w") as f:
            f.write("{}")
        repo._local_json_path = tmp_path
        self.addCleanup(lambda: os.path.exists(tmp_path) and os.remove(tmp_path))

        with patch("main.MongoRepository", return_value=repo):
            resp = self.client.post("/policy-rag/evaluate", json={"application_id": "APP-3001"})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["application_id"], "APP-3001")
        self.assertEqual(body["source"], "mongodb")
        self.assertEqual(body["bank_name"], "HDFC BANK")
        self.assertEqual(body["loan_type"], "PERSONAL_LOAN")
        self.assertEqual(body["schemaVersion"], "1.0")
        self.assertEqual(body["score_scale"], 100)
        self.assertEqual(body["score_type"], "COMPLIANCE")
        self.assertIn(body["rag_status"], ("COMPLETED", "PARTIAL"))
        self.assertIn("metadata", body)
        self.assertIn("engineVersion", body["metadata"])

    # ---- 2. C2 inline request ------------------------------------------
    def test_c2_inline_request(self):
        with patch("main.MongoRepository", return_value=DummyRepo()):
            resp = self.client.post("/policy-rag/evaluate", json=self.c2_app)
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["application_id"], "APP-3002")
        self.assertEqual(body["source"], "request")
        self.assertEqual(body["bank_name"], "HDFC BANK")
        self.assertEqual(body["loan_type"], "PERSONAL_LOAN")
        self.assertIn(body["rag_status"], ("COMPLETED", "PARTIAL"))

    # ---- 3. missing bank -------------------------------------------------
    def test_missing_bank_gives_input_incomplete(self):
        payload = copy.deepcopy(self.c2_app)
        del payload["application"]["loanApplication"]["bankName"]
        with patch("main.MongoRepository", return_value=DummyRepo()):
            resp = self.client.post("/policy-rag/evaluate", json=payload)
        body = resp.json()
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(body["rag_status"], "INPUT_INCOMPLETE")
        self.assertIsNone(body["bank_name"])

    # ---- 4. missing loan type --------------------------------------------
    def test_missing_loan_type_gives_input_incomplete(self):
        payload = copy.deepcopy(self.c2_app)
        del payload["application"]["loanApplication"]["loanType"]
        with patch("main.MongoRepository", return_value=DummyRepo()):
            resp = self.client.post("/policy-rag/evaluate", json=payload)
        body = resp.json()
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(body["rag_status"], "INPUT_INCOMPLETE")
        self.assertIsNone(body["loan_type"])

    # ---- 5. missing/null candidate field -> UNAVAILABLE, not 0/guessed --
    def test_missing_candidate_field_is_unavailable(self):
        payload = copy.deepcopy(self.c2_app)
        payload["application"]["candidate"]["creditScore"] = None
        with patch("main.MongoRepository", return_value=DummyRepo()):
            resp = self.client.post("/policy-rag/evaluate", json=payload)
        body = resp.json()
        self.assertEqual(resp.status_code, 200)
        credit_param = body["parameters"].get("min_credit_score")
        self.assertIsNotNone(credit_param)
        self.assertEqual(credit_param["status"], "UNAVAILABLE")
        self.assertIsNone(credit_param["candidate"])
        # An unavailable mandatory-ish parameter should push to manual review,
        # never silently score as if it failed/matched.
        self.assertEqual(body["policy_status"], "MANUAL_REVIEW")

    # ---- 6. policy not found ----------------------------------------------
    def test_policy_not_found(self):
        payload = copy.deepcopy(self.c2_app)
        payload["application"]["loanApplication"]["bankName"] = "UNKNOWN BANK"
        with patch("main.MongoRepository", return_value=DummyRepo()):
            resp = self.client.post("/policy-rag/evaluate", json=payload)
        body = resp.json()
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(body["rag_status"], "POLICY_NOT_FOUND")
        self.assertEqual(body["policy_status"], "MANUAL_REVIEW")
        self.assertIsNotNone(body["error"])

    # ---- 7. MongoDB unavailable (and no local fallback match either) ----
    def test_mongodb_unavailable_and_no_fallback_returns_failed(self):
        class AlwaysFailingRepo:
            def get_application(self, application_id):
                raise ConnectionError("mongo down")

            def save_policy_rag_result(self, *_args, **_kwargs):
                return {"mongodb": False, "local_json": False}

            def close(self):
                return None

        with patch("main.MongoRepository", return_value=AlwaysFailingRepo()), \
             patch("main.settings") as mock_settings:
            mock_settings.LOCAL_JSON_PATH = "/nonexistent/path.json"
            resp = self.client.post("/policy-rag/evaluate", json={"application_id": "DOES-NOT-EXIST"})
        body = resp.json()
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(body["rag_status"], "FAILED")
        self.assertIsNotNone(body["error"])
        self.assertEqual(body["policy_compliance_score"], 0)

    # ---- 8. malformed input -------------------------------------------------
    def test_malformed_input_no_id_no_application(self):
        with patch("main.MongoRepository", return_value=DummyRepo()):
            resp = self.client.post("/policy-rag/evaluate", json={"foo": "bar"})
        body = resp.json()
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(body["rag_status"], "FAILED")
        self.assertIsNone(body["application_id"])

    def test_malformed_input_non_object_body(self):
        with patch("main.MongoRepository", return_value=DummyRepo()):
            resp = self.client.post("/policy-rag/evaluate", content=b'"just a string"',
                                     headers={"Content-Type": "application/json"})
        body = resp.json()
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(body["rag_status"], "FAILED")


class DocumentQuantityPeriodTests(unittest.TestCase):
    """Unit tests for rules_engine document quantity/period verification (req #13)."""

    def test_quantity_and_period_present_and_sufficient_match(self):
        result = evaluate_documents(
            REQUIRED_DOCS_PL,
            ["AADHAAR", "PAN", "PAYSLIP", "BANK_STATEMENT"],
            document_meta={"PAYSLIP": {"count": 3}, "BANK_STATEMENT": {"period_months": 6}},
        )
        self.assertEqual(len(result["matched"]), 2)
        self.assertEqual(result["missing"], [])
        self.assertEqual(result["unavailable"], [])

    def test_quantity_insufficient_is_fail(self):
        result = evaluate_documents(
            REQUIRED_DOCS_PL,
            ["PAYSLIP", "BANK_STATEMENT"],
            document_meta={"PAYSLIP": {"count": 1}, "BANK_STATEMENT": {"period_months": 6}},
        )
        missing_labels = [m["document"] for m in result["missing"]]
        self.assertIn("Latest 3 salary slips", missing_labels)

    def test_period_insufficient_is_fail(self):
        result = evaluate_documents(
            REQUIRED_DOCS_PL,
            ["PAYSLIP", "BANK_STATEMENT"],
            document_meta={"PAYSLIP": {"count": 3}, "BANK_STATEMENT": {"period_months": 2}},
        )
        missing_labels = [m["document"] for m in result["missing"]]
        self.assertIn("Latest 6 months bank statement showing salary credits", missing_labels)

    def test_quantity_unknown_is_unavailable_not_matched_or_zero(self):
        # Old/legacy input: plain type codes only, no per-document metadata.
        result = evaluate_documents(
            REQUIRED_DOCS_PL,
            ["PAYSLIP", "BANK_STATEMENT"],
            document_meta={},
        )
        self.assertEqual(result["matched"], [])
        self.assertEqual(len(result["unavailable"]), 2)
        for entry in result["unavailable"]:
            self.assertIn("not provided", entry["reason"])

    def test_document_type_entirely_missing(self):
        result = evaluate_documents(REQUIRED_DOCS_PL, ["AADHAAR", "PAN"], document_meta={})
        missing_labels = {m["document"] for m in result["missing"]}
        self.assertEqual(missing_labels, {"Latest 3 salary slips",
                                          "Latest 6 months bank statement showing salary credits"})


if __name__ == "__main__":
    unittest.main()
