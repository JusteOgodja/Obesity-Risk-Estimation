import math
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "django_app"))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "research_site.settings")

import django
django.setup()
from django.test import Client, SimpleTestCase, override_settings
from research_site.inference import infer, models
from research_site.profiles import PROFILES, TRACKS

@override_settings(ALLOWED_HOSTS=["testserver"])
class DjangoDemoTests(SimpleTestCase):
    def setUp(self):
        self.client = Client(enforce_csrf_checks=True)

    def form(self):
        page = self.client.get("/prediction/")
        self.assertEqual(page.status_code, 200)
        return page.cookies["csrftoken"].value

    def test_all_pages(self):
        for path in ("/", "/prediction/", "/about/", "/health/"):
            self.assertEqual(self.client.get(path).status_code, 200)
        self.assertEqual(self.client.get("/result/").status_code, 302)

    def test_actual_scoring_all_profiles(self):
        for key, (_, profile) in PROFILES.items():
            for track in TRACKS:
                with self.subTest(key=key, track=track):
                    csrf = self.form()
                    response = self.client.post("/result/", {
                        "profile": key, "track": track, "csrfmiddlewaretoken": csrf
                    })
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response["Cache-Control"], "no-store")
                    self.assertIn(b"Model output, not a diagnosis", response.content)
                    values = infer(track, profile)
                    self.assertEqual(len(values), 7)
                    self.assertTrue(math.isclose(sum(values.values()), 1.0, abs_tol=1e-12))
                    self.assertTrue(all(0 <= x <= 1 for x in values.values()))
                    self.assertIn(f'{100*max(values.values()):.2f}'.rstrip("0").rstrip(".").encode(), response.content)

    def test_invalid_inputs_never_accepted(self):
        csrf = self.form()
        valid = {"profile": "case-a", "track": "all", "csrfmiddlewaretoken": csrf}
        for data in (
            {**valid, "profile": "unknown"}, {**valid, "track": "other"},
            {**valid, "age": "30"}, {**valid, "profile": ["case-a", "case-b"]},
        ):
            self.assertEqual(self.client.post("/result/", data).status_code, 400)
        self.assertEqual(Client(enforce_csrf_checks=True).post("/result/", valid).status_code, 403)

    @override_settings(
        ALLOWED_HOSTS=["deployment.vercel.app", "obesity-risk-estimation.vercel.app"],
        CSRF_TRUSTED_ORIGINS=["https://obesity-risk-estimation.vercel.app"],
        SECURE_PROXY_SSL_HEADER=("HTTP_X_FORWARDED_PROTO", "https"),
        CSRF_COOKIE_SECURE=True,
    )
    def test_hosted_https_csrf_and_referrer_policy(self):
        # Vercel may forward the internal host while the browser uses the alias.
        host = "deployment.vercel.app"
        origin = "https://obesity-risk-estimation.vercel.app"
        headers = {"HTTP_HOST": host, "HTTP_X_FORWARDED_PROTO": "https"}
        form = self.client.get("/prediction/", **headers)
        self.assertEqual(form.status_code, 200)
        self.assertEqual(form["Referrer-Policy"], "same-origin")
        self.assertEqual(form["Cache-Control"], "no-store")
        self.assertTrue(form.cookies["csrftoken"]["secure"])
        csrf = form.cookies["csrftoken"].value
        data = {"profile": "case-a", "track": "all", "csrfmiddlewaretoken": csrf}
        for browser_headers in ({"HTTP_ORIGIN": origin}, {"HTTP_REFERER": origin + "/prediction/"}):
            response = self.client.post("/result/", data, **headers, **browser_headers)
            self.assertEqual(response.status_code, 200)
        for origin_value in ("https://untrusted.example", "null"):
            response = self.client.post("/result/", data, **headers, HTTP_ORIGIN=origin_value)
            self.assertEqual(response.status_code, 403)
        self.assertEqual(self.client.post("/result/", data, **headers).status_code, 403)
        self.assertEqual(self.client.post("/result/", {**data, "csrfmiddlewaretoken": "invalid"},
                                          **headers, HTTP_ORIGIN=origin).status_code, 403)

    def test_artifact_provenance(self):
        data = models()
        self.assertEqual(data["train_records"], 1669)
        self.assertEqual(data["heldout_records"], 418)
        self.assertEqual(set(data["tracks"]), {"all", "lifestyle"})
        self.assertTrue(all(len(track["trees"]) > 50 for track in data["tracks"].values()))
        self.assertNotIn("Height", [item[0] for item in data["tracks"]["lifestyle"]["numeric"]])
        self.assertNotIn("Weight", [item[0] for item in data["tracks"]["lifestyle"]["numeric"]])
