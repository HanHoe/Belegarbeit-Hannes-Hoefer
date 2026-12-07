import importlib.util
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch


SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "search_providers.py"
SPEC = importlib.util.spec_from_file_location("search_providers", SCRIPT_PATH)
search_providers = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(search_providers)


class PdfHandler(BaseHTTPRequestHandler):
    body = b"%PDF-1.4\nminimal test PDF\n"
    content_type = "application/pdf"

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", self.content_type)
        self.send_header("Content-Length", str(len(self.body)))
        self.end_headers()
        self.wfile.write(self.body)

    def log_message(self, format, *args):
        pass


class SearchProviderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), PdfHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}/paper.pdf"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def test_download_pdf_saves_valid_pdf_and_manifest(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir)
            results = search_providers.download_pdfs(
                [{"provider": "test", "title": "Example", "doi": "10.1/example", "pdf_url": self.url}],
                destination,
                1024,
            )

            self.assertEqual(results[0]["status"], "downloaded")
            self.assertEqual((destination / results[0]["file"]).read_bytes(), PdfHandler.body)
            self.assertIn('"status": "downloaded"', (destination / "download_manifest.json").read_text())

    def test_download_pdf_rejects_html_response(self):
        old_content_type = PdfHandler.content_type
        old_body = PdfHandler.body
        PdfHandler.content_type = "text/html"
        PdfHandler.body = b"<html>Access denied</html>"
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                result = search_providers.download_pdf(
                    {"provider": "test", "title": "Denied", "pdf_url": self.url},
                    Path(temp_dir),
                    1024,
                )
                self.assertEqual(result["status"], "failed")
                self.assertIn("Expected application/pdf", result["error"])
                self.assertEqual(list(Path(temp_dir).glob("*.pdf")), [])
        finally:
            PdfHandler.content_type = old_content_type
            PdfHandler.body = old_body

    def test_semantic_scholar_preserves_open_access_pdf_url(self):
        payload = {"data": [{
            "title": "Example",
            "authors": [],
            "externalIds": {},
            "openAccessPdf": {"url": "https://example.org/example.pdf"},
        }]}
        with patch.object(search_providers, "_get_json", return_value=payload):
            results = search_providers.search_semantic_scholar("example", 1, None)

        self.assertEqual(results[0]["pdf_url"], "https://example.org/example.pdf")


if __name__ == "__main__":
    unittest.main()