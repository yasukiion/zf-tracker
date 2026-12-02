import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.site_meta import SITE

MANUAL_URLS = [SITE.manual_ja_url, SITE.manual_en_url]


@pytest.fixture
def client():
    return TestClient(app)


@pytest.mark.parametrize("page", ["/", "/terms"])
def test_page_links_both_user_manuals(client, page):
    response = client.get(page)

    assert response.status_code == 200
    for url in MANUAL_URLS:
        assert f'href="{url}"' in response.text


@pytest.mark.parametrize("url", MANUAL_URLS)
def test_user_manual_pdf_is_served(client, url):
    response = client.get(url)

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.content.startswith(b"%PDF")
