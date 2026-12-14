import json
import re

from dashboard.build import render


def test_render_embeds_data_safely():
    images = [{"source": "openfake", "label": "fake", "model": "</script><b>x", "width": 1024, "height": 1024}]
    html = render(images, [{"kind": "read", "reason": "openfake", "n_records": 1}], "2026-12-14 10:00")

    assert "__DATA__" not in html
    block = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S).group(1)
    data = json.loads(block)  # un "</script>" en los datos no cierra el bloque antes de tiempo
    assert data["images"] == images
    assert data["generated_at"] == "2026-12-14 10:00"
