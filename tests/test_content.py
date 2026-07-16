from __future__ import annotations

from html.parser import HTMLParser
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


class LinkParser(HTMLParser):
  def __init__(self):
    super().__init__()
    self.links: list[str] = []
  def handle_starttag(self, tag: str, attrs):
    if tag == "a":
      for key, value in attrs:
        if key == "href" and value: self.links.append(value)


def test_local_html_links_exist():
  pages = sorted((ROOT / "lessons").glob("*.html")) + sorted((ROOT / "reference").glob("*.html"))
  assert len(pages) == 8
  for page in pages:
    parser = LinkParser()
    parser.feed(page.read_text())
    for href in parser.links:
      if href.startswith(("http://", "https://", "mailto:", "#")): continue
      assert (page.parent / href.split("#", 1)[0]).resolve().exists(), f"broken link {href!r} in {page}"


def test_lessons_have_sources_and_followup_prompt():
  for page in sorted((ROOT / "lessons").glob("*.html")):
    content = page.read_text()
    assert "Primary source" in content or "Primary sources" in content
    assert "Ask the agent" in content
    assert "<details>" in content


def test_pages_home_links_have_build_inputs():
  parser = LinkParser()
  parser.feed((ROOT / "index.html").read_text())
  for href in parser.links:
    if href.startswith(("http://", "https://", "mailto:", "#")): continue
    target = ROOT / href
    if href.startswith("notebooks/") and href.endswith(".html"):
      target = target.with_suffix(".ipynb")
    assert target.exists(), f"Pages link {href!r} has no source input"


def test_pages_workflow_pins_external_code_and_uses_lockfile():
  workflow = (ROOT / ".github/workflows/pages.yml").read_text()
  action_refs = re.findall(r"uses:\s+[^@\s]+@([^\s]+)", workflow)
  assert action_refs and all(re.fullmatch(r"[0-9a-f]{40}", ref) for ref in action_refs)
  assert "submodules: recursive" in workflow
  assert "uv sync --locked" in workflow


def test_pages_offers_runnable_routes_and_labels_previews():
  content = (ROOT / "index.html").read_text()
  assert "colab.research.google.com/github/sssemil/learning-tinygrad/blob/main/notebooks/mnist_autoencoders_tinygrad.ipynb" in content
  assert "colab.research.google.com/github/sssemil/learning-tinygrad/blob/main/notebooks/mnist_autoencoders_tinygrad_solution.ipynb" in content
  assert "https://codespaces.new/sssemil/learning-tinygrad?quickstart=1" in content
  assert 'id="run-local"' in content
  assert "Student read-only preview" in content and "Solution read-only preview" in content
  assert "Open the student notebook" not in content


def test_codespaces_environment_is_reproducible():
  config = json.loads((ROOT / ".devcontainer/devcontainer.json").read_text())
  assert config["image"] == (
    "mcr.microsoft.com/devcontainers/python:1-3.12-bookworm"
    "@sha256:7876580dc67fd460fd962f004cbeb480027e9bbc0657096f1087db11f9eaff39"
  )
  assert "uv==0.11.16" in config["onCreateCommand"]
  assert "submodule update --init --recursive" in config["updateContentCommand"]
  assert "sync --locked" in config["updateContentCommand"]
  vscode = config["customizations"]["vscode"]
  assert {"ms-python.python", "ms-toolsai.jupyter"} <= set(vscode["extensions"])
  assert vscode["settings"]["python.defaultInterpreterPath"].endswith("/.venv/bin/python")
