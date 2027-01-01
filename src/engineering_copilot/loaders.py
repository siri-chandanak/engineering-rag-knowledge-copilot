"""Format-aware loading into LangChain Documents; no network or OCR."""
import hashlib
import re
from pathlib import Path
from langchain_core.documents import Document
from lxml import html
from pypdf import PdfReader

EXTENSIONS = {".md", ".markdown", ".txt", ".html", ".htm", ".pdf"}

def digest(value: str | bytes) -> str:
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()

def clean(text: str) -> str:
    # Keep indentation, headings and code; remove consecutive repeated prose lines.
    output = []
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = line.rstrip()
        if line and not line.startswith((" ", "\t")) and output and output[-1] == line:
            continue
        output.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(output)).strip()

def markdown_sections(text: str):
    heading, body, fenced = "Introduction", [], False
    for line in text.splitlines():
        if re.match(r"^\s*(```|~~~)", line):
            fenced = not fenced
        match = re.match(r"^\s{0,3}#{1,6}\s+(.+)$", line) if not fenced else None
        if match:
            if body:
                yield heading, "\n".join(body)
            heading, body = match.group(1).strip(), []
        else:
            body.append(line)
    if body:
        yield heading, "\n".join(body)

def html_sections(data: bytes):
    root = html.fromstring(data)
    for element in root.xpath("//script|//style|//nav|//footer|//aside|//header"):
        element.drop_tree()
    heading, body = "Introduction", []
    for node in root.xpath("//h1|//h2|//h3|//h4|//h5|//h6|//p|//li|//pre|//table"):
        if any(a.tag in {"li", "pre", "table"} for a in node.iterancestors()):
            continue
        text = node.text_content().strip()
        if re.fullmatch(r"h[1-6]", node.tag):
            if body:
                yield heading, "\n".join(body)
            heading, body = text, []
        elif text:
            body.append(text)
    if body:
        yield heading, "\n".join(body)
    elif heading == "Introduction":
        yield heading, root.text_content()

def load_document(path: Path, source: str, permissions: list[str]) -> list[Document]:
    data = path.read_bytes()
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        sections = []
        for i, page in enumerate(PdfReader(path).pages, 1):
            raw = (page.extract_text() or "").strip().splitlines()
            content = (raw[0] + "\n" + " ".join(raw[1:])) if raw else ""
            sections.append(("Page " + str(i), content, i))
    elif suffix in {".html", ".htm"}:
        sections = [(h, t, None) for h, t in html_sections(data)]
    else:
        sections = [(h, t, None) for h, t in markdown_sections(data.decode("utf-8-sig"))]
    seen, docs = set(), []
    for section, body, page in sections:
        body = clean(body)
        key = (section, digest(body))
        if not body or key in seen:
            continue
        seen.add(key)
        docs.append(Document(page_content=body, metadata={
            "source": source, "section": section, "page": page,
            "document_id": digest(source)[:24], "permissions": sorted(set(permissions)),
        }))
    if not docs:
        raise ValueError(f"No text extracted from {source}; scanned PDFs need OCR before ingestion")
    return docs
