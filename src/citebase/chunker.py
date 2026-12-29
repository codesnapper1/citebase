from __future__ import annotations

"""Structure-aware and fixed-size chunkers preserving exact file:line ranges."""

from dataclasses import dataclass, field
from pathlib import Path
import re

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
FENCE_RE = re.compile(r"^```")


@dataclass
class Chunk:
    chunk_id: str
    path: str
    version: str
    start_line: int
    end_line: int
    heading: str
    text: str
    quarantined: bool = False
    injection_reasons: list[str] = field(default_factory=list)
    embedding: list[float] | None = None

    @property
    def citation(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"

    def to_dict(self) -> dict:
        data = {
            "chunk_id": self.chunk_id,
            "path": self.path,
            "version": self.version,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "heading": self.heading,
            "text": self.text,
            "quarantined": self.quarantined,
            "injection_reasons": list(self.injection_reasons),
        }
        if self.embedding is not None:
            data["embedding"] = [round(float(x), 6) for x in self.embedding]
        return data

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(
            chunk_id=d["chunk_id"],
            path=d["path"],
            version=d["version"],
            start_line=d["start_line"],
            end_line=d["end_line"],
            heading=d.get("heading", ""),
            text=d["text"],
            quarantined=bool(d.get("quarantined", False)),
            injection_reasons=list(d.get("injection_reasons", [])),
            embedding=d.get("embedding"),
        )


def chunk_fixed(text: str, path: str, version: str = "default", chunk_lines: int = 12, overlap: int = 2) -> list[Chunk]:
    """Naive fixed-line baseline chunker used for ablation comparison."""
    lines = text.splitlines()
    if not lines:
        return []
    step = max(1, chunk_lines - overlap)
    out: list[Chunk] = []
    idx = 0
    for start in range(0, len(lines), step):
        end = min(len(lines), start + chunk_lines)
        body = "\n".join(lines[start:end]).strip()
        if body:
            out.append(Chunk(
                chunk_id=f"{version}:{path}:f{idx}",
                path=path,
                version=version,
                start_line=start + 1,
                end_line=end,
                heading="",
                text=body,
            ))
            idx += 1
        if end >= len(lines):
            break
    return out


def chunk_markdown(text: str, path: str, version: str = "default", max_chars: int = 900) -> list[Chunk]:
    """Structure-aware chunker preserving headings, fenced code blocks, and exact line numbers."""
    lines = text.splitlines()
    if not lines:
        return []

    chunks: list[Chunk] = []
    heading_stack: list[tuple[int, str]] = []
    buf: list[str] = []
    buf_start = 1
    in_fence = False

    def flush(end_line: int) -> None:
        nonlocal buf, buf_start
        start_trim = 0
        while start_trim < len(buf) and buf[start_trim].strip() == "":
            start_trim += 1
        end_trim = len(buf)
        while end_trim > start_trim and buf[end_trim - 1].strip() == "":
            end_trim -= 1
        if end_trim > start_trim:
            body = "\n".join(buf[start_trim:end_trim])
            heading = " > ".join(h for _, h in heading_stack)
            chunks.append(Chunk(
                chunk_id=f"{version}:{path}:s{len(chunks)}",
                path=path,
                version=version,
                start_line=buf_start + start_trim,
                end_line=end_line - (len(buf) - end_trim),
                heading=heading,
                text=body,
            ))
        buf = []
        buf_start = end_line + 1

    for i, line in enumerate(lines, start=1):
        if FENCE_RE.match(line.strip()):
            in_fence = not in_fence
            buf.append(line)
            continue

        if not in_fence:
            m = HEADING_RE.match(line)
            if m:
                if buf:
                    flush(i - 1)
                level = len(m.group(1))
                title = m.group(2).strip()
                heading_stack = [(lv, t) for lv, t in heading_stack if lv < level]
                heading_stack.append((level, title))
                buf_start = i
                buf.append(line)
                continue

        buf.append(line)
        if not in_fence and sum(len(x) + 1 for x in buf) >= max_chars and line.strip() == "":
            flush(i)

    if buf:
        flush(len(lines))
    return chunks


def chunk_code(text: str, path: str, version: str = "default", max_chars: int = 900) -> list[Chunk]:
    """Block-aware code/config chunker that never misreads `# comments` as Markdown headings."""
    lines = text.splitlines()
    if not lines:
        return []
    top_def_re = re.compile(r"^(?:async\s+def|def|class|export\s+(?:default\s+)?(?:function|class|const)|function)\s+([A-Za-z_][A-Za-z0-9_]*)")
    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_start = 1
    current_symbol = Path(path).name

    def flush(end_line: int) -> None:
        nonlocal buf, buf_start
        start_trim = 0
        while start_trim < len(buf) and buf[start_trim].strip() == "":
            start_trim += 1
        end_trim = len(buf)
        while end_trim > start_trim and buf[end_trim - 1].strip() == "":
            end_trim -= 1
        if end_trim > start_trim:
            chunks.append(Chunk(
                chunk_id=f"{version}:{path}:c{len(chunks)}",
                path=path,
                version=version,
                start_line=buf_start + start_trim,
                end_line=end_line - (len(buf) - end_trim),
                heading=current_symbol,
                text="\n".join(buf[start_trim:end_trim]),
            ))
        buf = []
        buf_start = end_line + 1

    for i, line in enumerate(lines, start=1):
        m = top_def_re.match(line)
        if m and buf and sum(len(x) + 1 for x in buf) >= 160:
            flush(i - 1)
            current_symbol = m.group(1)
        elif m and not buf:
            current_symbol = m.group(1)
        buf.append(line)
        if sum(len(x) + 1 for x in buf) >= max_chars and line.strip() == "":
            flush(i)

    if buf:
        flush(len(lines))
    return chunks


def load_directory(root: Path, version: str = "default", mode: str = "structure") -> list[Chunk]:
    """Load and chunk Markdown, text, Python, JS/TS, and YAML/TOML files."""
    exts = {".md", ".txt", ".py", ".ts", ".js", ".yaml", ".yml", ".toml", ".rst"}
    doc_exts = {".md", ".rst"}
    out: list[Chunk] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        if any(part in {".git", "node_modules", "__pycache__", ".venv"} for part in p.parts):
            continue
        rel = p.relative_to(root).as_posix()
        text = p.read_text(encoding="utf-8", errors="replace")
        if mode == "fixed":
            out.extend(chunk_fixed(text, rel, version=version))
        elif p.suffix.lower() in doc_exts:
            out.extend(chunk_markdown(text, rel, version=version))
        else:
            out.extend(chunk_code(text, rel, version=version))
    return out
