"""AST-aware code & markdown chunking and code-aware lexical tokenization."""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path


SUPPORTED_EXTENSIONS = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".md": "markdown",
}

_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9]+")

STOPWORDS = {
    "the", "a", "an", "and", "or", "is", "are", "was", "were", "be", "to",
    "of", "in", "on", "for", "with", "as", "by", "at", "from", "that", "this",
    "it", "self", "cls", "return", "none", "true", "false", "def", "class",
    "import", "const", "let", "var", "function", "export", "async", "await",
}


@dataclass(slots=True)
class CodeChunk:
    """Represents a semantic unit (function, class, module, or section) of code/docs."""

    chunk_id: str
    file_path: str
    language: str
    symbol_name: str
    symbol_type: str
    start_line: int
    end_line: int
    signature: str
    docstring: str
    content: str
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def searchable_text(self) -> str:
        """Build rich textual representation combining symbol path, docstring, and code."""
        parts = [
            f"File: {self.file_path}",
            f"Symbol: {self.symbol_type} {self.symbol_name}",
        ]
        if self.signature:
            parts.append(f"Signature: {self.signature}")
        if self.docstring:
            parts.append(f"Summary: {self.docstring}")
        parts.append(self.content)
        return "\n".join(parts)


def tokenize_code(text: str, keep_compounds: bool = True) -> list[str]:
    """
    Tokenize source code and technical text for lexical retrieval.

    Splits snake_case, kebab-case, dot-paths, and camelCase/PascalCase identifiers
    into sub-tokens while optionally preserving normalized compound identifiers.
    """
    tokens: list[str] = []
    for raw in _TOKEN_SPLIT_RE.findall(text):
        lower_raw = raw.lower()
        sub_parts = [p.lower() for p in _CAMEL_RE.split(raw) if p]
        if keep_compounds and len(sub_parts) > 1 and lower_raw not in STOPWORDS:
            tokens.append(lower_raw)
        for part in sub_parts:
            if len(part) > 1 or part.isdigit():
                if part not in STOPWORDS:
                    tokens.append(part)
    return tokens


def _make_chunk_id(file_path: str, symbol_name: str, start_line: int) -> str:
    digest = hashlib.sha1(f"{file_path}:{symbol_name}:{start_line}".encode("utf-8")).hexdigest()[:10]
    return f"{Path(file_path).stem}:{symbol_name}:{digest}"


def _window_chunks(
    file_path: str,
    language: str,
    lines: list[str],
    max_lines: int,
    overlap: int,
    symbol_prefix: str = "module",
) -> list[CodeChunk]:
    chunks: list[CodeChunk] = []
    step = max(1, max_lines - overlap)
    total = len(lines)
    idx = 0
    part_num = 1
    while idx < total:
        end_idx = min(total, idx + max_lines)
        block = "\n".join(lines[idx:end_idx]).strip()
        if block:
            sym = f"{symbol_prefix}_part{part_num}" if total > max_lines else symbol_prefix
            chunks.append(
                CodeChunk(
                    chunk_id=_make_chunk_id(file_path, sym, idx + 1),
                    file_path=file_path,
                    language=language,
                    symbol_name=sym,
                    symbol_type="block",
                    start_line=idx + 1,
                    end_line=end_idx,
                    signature="",
                    docstring="",
                    content=block,
                )
            )
            part_num += 1
        if end_idx >= total:
            break
        idx += step
    return chunks


def _chunk_python(file_path: str, source: str, max_lines: int, overlap: int) -> list[CodeChunk]:
    lines = source.splitlines()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return _window_chunks(file_path, "python", lines, max_lines, overlap)

    chunks: list[CodeChunk] = []
    covered_lines: set[int] = set()

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = node.lineno
            end = node.end_lineno or start
            covered_lines.update(range(start, end + 1))
            doc = ast.get_docstring(node) or ""
            sig_line = lines[start - 1].strip() if start - 1 < len(lines) else ""
            block = "\n".join(lines[start - 1 : end])
            chunks.append(
                CodeChunk(
                    chunk_id=_make_chunk_id(file_path, node.name, start),
                    file_path=file_path,
                    language="python",
                    symbol_name=node.name,
                    symbol_type="async_function" if isinstance(node, ast.AsyncFunctionDef) else "function",
                    start_line=start,
                    end_line=end,
                    signature=sig_line,
                    docstring=doc,
                    content=block,
                )
            )
        elif isinstance(node, ast.ClassDef):
            class_start = node.lineno
            class_end = node.end_lineno or class_start
            covered_lines.update(range(class_start, class_end + 1))
            class_doc = ast.get_docstring(node) or ""
            methods = [m for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]

            if (class_end - class_start + 1) <= max_lines or not methods:
                block = "\n".join(lines[class_start - 1 : class_end])
                chunks.append(
                    CodeChunk(
                        chunk_id=_make_chunk_id(file_path, node.name, class_start),
                        file_path=file_path,
                        language="python",
                        symbol_name=node.name,
                        symbol_type="class",
                        start_line=class_start,
                        end_line=class_end,
                        signature=lines[class_start - 1].strip(),
                        docstring=class_doc,
                        content=block,
                    )
                )
            else:
                # Emit class header + individual methods for fine-grained retrieval
                first_method_line = methods[0].lineno
                header_block = "\n".join(lines[class_start - 1 : first_method_line - 1]).strip()
                if header_block:
                    chunks.append(
                        CodeChunk(
                            chunk_id=_make_chunk_id(file_path, f"{node.name}.__header__", class_start),
                            file_path=file_path,
                            language="python",
                            symbol_name=node.name,
                            symbol_type="class",
                            start_line=class_start,
                            end_line=first_method_line - 1,
                            signature=lines[class_start - 1].strip(),
                            docstring=class_doc,
                            content=header_block,
                        )
                    )
                for m in methods:
                    m_start = m.lineno
                    m_end = m.end_lineno or m_start
                    m_doc = ast.get_docstring(m) or ""
                    m_block = "\n".join(lines[m_start - 1 : m_end])
                    chunks.append(
                        CodeChunk(
                            chunk_id=_make_chunk_id(file_path, f"{node.name}.{m.name}", m_start),
                            file_path=file_path,
                            language="python",
                            symbol_name=f"{node.name}.{m.name}",
                            symbol_type="method",
                            start_line=m_start,
                            end_line=m_end,
                            signature=lines[m_start - 1].strip(),
                            docstring=m_doc,
                            content=m_block,
                        )
                    )

    if not chunks:
        return _window_chunks(file_path, "python", lines, max_lines, overlap)
    return chunks


_TS_DEF_RE = re.compile(
    r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?(function|class|interface|type|const)\s+([A-Za-z0-9_]+)"
)


def _chunk_ts_js(file_path: str, language: str, source: str, max_lines: int, overlap: int) -> list[CodeChunk]:
    lines = source.splitlines()
    boundaries: list[tuple[int, str, str]] = []
    for i, line in enumerate(lines):
        match = _TS_DEF_RE.match(line)
        if match:
            sym_type, sym_name = match.group(1), match.group(2)
            boundaries.append((i, sym_type, sym_name))

    if not boundaries:
        return _window_chunks(file_path, language, lines, max_lines, overlap)

    chunks: list[CodeChunk] = []
    for idx, (start_idx, sym_type, sym_name) in enumerate(boundaries):
        end_idx = boundaries[idx + 1][0] if idx + 1 < len(boundaries) else len(lines)
        block = "\n".join(lines[start_idx:end_idx]).strip()
        if not block:
            continue
        chunks.append(
            CodeChunk(
                chunk_id=_make_chunk_id(file_path, sym_name, start_idx + 1),
                file_path=file_path,
                language=language,
                symbol_name=sym_name,
                symbol_type=sym_type,
                start_line=start_idx + 1,
                end_line=end_idx,
                signature=lines[start_idx].strip(),
                docstring="",
                content=block,
            )
        )
    return chunks


def _chunk_markdown(file_path: str, source: str, max_lines: int, overlap: int) -> list[CodeChunk]:
    lines = source.splitlines()
    headings: list[tuple[int, str]] = []
    for i, line in enumerate(lines):
        if line.startswith("#"):
            title = line.lstrip("#").strip()
            if title:
                headings.append((i, title))

    if not headings:
        return _window_chunks(file_path, "markdown", lines, max_lines, overlap, symbol_prefix="doc")

    chunks: list[CodeChunk] = []
    for idx, (start_idx, title) in enumerate(headings):
        end_idx = headings[idx + 1][0] if idx + 1 < len(headings) else len(lines)
        block = "\n".join(lines[start_idx:end_idx]).strip()
        if not block:
            continue
        chunks.append(
            CodeChunk(
                chunk_id=_make_chunk_id(file_path, title.replace(" ", "_"), start_idx + 1),
                file_path=file_path,
                language="markdown",
                symbol_name=title,
                symbol_type="section",
                start_line=start_idx + 1,
                end_line=end_idx,
                signature=lines[start_idx].strip(),
                docstring="",
                content=block,
            )
        )
    return chunks


def chunk_file(file_path: str, source: str, max_lines: int = 70, overlap: int = 10) -> list[CodeChunk]:
    """Split a source file into AST/structure-aware semantic chunks."""
    ext = Path(file_path).suffix.lower()
    language = SUPPORTED_EXTENSIONS.get(ext)
    if not language or not source.strip():
        return []

    if language == "python":
        return _chunk_python(file_path, source, max_lines, overlap)
    if language in {"typescript", "javascript"}:
        return _chunk_ts_js(file_path, language, source, max_lines, overlap)
    if language == "markdown":
        return _chunk_markdown(file_path, source, max_lines, overlap)
    return []


def chunk_directory(root_dir: Path, max_lines: int = 70, overlap: int = 10) -> list[CodeChunk]:
    """Recursively scan a directory and produce AST-aware code chunks."""
    ignored = {".git", "node_modules", ".venv", "__pycache__", ".next", "dist", "build", ".index_cache"}
    chunks: list[CodeChunk] = []
    for path in sorted(root_dir.rglob("*")):
        if not path.is_file():
            continue
        if any(part in ignored for part in path.parts):
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rel = str(path.relative_to(root_dir))
        chunks.extend(chunk_file(rel, text, max_lines=max_lines, overlap=overlap))
    return chunks
