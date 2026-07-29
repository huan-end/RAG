from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from docx import Document


class DocProcessor:
    """DOCX 文档解析与知识库 Chunk 构建类。"""

    DEFAULT_HEADING_PATTERNS = [
        (1, re.compile(r"^\s*[一二三四五六七八九十百]+[.、．]\s*\S+")),
        (2, re.compile(r"^\s*\d+[.、．]\s*\S+")),
        (3, re.compile(r"^\s*[（(]\d+[）)]\s*\S+")),
        (4, re.compile(r"^\s*[①②③④⑤⑥⑦⑧⑨⑩]\s*\S+")),
    ]

    def __init__(
        self,
        input_file: str,
        output_file: str = "mtd_chunks.jsonl",
        max_chunk_size: int = 500,
        min_chunk_size: int = 200,
        chunk_overlap: int = 120,
        id_prefix: str = "mtd",
        heading_patterns: list[tuple[int, re.Pattern[str]]] | None = None,
    ) -> None:
        self.input_file = Path(input_file)
        self.output_file = Path(output_file)
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.chunk_overlap = chunk_overlap
        self.id_prefix = id_prefix
        self.heading_patterns = heading_patterns or self.DEFAULT_HEADING_PATTERNS

        self._validate_config()

    def _validate_config(self) -> None:
        if self.input_file.suffix.lower() != ".docx":
            raise ValueError("当前 DocProcessor 仅支持 .docx 文件。")
        if not self.input_file.exists():
            raise FileNotFoundError(f"输入文件不存在：{self.input_file}")
        if self.max_chunk_size <= 0:
            raise ValueError("max_chunk_size 必须大于 0。")
        if self.min_chunk_size < 0:
            raise ValueError("min_chunk_size 不能小于 0。")
        if self.min_chunk_size > self.max_chunk_size:
            raise ValueError("min_chunk_size 不能大于 max_chunk_size。")
        if not 0 <= self.chunk_overlap < self.max_chunk_size:
            raise ValueError("chunk_overlap 必须大于等于 0 且小于 max_chunk_size。")

    @staticmethod
    def normalize_text(text: str) -> str:
        """清理段落中的全角空格、重复空白和多余换行。"""
        text = text.replace("\u3000", " ")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\s*\n\s*", "\n", text)
        return text.strip()

    def detect_heading_level(self, text: str, style_name: str = "") -> int | None:
        """根据 Word 标题样式和编号格式识别标题层级。"""
        style_match = re.search(
            r"(?:heading|标题)\s*(\d+)",
            style_name.lower(),
        )
        if style_match:
            return int(style_match.group(1))

        for level, pattern in self.heading_patterns:
            if pattern.match(text):
                return level
        return None

    def extract_blocks(self) -> list[dict[str, Any]]:
        """读取 DOCX 中的有效段落并识别标题层级。"""
        document = Document(str(self.input_file))
        blocks: list[dict[str, Any]] = []

        for index, paragraph in enumerate(document.paragraphs):
            text = self.normalize_text(paragraph.text)
            if not text:
                continue

            style_name = paragraph.style.name if paragraph.style else ""
            blocks.append(
                {
                    "index": index,
                    "text": text,
                    "style": style_name,
                    "heading_level": self.detect_heading_level(text, style_name),
                }
            )
        return blocks

    @staticmethod
    def build_sections(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """按照标题层级将段落组织为章节语义单元。"""
        sections: list[dict[str, Any]] = []
        heading_stack: dict[int, str] = {}
        current_section: dict[str, Any] | None = None

        for block in blocks:
            text = block["text"]
            heading_level = block["heading_level"]

            if heading_level is not None:
                heading_stack = {
                    level: title
                    for level, title in heading_stack.items()
                    if level < heading_level
                }
                heading_stack[heading_level] = text

                if current_section is not None:
                    sections.append(current_section)

                current_section = {
                    "title": text,
                    "heading_level": heading_level,
                    "title_path": [
                        heading_stack[level]
                        for level in sorted(heading_stack)
                    ],
                    "paragraphs": [],
                }
                continue

            if current_section is None:
                current_section = {
                    "title": "文档前置信息",
                    "heading_level": 0,
                    "title_path": ["文档前置信息"],
                    "paragraphs": [],
                }

            current_section["paragraphs"].append(text)

        if current_section is not None:
            sections.append(current_section)
        return sections

    @staticmethod
    def split_sentences(text: str) -> list[str]:
        """按照常见中文句末标点切分句子。"""
        return [
            part.strip()
            for part in re.split(r"(?<=[。！？；])", text)
            if part.strip()
        ]

    @staticmethod
    def sliding_split(text: str, max_size: int, overlap: int) -> list[str]:
        """对超长单句进行滑动窗口硬切分。"""
        chunks: list[str] = []
        start = 0

        while start < len(text):
            end = min(start + max_size, len(text))
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)

        return chunks

    def split_text_with_overlap(self, text: str) -> list[str]:
        """按句子聚合正文，并在相邻 Chunk 之间保留重叠内容。"""
        text = self.normalize_text(text)
        if not text:
            return []
        if len(text) <= self.max_chunk_size:
            return [text]

        chunks: list[str] = []
        current = ""

        for sentence in self.split_sentences(text):
            if len(sentence) > self.max_chunk_size:
                if current:
                    chunks.append(current.strip())
                    current = ""
                chunks.extend(
                    self.sliding_split(
                        sentence,
                        self.max_chunk_size,
                        self.chunk_overlap,
                    )
                )
                continue

            candidate = current + sentence if current else sentence
            if len(candidate) <= self.max_chunk_size:
                current = candidate
                continue

            if current:
                chunks.append(current.strip())

            previous_tail = (
                current[-self.chunk_overlap:]
                if self.chunk_overlap > 0
                else ""
            )
            current = previous_tail + sentence

            if len(current) > self.max_chunk_size:
                current = current[-self.max_chunk_size:]

        if current:
            chunks.append(current.strip())
        return chunks

    def merge_small_chunks(self, chunks: list[str]) -> list[str]:
        """在不超过最大长度的前提下合并过短 Chunk。"""
        if not chunks:
            return []

        merged: list[str] = []
        buffer = chunks[0]

        for chunk in chunks[1:]:
            if (
                len(buffer) < self.min_chunk_size
                and len(buffer) + len(chunk) <= self.max_chunk_size
            ):
                buffer += chunk
            else:
                merged.append(buffer)
                buffer = chunk

        if (
            merged
            and len(buffer) < self.min_chunk_size
            and len(merged[-1]) + len(buffer) <= self.max_chunk_size
        ):
            merged[-1] += buffer
        elif buffer:
            merged.append(buffer)

        return merged

    def create_chunks(
        self,
        sections: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """将章节转换为带 Metadata 的知识库 Chunk。"""
        results: list[dict[str, Any]] = []
        global_chunk_index = 1

        for section_index, section in enumerate(sections, start=1):
            title_path = section["title_path"]
            header = "\n".join(
                f"{'#' * level} {title}"
                for level, title in enumerate(title_path, start=1)
            )
            body = "\n".join(section["paragraphs"]).strip()
            if not body:
                continue

            body_chunks = self.merge_small_chunks(
                self.split_text_with_overlap(body)
            )

            for local_index, body_chunk in enumerate(body_chunks, start=1):
                content = f"{header}\n\n{body_chunk}".strip()
                results.append(
                    {
                        "id": f"{self.id_prefix}-{global_chunk_index:04d}",
                        "content": content,
                        "metadata": {
                            "source": self.input_file.name,
                            "section_index": section_index,
                            "chunk_index": local_index,
                            "heading_level": section["heading_level"],
                            "title": section["title"],
                            "title_path": title_path,
                            "body_char_count": len(body_chunk),
                            "content_char_count": len(content),
                        },
                    }
                )
                global_chunk_index += 1

        return results

    @staticmethod
    def save_jsonl(chunks: list[dict[str, Any]], output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as file:
            for chunk in chunks:
                file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    def process(self, save_files: bool = True) -> list[dict[str, Any]]:
        """执行完整 DOCX 解析、章节构建、切分和输出流程。"""
        blocks = self.extract_blocks()
        sections = self.build_sections(blocks)
        chunks = self.create_chunks(sections)

        if save_files:
            self.save_jsonl(chunks, self.output_file)

        print(f"输入文件：{self.input_file}")
        print(f"原始有效段落数：{len(blocks)}")
        print(f"识别章节数：{len(sections)}")
        print(f"生成 Chunk 数：{len(chunks)}")
        if save_files:
            print(f"JSONL 文件：{self.output_file}")

        return chunks


if __name__ == "__main__":
    processor = DocProcessor(
        input_file="Document/mtd.docx",
        output_file="Chunks/mtd_chunks.jsonl",
        max_chunk_size=500,
        min_chunk_size=200,
        chunk_overlap=120,
        id_prefix="chunk",
    )
    processor.process()
