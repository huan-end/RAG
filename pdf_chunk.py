import json
import re
from pathlib import Path
from typing import Any, Optional

import fitz
class PdfProcessor:
    """
    PDF 章节结构切分器。

    处理流程：
    1. 从 PDF 中按文本块提取内容
    2. 识别文档标题、章标题、小节标题
    3. 构建“章 → 小节 → 正文”结构
    4. 按小节生成 Chunk
    5. 小节过长时，在小节内部按句子二次切分
    6. 输出 JSONL 和 TXT 预览文件
    """

    CHAPTER_PATTERN = re.compile(
        r"^\s*第[一二三四五六七八九十百千万零〇\d]+章"
        r"(?:\s+|[：:、.．]*)?.*$"
    )

    SECTION_PATTERNS = [
        # 第一节 适用范围
        re.compile(
            r"^\s*第[一二三四五六七八九十百千万零〇\d]+节"
            r"(?:\s+|[：:、.．]*)?.*$"
        ),

        # 一、适用范围
        re.compile(
            r"^\s*[一二三四五六七八九十百千万]+[、.．]\s*\S+.*$"
        ),

        # （一）适用范围
        re.compile(
            r"^\s*[（(][一二三四五六七八九十百千万\d]+[）)]"
            r"\s*\S+.*$"
        ),

        # 1. 适用范围 / 1、适用范围
        re.compile(
            r"^\s*\d+[、.．]\s*\S+.*$"
        ),
    ]

    ARTICLE_PATTERN = re.compile(
        r"^\s*第[一二三四五六七八九十百千万零〇\d]+条"
        r"(?:\s+|[：:、.．]*)?.*$"
    )

    def __init__(
        self,
        input_file: str,
        output_file: str = "pdf_section_chunks.jsonl",
        preview_file: str = "pdf_section_chunks_preview.txt",
        max_chunk_size: int = 800,
        min_chunk_size: int = 100,
        chunk_overlap: int = 120,
        id_prefix: str = "section",
        use_article_as_section: bool = False,
    ) -> None:
        self.input_path = Path(input_file)
        self.output_path = Path(output_file)
        self.preview_path = Path(preview_file)

        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.chunk_overlap = chunk_overlap
        self.id_prefix = id_prefix

        # True：将“第一条、第二条”也视为小节标题
        # False：条款保留在当前小节正文内部
        self.use_article_as_section = use_article_as_section

        self.document_title = self.input_path.stem

        self._validate_parameters()

    def _validate_parameters(self) -> None:
        if not self.input_path.exists():
            raise FileNotFoundError(
                f"未找到 PDF 文件：{self.input_path}"
            )

        if self.input_path.suffix.lower() != ".pdf":
            raise ValueError(
                f"输入文件必须是 PDF：{self.input_path}"
            )

        if self.max_chunk_size <= 0:
            raise ValueError("max_chunk_size 必须大于 0")

        if self.min_chunk_size < 0:
            raise ValueError("min_chunk_size 不能小于 0")

        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap 不能小于 0")

        if self.chunk_overlap >= self.max_chunk_size:
            raise ValueError(
                "chunk_overlap 必须小于 max_chunk_size"
            )

    @staticmethod
    def normalize_text(text: str) -> str:
        """清理文本中的特殊空格和多余空白。"""

        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")
        text = text.replace("\u3000", " ")
        text = text.replace("\xa0", " ")

        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r" *\n *", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()

    @classmethod
    def is_chapter_title(cls, text: str) -> bool:
        """判断是否为章标题。"""

        return bool(cls.CHAPTER_PATTERN.match(text.strip()))

    def is_section_title(self, text: str) -> bool:
        """
        判断是否为小节标题。

        默认支持：
        第一节
        一、
        （一）
        1.
        """

        text = text.strip()

        for pattern in self.SECTION_PATTERNS:
            if pattern.match(text):
                return True

        if (
            self.use_article_as_section
            and self.ARTICLE_PATTERN.match(text)
        ):
            return True

        return False

    @classmethod
    def is_article_title(cls, text: str) -> bool:
        """判断是否为条款标题。"""

        return bool(cls.ARTICLE_PATTERN.match(text.strip()))

    @staticmethod
    def join_pdf_lines(lines: list[str]) -> str:
        """
        合并同一个 PDF 文本块中的错误换行。

        中文行之间直接拼接；
        英文单词之间保留空格。
        """

        result = ""

        for line in lines:
            line = line.strip()

            if not line:
                continue

            if not result:
                result = line
                continue

            if (
                re.search(r"[A-Za-z0-9]$", result)
                and re.match(r"^[A-Za-z0-9]", line)
            ):
                result += " " + line
            else:
                result += line

        return result.strip()

    def extract_blocks(self) -> list[dict[str, Any]]:
        """
        从 PDF 中按文本块提取内容。

        相比 page.get_text("text")，
        使用 blocks 更容易保留标题与正文之间的结构。
        """

        blocks: list[dict[str, Any]] = []
        global_index = 1

        with fitz.open(self.input_path) as document:
            for page_number, page in enumerate(
                document,
                start=1,
            ):
                page_blocks = page.get_text(
                    "blocks",
                    sort=True,
                )

                for block in page_blocks:
                    # PyMuPDF blocks：
                    # x0, y0, x1, y1, text, block_no, block_type
                    if len(block) < 7:
                        continue

                    block_type = block[6]

                    # 只处理文本块
                    if block_type != 0:
                        continue

                    raw_text = block[4]
                    raw_text = self.normalize_text(raw_text)

                    if not raw_text:
                        continue

                    lines = [
                        line.strip()
                        for line in raw_text.split("\n")
                        if line.strip()
                    ]

                    if not lines:
                        continue

                    # 标题必须单独保留，不能与下一行直接合并
                    for line in lines:
                        line = self.normalize_text(line)

                        if not line:
                            continue

                        blocks.append(
                            {
                                "index": global_index,
                                "page": page_number,
                                "text": line,
                                "x0": block[0],
                                "y0": block[1],
                                "x1": block[2],
                                "y1": block[3],
                            }
                        )

                        global_index += 1

        return blocks

    def detect_document_title(
        self,
        blocks: list[dict[str, Any]],
    ) -> str:
        """
        将第一章之前的第一个有效文本作为文档标题。

        如果无法识别，则使用 PDF 文件名。
        """

        for block in blocks:
            text = block["text"]

            if self.is_chapter_title(text):
                break

            if (
                text
                and not self.is_section_title(text)
                and not self.is_article_title(text)
            ):
                return text

        return self.input_path.stem

    def build_section_structure(
        self,
        blocks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        构建“章 → 小节 → 正文”结构。

        每个小节形成一个结构化单元：

        {
            "chapter_title": "第一章 总则",
            "section_title": "第一节 适用范围",
            "paragraphs": [...],
            "start_page": 1,
            "end_page": 2
        }
        """

        sections: list[dict[str, Any]] = []

        current_chapter: Optional[str] = None
        current_chapter_page: Optional[int] = None
        current_section: Optional[dict[str, Any]] = None

        preface_paragraphs: list[str] = []
        preface_start_page: Optional[int] = None
        preface_end_page: Optional[int] = None

        for block in blocks:
            text = block["text"]
            page = block["page"]

            # 跳过已识别的文档标题
            if (
                text == self.document_title
                and current_chapter is None
                and current_section is None
            ):
                continue

            # 识别章标题
            if self.is_chapter_title(text):
                if current_section is not None:
                    sections.append(current_section)
                    current_section = None

                current_chapter = text
                current_chapter_page = page
                continue

            # 识别小节标题
            if self.is_section_title(text):
                if current_section is not None:
                    sections.append(current_section)

                current_section = {
                    "chapter_title": (
                        current_chapter or "未识别章节"
                    ),
                    "section_title": text,
                    "paragraphs": [],
                    "start_page": page,
                    "end_page": page,
                    "chapter_page": current_chapter_page,
                }
                continue

            # 普通正文
            if current_section is not None:
                current_section["paragraphs"].append(text)
                current_section["end_page"] = page
                continue

            # 有章标题但没有小节标题的正文
            if current_chapter is not None:
                current_section = {
                    "chapter_title": current_chapter,
                    "section_title": "章节前置内容",
                    "paragraphs": [text],
                    "start_page": page,
                    "end_page": page,
                    "chapter_page": current_chapter_page,
                }
                continue

            # 第一章之前的前置信息
            preface_paragraphs.append(text)

            if preface_start_page is None:
                preface_start_page = page

            preface_end_page = page

        if current_section is not None:
            sections.append(current_section)

        if preface_paragraphs:
            sections.insert(
                0,
                {
                    "chapter_title": "文档前置信息",
                    "section_title": "前置信息",
                    "paragraphs": preface_paragraphs,
                    "start_page": preface_start_page,
                    "end_page": preface_end_page,
                    "chapter_page": preface_start_page,
                },
            )

        return sections

    @staticmethod
    def split_sentences(text: str) -> list[str]:
        """按照中英文句末标点切分句子。"""

        sentences = re.split(
            r"(?<=[。！？；!?;])",
            text,
        )

        return [
            sentence.strip()
            for sentence in sentences
            if sentence.strip()
        ]

    def sliding_split(self, text: str) -> list[str]:
        """超长单句使用滑动窗口切分。"""

        chunks: list[str] = []
        start = 0
        text_length = len(text)

        while start < text_length:
            end = min(
                start + self.max_chunk_size,
                text_length,
            )

            chunk = text[start:end].strip()

            if chunk:
                chunks.append(chunk)

            if end >= text_length:
                break

            start = max(
                end - self.chunk_overlap,
                start + 1,
            )

        return chunks

    def split_long_section(self, text: str) -> list[str]:
        """
        对超长小节正文进行句子级切分。

        小节标题不会参与长度计算，
        生成 Chunk 时会重新添加标题。
        """

        text = self.normalize_text(text)

        if not text:
            return [""]

        if len(text) <= self.max_chunk_size:
            return [text]

        sentences = self.split_sentences(text)

        chunks: list[str] = []
        current = ""

        for sentence in sentences:
            if len(sentence) > self.max_chunk_size:
                if current:
                    chunks.append(current.strip())
                    current = ""

                chunks.extend(
                    self.sliding_split(sentence)
                )
                continue

            candidate = (
                current + sentence
                if current
                else sentence
            )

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

    def merge_small_chunks(
        self,
        chunks: list[str],
    ) -> list[str]:
        """合并同一小节中过短的子 Chunk。"""

        if not chunks:
            return []

        merged: list[str] = []
        buffer = chunks[0]

        for chunk in chunks[1:]:
            candidate = buffer + chunk

            if (
                len(buffer) < self.min_chunk_size
                and len(candidate) <= self.max_chunk_size
            ):
                buffer = candidate
            else:
                merged.append(buffer)
                buffer = chunk

        if buffer:
            if (
                merged
                and len(buffer) < self.min_chunk_size
                and len(merged[-1]) + len(buffer)
                <= self.max_chunk_size
            ):
                merged[-1] += buffer
            else:
                merged.append(buffer)

        return merged

    def create_chunks(
        self,
        sections: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """按照小节生成最终知识库 Chunk。"""

        results: list[dict[str, Any]] = []
        global_chunk_index = 1

        for section_index, section in enumerate(
            sections,
            start=1,
        ):
            chapter_title = section["chapter_title"]
            section_title = section["section_title"]

            body = "\n".join(
                section["paragraphs"]
            ).strip()

            body_chunks = self.split_long_section(body)
            body_chunks = self.merge_small_chunks(body_chunks)

            total_sub_chunks = len(body_chunks)

            for local_chunk_index, body_chunk in enumerate(
                body_chunks,
                start=1,
            ):
                header_parts = [
                    f"# {self.document_title}",
                    f"## {chapter_title}",
                    f"### {section_title}",
                ]

                if total_sub_chunks > 1:
                    header_parts.append(
                        f"#### 第 {local_chunk_index}/"
                        f"{total_sub_chunks} 部分"
                    )

                header = "\n".join(header_parts)

                content = (
                    f"{header}\n\n{body_chunk}".strip()
                    if body_chunk
                    else header
                )

                result = {
                    "id": (
                        f"{self.id_prefix}-"
                        f"{global_chunk_index:04d}"
                    ),
                    "content": content,
                    "metadata": {
                        "source": self.input_path.name,
                        "file_type": "pdf",
                        "document_title": self.document_title,
                        "chapter_title": chapter_title,
                        "section_title": section_title,
                        "section_index": section_index,
                        "sub_chunk_index": local_chunk_index,
                        "total_sub_chunks": total_sub_chunks,
                        "start_page": section["start_page"],
                        "end_page": section["end_page"],
                        "body_char_count": len(body_chunk),
                        "content_char_count": len(content),
                    },
                }

                results.append(result)
                global_chunk_index += 1

        return results

    def save_jsonl(
        self,
        chunks: list[dict[str, Any]],
    ) -> None:
        """保存 JSONL。"""

        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with self.output_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            for chunk in chunks:
                file.write(
                    json.dumps(
                        chunk,
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    def process(self) -> list[dict[str, Any]]:
        """执行完整切分流程。"""

        blocks = self.extract_blocks()

        self.document_title = self.detect_document_title(
            blocks
        )

        sections = self.build_section_structure(
            blocks
        )

        chunks = self.create_chunks(
            sections
        )

        self.save_jsonl(chunks)

        print(f"PDF 文件：{self.input_path}")
        print(f"文档标题：{self.document_title}")
        print(f"提取文本块数：{len(blocks)}")
        print(f"识别小节数：{len(sections)}")
        print(f"生成 Chunk 数：{len(chunks)}")
        print(f"JSONL 文件：{self.output_path}")

        return chunks


if __name__ == "__main__":
    processor = PdfProcessor(
        input_file="Document/money.pdf",
        output_file="Chunks/money_chunks.jsonl",
        # 小节正文最大字符数
        max_chunk_size=500,

        # 过短子块合并阈值
        min_chunk_size=100,

        # 超长小节二次切分时的重叠字符数
        chunk_overlap=60,

        id_prefix="chunk",

        # False：
        # “第一条”保留在当前小节正文中
        #
        # True：
        # 将“第一条、第二条”也当成小节边界
        use_article_as_section=False,
    )
    processor.process()