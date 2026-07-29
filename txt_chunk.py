import json
import re
from pathlib import Path


class TxtProcessor:

    def __init__(
        self,
        input_file: str,
        output_file: str = "chunks.jsonl",
        preview_file: str = "chunks_preview.txt",
    ):
        self.input_file = input_file
        self.output_file = output_file
        self.preview_file = preview_file

    def normalize_text(self, text: str) -> str:
        """文本清洗"""
        text = text.replace("\u3000", " ")
        text = text.replace("\r\n", "\n")
        text = re.sub(r"[ \t]+", " ", text)
        return text.strip()

    def split_by_blankline(self):
        """按空行切分"""

        with open(self.input_file, "r", encoding="utf-8") as f:
            text = f.read()

        text = self.normalize_text(text)

        paragraphs = re.split(r"\n\s*\n+", text)

        chunks = []

        for idx, paragraph in enumerate(paragraphs, start=1):

            paragraph = paragraph.strip()

            if not paragraph:
                continue

            chunks.append(
                {
                    "id": f"chunk-{idx:04d}",
                    "content": paragraph,
                    "metadata": {
                        "source": Path(self.input_file).name,
                        "chunk_index": idx,
                        "char_count": len(paragraph),
                    },
                }
            )

        return chunks

    def save_jsonl(self, chunks):

        with open(self.output_file, "w", encoding="utf-8") as f:

            for chunk in chunks:

                f.write(
                    json.dumps(
                        chunk,
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    def process(self):
        """
        TXT处理统一接口
        """

        chunks = self.split_by_blankline()

        self.save_jsonl(chunks)

        print(f"共切分 {len(chunks)} 个 Chunk")
        print(f"JSONL：{self.output_file}")

        return chunks

if __name__ == "__main__":

    processor = TxtProcessor(
        input_file="Document/novel.txt",
        output_file="Chunks/novel_chunks.jsonl",
    )

    chunks = processor.process()