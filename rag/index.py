"""임베딩 모델을 불러오고, 청크의 색인을 만들어 저장하거나 읽는다."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import faiss
import numpy as np
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer

from rag.chunk import Chunk

INDEX_DIR = Path(__file__).resolve().parents[1] / "data" / "index"
BATCH_SIZE = 8


class Embedder:
    """질문과 문서를 정규화된 벡터로 바꾼다.

    encode_query와 encode_document는 모델에 저장된 프롬프트를 알아서 붙인다.
    그래서 KURE처럼 양쪽에 붙이는 모델과 Arctic처럼 질문에만 붙이는 모델을 같은 코드로 쓴다.
    """

    def __init__(self, name: str, revision: str | None = None):
        self.name = name
        self.revision = revision or latest_revision(name)
        self._model = SentenceTransformer(name, revision=self.revision)

    @property
    def prompts(self) -> dict:
        return dict(self._model.prompts)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return normalize(self._model.encode_document(texts, batch_size=BATCH_SIZE, show_progress_bar=True))

    def embed_query(self, text: str) -> np.ndarray:
        return normalize(self._model.encode_query([text]))

    def count_tokens(self, texts: list[str]) -> list[int]:
        return [len(ids) for ids in self._model.tokenizer(texts)["input_ids"]]


def normalize(vectors) -> np.ndarray:
    """벡터의 길이를 1로 맞춘다.

    모델이 16비트로 계산하면 모델 안의 정규화는 약 0.1% 어긋난다. 그래서 float32로 바꾼 뒤 직접 한다.
    """
    # 복사본을 만들어 받은 배열을 바꾸지 않는다. FAISS는 float32만 받는다.
    result = np.array(vectors, dtype=np.float32, order="C")
    faiss.normalize_L2(result)
    return result


def latest_revision(name: str) -> str:
    """모델 저장소의 현재 버전을 고정된 커밋 ID로 바꾼다. 인터넷이 없으면 내려받아 둔 버전을 쓴다."""
    # 캐시 경로가 .../snapshots/<커밋 ID>/config.json 형식이다.
    return Path(hf_hub_download(name, "config.json")).parent.name


@dataclass(frozen=True)
class Index:
    vectors: faiss.IndexFlatIP
    chunks: list[Chunk]
    meta: dict


def index_path(model: str, base: Path = INDEX_DIR) -> Path:
    return base / model.replace("/", "--")


def build_index(chunks: list[Chunk], embedder: Embedder) -> Index:
    vectors = embedder.embed_documents([chunk.text for chunk in chunks])
    # 정규화한 벡터의 내적은 코사인 유사도와 같다.
    flat = faiss.IndexFlatIP(vectors.shape[1])
    flat.add(vectors)
    meta = {
        "model": embedder.name,
        "revision": embedder.revision,
        "prompts": embedder.prompts,
        "dimension": vectors.shape[1],
        "chunk_count": len(chunks),
    }
    return Index(flat, chunks, meta)


def save_index(index: Index, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    # faiss.write_index는 Windows에서 한글이 든 경로를 열지 못할 수 있어, 바이트로 바꿔 파이썬으로 저장한다.
    (folder / "index.faiss").write_bytes(faiss.serialize_index(index.vectors).tobytes())
    lines = [json.dumps(asdict(chunk), ensure_ascii=False) for chunk in index.chunks]
    (folder / "chunks.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (folder / "meta.json").write_text(
        json.dumps(index.meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def load_index(folder: Path) -> Index:
    if not (folder / "meta.json").exists():
        raise FileNotFoundError("색인이 없습니다. 먼저 python -m rag.ingest를 실행하세요.")
    data = np.frombuffer((folder / "index.faiss").read_bytes(), dtype=np.uint8)
    # splitlines()는 본문 속 특수 줄바꿈 문자에서도 잘라서 쓰지 않는다.
    lines = (folder / "chunks.jsonl").read_text(encoding="utf-8").strip().split("\n")
    return Index(
        vectors=faiss.deserialize_index(data),
        chunks=[Chunk(**json.loads(line)) for line in lines],
        meta=json.loads((folder / "meta.json").read_text(encoding="utf-8")),
    )
