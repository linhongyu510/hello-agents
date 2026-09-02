import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

from qdrant_client.http.models import CollectionInfo


MODULE_PATH = (
    Path(__file__).parents[1] / "memory" / "storage" / "qdrant_store.py"
)
SPEC = importlib.util.spec_from_file_location("qdrant_store", MODULE_PATH)
QDRANT_STORE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(QDRANT_STORE)


class FakeQdrantClient:
    def __init__(self, collection_info):
        self.collection_info = collection_info

    def get_collection(self, collection_name):
        return self.collection_info


class QdrantVectorStoreCollectionInfoTest(unittest.TestCase):
    def test_uses_points_count_with_current_qdrant_collection_info(self):
        collection_info = CollectionInfo.model_construct(
            indexed_vectors_count=3,
            points_count=5,
            segments_count=1,
        )
        store = object.__new__(QDRANT_STORE.QdrantVectorStore)
        store.client = FakeQdrantClient(collection_info)
        store.collection_name = "memories"
        store.vector_size = 384
        store.distance = SimpleNamespace(value="Cosine")

        info = store.get_collection_info()

        self.assertEqual(5, info["vectors_count"])
        self.assertEqual(5, info["points_count"])


if __name__ == "__main__":
    unittest.main()
