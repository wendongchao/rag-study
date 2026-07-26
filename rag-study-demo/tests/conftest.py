from unittest.mock import Mock

import pytest


@pytest.fixture
def fake_vector_store() -> Mock:
    store = Mock()
    store.similarity_search_with_relevance_scores.return_value = []
    return store
