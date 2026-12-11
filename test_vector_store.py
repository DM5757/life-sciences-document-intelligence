from unittest.mock import Mock
from vector_store import document_exists

HASH = "7f83b1657ff1fc53b92dc18148a1d65dfc2d4b1fa3d677284addd200126d9069"


def test_document_exists():
    # Arrange: Create and configure a fake Qdrant client
    client = Mock()
    client.scroll.return_value = ([Mock()], None)

    # Act: Execute our function
    result = document_exists(client, HASH)

    # Assert: Verify the result
    assert result is True

    # Assert: Verify how Qdrant was called
    client.scroll.assert_called_once()
    kwargs = client.scroll.call_args.kwargs
    document_filter = kwargs["scroll_filter"]

    assert kwargs["collection_name"] == "medical_documents"
    assert kwargs["limit"] == 1
    assert kwargs["with_payload"] is False
    assert kwargs["with_vectors"] is False
    assert document_filter.must[0].key == "document_id"
    assert document_filter.must[0].match.value == HASH


def test_document_not_exists():
    # Arrange
    client = Mock()
    client.scroll.return_value = ([], None)

    # Act
    result = document_exists(client, HASH)

    # Assert
    assert result is False
    client.scroll.assert_called_once()