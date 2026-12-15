from document_identity import calculate_document_id


def test_length():
    document_id = calculate_document_id(b"medical research")
    assert len(document_id) == 64
    int(document_id, 16)


def test_identical_content():
    first = calculate_document_id(b"medical research")
    second = calculate_document_id(b"medical research")
    assert first == second


def test_different():
    first = calculate_document_id(b"medical research")
    second = calculate_document_id(b"sports betting")
    assert first != second
