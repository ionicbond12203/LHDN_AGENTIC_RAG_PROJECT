from langchain_community.document_loaders import PyMuPDFLoader


def load_pages(path, row):
    documents = PyMuPDFLoader(path, mode="page").load()
    for doc in documents:
        # The loader counts from zero. Store physical page numbers starting at one for citations.
        doc.metadata = {**row, "page": doc.metadata["page"] + 1}
    return documents
