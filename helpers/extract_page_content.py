from itertools import chain

def extract_page_content(docs):
    if any(isinstance(doc, list) for doc in docs):
        docs = list(chain.from_iterable(docs))

    return "\n".join(doc.page_content if hasattr(doc, "page_content") else str(doc) for doc in docs)