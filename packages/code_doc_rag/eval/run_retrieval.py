"""Run the retrieval eval as a script (same as ``code-doc-rag eval retrieval``).

A thin wrapper; the logic lives in `code_doc_rag.eval_retrieval` so it can be imported and tested.
"""

import sys

from code_doc_rag.cli import main

if __name__ == "__main__":
    main(["eval", "retrieval", *sys.argv[1:]])
