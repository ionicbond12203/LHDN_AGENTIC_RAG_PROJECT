"""Build the demo index from the six reviewed English PDF editions."""
import argparse

from lhdn_rag.ingestion.pipeline import build_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true")
    build_index(parser.parse_args().rebuild)


if __name__ == "__main__":
    main()
