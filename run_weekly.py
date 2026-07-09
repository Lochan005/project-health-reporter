"""Entry point: parse -> metrics -> orchestrator -> report, for every file in data/."""

import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-date")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()
    raise NotImplementedError


if __name__ == "__main__":
    main()
