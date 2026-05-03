import argparse
import json
from pathlib import Path

from face_anon_service.model import FaceAnonModel


def main():
    parser = argparse.ArgumentParser(description="Face anonymization prototype CLI")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--degree", type=float, default=1.25)
    parser.add_argument("--seed", type=int, default=1)

    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Input image not found: {input_path}")

    model = FaceAnonModel(device=args.device)

    result = model.anonymize(
        input_path=input_path,
        output_path=output_path,
        steps=args.steps,
        degree=args.degree,
        seed=args.seed,
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

