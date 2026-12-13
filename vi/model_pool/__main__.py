"""python -m vi.model_pool predict|score --help"""
import argparse
import json
from .contracts import DATA, models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    predict = commands.add_parser("predict", help="Never reads gold")
    predict.add_argument("--model", choices=sorted(models()), required=True)
    predict.add_argument("--inputs", default=str(DATA / "select.inputs.jsonl"))
    predict.add_argument("--output", required=True)
    predict.add_argument("--split", choices=("select", "dev"), default="select")
    predict.add_argument("--limit", type=int, default=6, help="0=full; default first six inputs")
    predict.add_argument("--local-model")
    predict.add_argument("--device", default="cpu")
    predict.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    predict.add_argument("--threads", type=int, default=2)
    score = commands.add_parser("score")
    score.add_argument("--run", required=True)
    score.add_argument("--gold", default=str(DATA / "select.gold.jsonl"))
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "predict":
        from .predict import predict
        result = predict(**args)
        print(json.dumps({"status": result["status"], "n": result["n"], "timing": result["timing"]}))
    else:
        from .evaluate import evaluate
        result = evaluate(**args)
        print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
