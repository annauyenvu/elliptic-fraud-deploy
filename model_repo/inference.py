import argparse, json
from src.elliptic_fraud.predictor import FraudPredictor

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-features", type=int, default=4)
    ap.add_argument("--model-type", type=str, default="mlp", choices=["mlp","graphsage"])
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--input-json", type=str, required=True)
    args = ap.parse_args()

    with open(args.input_json, "r") as f:
        payload = json.load(f)
    pred = FraudPredictor(default_in_features=args.in_features, model_type=args.model_type, ckpt_path=args.ckpt)
    out = pred.predict(payload)
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
