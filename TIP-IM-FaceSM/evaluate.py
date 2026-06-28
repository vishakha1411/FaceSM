import argparse
import json
import os

import numpy as np
import pandas as pd
from deepface import DeepFace


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate vanilla TIP-IM and TIP-IM + FaceSM attack outputs."
    )
    parser.add_argument("--csv_path", type=str, default="./pairs.csv")
    parser.add_argument("--threshold_path", type=str, required=True)
    parser.add_argument("--img_dir", type=str, required=True)
    parser.add_argument("--dataset_col", type=str, default="dataset")
    parser.add_argument(
        "--victim_models",
        nargs="+",
        default=["VGG-Face", "Facenet512"],
        help="DeepFace victim models to evaluate.",
    )
    parser.add_argument(
        "--attack_types",
        nargs="+",
        default=["impersonation_attack"],
        choices=["impersonation_attack", "dodging_attack"],
    )
    parser.add_argument("--vanilla_col", type=str, default="tipim_attack_path")
    parser.add_argument("--facesm_col", type=str, default="tipim_attack_facesm")
    parser.add_argument(
        "--save_csv",
        type=str,
        default=None,
        help="Where to save the annotated CSV. Defaults to overwriting --csv_path.",
    )
    return parser.parse_args()


def load_thresholds(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_threshold(thresholds, model_name, dataset_key):
    try:
        return thresholds[model_name][dataset_key]["threshold"]
    except KeyError as exc:
        model_datasets = thresholds.get(model_name, {})
        raise KeyError(
            f"No threshold for model='{model_name}', dataset='{dataset_key}'. "
            f"Available datasets for this model: {list(model_datasets.keys())}"
        ) from exc


def resolve_image_path(path_value, img_dir, dataset_key=None):
    path_value = str(path_value).strip()
    candidates = []
    normalized = path_value.replace("\\", "/")
    parts = [part for part in normalized.split("/") if part]
    basename = parts[-1] if parts else path_value
    last_two = os.path.join(parts[-2], parts[-1]) if len(parts) >= 2 else basename

    if os.path.isabs(path_value):
        candidates.append(path_value)
    else:
        candidates.append(path_value)

    candidates.append(os.path.join(img_dir, path_value))
    candidates.append(os.path.join(img_dir, last_two))
    candidates.append(os.path.join(img_dir, basename))
    if dataset_key:
        candidates.append(os.path.join(img_dir, dataset_key, path_value))
        candidates.append(os.path.join(img_dir, dataset_key, last_two))
        candidates.append(os.path.join(img_dir, dataset_key, basename))

    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate

    # Return the most likely path so the error message is useful.
    if not os.path.isabs(path_value):
        return os.path.join(img_dir, path_value)
    return path_value


def get_embedding(img_path, model_name):
    result = DeepFace.represent(
        img_path=img_path,
        model_name=model_name,
        enforce_detection=False,
        detector_backend="skip",
    )
    return np.array(result[0]["embedding"])


def cosine_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def clean_model_name(model_name):
    return model_name.replace("-", "").replace(" ", "")


def evaluate_attack_column(
    subset,
    adv_col,
    attack_type,
    model_name,
    threshold,
    src_embeds,
    tgt_embeds,
):
    breaches, impacts, s_clean_list, s_adv_list = [], [], [], []

    for idx, row in subset.iterrows():
        adv_path = row.get(adv_col, "")
        if pd.isna(adv_path) or str(adv_path).strip() == "":
            breaches.append(np.nan)
            impacts.append(np.nan)
            s_clean_list.append(np.nan)
            s_adv_list.append(np.nan)
            continue

        try:
            adv_emb = get_embedding(str(adv_path), model_name)
            s_clean = cosine_sim(src_embeds[idx], tgt_embeds[idx])
            s_adv = cosine_sim(adv_emb, tgt_embeds[idx])

            if attack_type == "impersonation_attack":
                breach = int(s_adv >= threshold)
                impact = s_adv - s_clean
            else:
                breach = int(s_adv < threshold)
                impact = s_clean - s_adv

            breaches.append(breach)
            impacts.append(impact)
            s_clean_list.append(s_clean)
            s_adv_list.append(s_adv)
        except Exception as exc:
            print(f"    row {idx} failed for {adv_col}: {exc}")
            breaches.append(np.nan)
            impacts.append(np.nan)
            s_clean_list.append(np.nan)
            s_adv_list.append(np.nan)

    return breaches, impacts, s_clean_list, s_adv_list


def nanmean_percent(values):
    if np.all(pd.isna(values)):
        return np.nan
    return round(np.nanmean(values) * 100, 2)


def nanmean_round(values, ndigits=4):
    if np.all(pd.isna(values)):
        return np.nan
    return round(np.nanmean(values), ndigits)


def nanmean_delta(after_values, before_values, scale=1.0, ndigits=4):
    if np.all(pd.isna(after_values)) or np.all(pd.isna(before_values)):
        return np.nan
    return round((np.nanmean(after_values) - np.nanmean(before_values)) * scale, ndigits)


def main():
    args = parse_args()
    thresholds = load_thresholds(args.threshold_path)
    df = pd.read_csv(args.csv_path)

    print(f"Loaded {len(df)} rows from {args.csv_path}")

    datasets = sorted(df[args.dataset_col].dropna().unique())
    print(f"Datasets found: {datasets}")
    print(f"Attack types requested: {args.attack_types}")

    for col in [args.vanilla_col, args.facesm_col]:
        if col in df.columns:
            print(f"  {col}: {df[col].notna().sum()} / {len(df)} filled")
        else:
            print(f"  {col}: missing")

    all_results = {}

    for attack_type in args.attack_types:
        for dataset_key in datasets:
            subset = df[
                (df["attack_type"].str.strip().str.lower() == attack_type)
                & (df[args.dataset_col] == dataset_key)
            ].copy()

            if len(subset) == 0:
                continue

            print("\n" + "=" * 70)
            print(
                f"Dataset: {dataset_key} | Attack: {attack_type.upper()} | "
                f"{len(subset)} pairs"
            )

            for model_name in args.victim_models:
                try:
                    threshold = get_threshold(thresholds, model_name, dataset_key)
                except KeyError as exc:
                    print(f"  Skipping {model_name}: {exc}")
                    continue

                print(f"\n  Victim: {model_name} | threshold: {threshold}")

                src_embeds, tgt_embeds = {}, {}
                for idx, row in subset.iterrows():
                    src_path = resolve_image_path(row["img1"], args.img_dir, dataset_key)
                    tgt_path = resolve_image_path(row["img2"], args.img_dir, dataset_key)
                    src_embeds[idx] = get_embedding(src_path, model_name)
                    tgt_embeds[idx] = get_embedding(tgt_path, model_name)

                print("  Evaluating vanilla TIP-IM...")
                v_b, v_i, v_sc, v_sa = evaluate_attack_column(
                    subset,
                    args.vanilla_col,
                    attack_type,
                    model_name,
                    threshold,
                    src_embeds,
                    tgt_embeds,
                )

                print("  Evaluating TIP-IM + FaceSM...")
                f_b, f_i, f_sc, f_sa = evaluate_attack_column(
                    subset,
                    args.facesm_col,
                    attack_type,
                    model_name,
                    threshold,
                    src_embeds,
                    tgt_embeds,
                )

                key = f"{dataset_key}__{attack_type}__{model_name}"
                all_results[key] = {
                    "dataset": dataset_key,
                    "attack_type": attack_type,
                    "model": model_name,
                    "threshold": threshold,
                    "n_pairs": len(subset),
                    "vanilla_breach_%": nanmean_percent(v_b),
                    "facesm_breach_%": nanmean_percent(f_b),
                    "delta_breach_pp": nanmean_delta(f_b, v_b, scale=100, ndigits=2),
                    "vanilla_impact": nanmean_round(v_i),
                    "facesm_impact": nanmean_round(f_i),
                    "delta_impact": nanmean_delta(f_i, v_i, ndigits=4),
                }

                col_prefix = (
                    f"{dataset_key}__{attack_type}__{clean_model_name(model_name)}"
                )
                for i, idx in enumerate(list(subset.index)):
                    df.at[idx, f"{col_prefix}_s_clean"] = v_sc[i]
                    df.at[idx, f"{col_prefix}_vanilla_s_adv"] = v_sa[i]
                    df.at[idx, f"{col_prefix}_facesm_s_adv"] = f_sa[i]
                    df.at[idx, f"{col_prefix}_vanilla_breach"] = v_b[i]
                    df.at[idx, f"{col_prefix}_vanilla_impact"] = v_i[i]
                    df.at[idx, f"{col_prefix}_facesm_breach"] = f_b[i]
                    df.at[idx, f"{col_prefix}_facesm_impact"] = f_i[i]

    save_csv = args.save_csv or args.csv_path
    df.to_csv(save_csv, index=False)
    print(f"\nAnnotated CSV saved to {save_csv}")

    print("\n" + "=" * 82)
    print(
        f"{'Dataset':<18} {'Type':<15} {'Model':<12} {'N':>4} "
        f"{'V-B%':>6} {'SM-B%':>7} {'dB(pp)':>8} "
        f"{'V-Imp':>8} {'SM-Imp':>8} {'dImp':>8}"
    )
    print("-" * 82)
    for result in all_results.values():
        print(
            f"{result['dataset']:<18} {result['attack_type']:<15} "
            f"{result['model']:<12} {result['n_pairs']:>4} "
            f"{result['vanilla_breach_%']:>6.2f} "
            f"{result['facesm_breach_%']:>7.2f} "
            f"{result['delta_breach_pp']:>+8.2f} "
            f"{result['vanilla_impact']:>8.4f} "
            f"{result['facesm_impact']:>8.4f} "
            f"{result['delta_impact']:>+8.4f}"
        )
    print("=" * 82)

    print("\nAveraged across datasets:")
    print("-" * 60)
    for attack_type in args.attack_types:
        for model_name in args.victim_models:
            matching = [
                r
                for r in all_results.values()
                if r["attack_type"] == attack_type and r["model"] == model_name
            ]
            if not matching:
                continue
            avg_vb = np.mean([r["vanilla_breach_%"] for r in matching])
            avg_fb = np.mean([r["facesm_breach_%"] for r in matching])
            avg_vi = np.mean([r["vanilla_impact"] for r in matching])
            avg_fi = np.mean([r["facesm_impact"] for r in matching])
            print(
                f"{attack_type:<15} {model_name:<12} "
                f"V-B%={avg_vb:.2f} SM-B%={avg_fb:.2f} "
                f"dB={avg_fb - avg_vb:+.2f}pp "
                f"V-Imp={avg_vi:.4f} SM-Imp={avg_fi:.4f} "
                f"dImp={avg_fi - avg_vi:+.4f}"
            )


if __name__ == "__main__":
    main()
