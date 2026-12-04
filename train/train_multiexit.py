    synchronize(device)
    elapsed = time.perf_counter() - start
    if total == 0:
        raise RuntimeError("No training samples processed")
    peak = torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None
    return {
        "train_loss": loss_sum / total,
        "train_accuracy": correct / total,
        "epoch_time_s": elapsed,
        "peak_vram_mib": peak,
        "samples_processed": total,
    }


@torch.no_grad()
def benchmark_inference(model, features, device, repeats=10):
    model.eval()
    features = features.to(device)
    model(features)  # Warm-up, not timed.
    synchronize(device)
    start = time.perf_counter()
    for _ in range(repeats):
        model(features)
    synchronize(device)
    return {
        "inference_time_per_batch_ms": (time.perf_counter() - start) * 1000 / repeats,
        "inference_batch_size": features.shape[0],
        "inference_repeats": repeats,
    }


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    git_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())

    base = GSCDataset(split="train", root=args.data_root)
    dataset = GSC12Train(base)
    subset, indices = select_subset(dataset, args.fraction, args.seed)
    selected = [dataset.records[i] for i in indices]
    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, generator=torch.Generator().manual_seed(args.seed))

    model = DSCNN(num_classes=len(LABELS), channels=args.channels,
                  num_blocks=args.num_blocks).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)

    def class_counts(records):
        counts = Counter(r["label"] for r in records)
        return {label: counts[i] for i, label in enumerate(LABELS)}

    metadata = {
        "config": vars(args),
        "git_hash": git_hash,
        "git_dirty_before_run": git_dirty,
        "torch_version": str(torch.__version__),
        "torchaudio_version": str(torchaudio.__version__),
        "cuda_version": torch.version.cuda,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "dataset_split": "train",
        "label_protocol": "10_keywords_plus_unknown_and_background_silence",
        "labels": list(LABELS),
        "num_classes": len(LABELS),
        "original_train_speech_size": len(base),
        "full_12_class_train_size": len(dataset),
        "subset_size": len(subset),
        "actual_fraction": len(subset) / len(dataset),
        "full_class_counts": class_counts(dataset.records),
        "subset_class_counts": class_counts(selected),
        "silence_window_samples": base.target_length,
        "silence_stride_samples": base.target_length // 2,
        "silence_sample_rate": base.SAMPLE_RATE,
        "reserved_validation_noise": VALIDATION_NOISE,
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "trace_split": None,  # No energy traces in the training pilot.
    }
    write_json(output / "config.json", metadata)
    write_json(output / "train_subset.json", {
        "seed": args.seed, "split": "train", "indices": indices, "samples": selected,
    })
    print(json.dumps(metadata, indent=2), flush=True)

    with (output / "metrics.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, args.epochs + 1):
            metrics = train_one_epoch(model, loader, optimizer, criterion, device)
            metrics["epoch"] = epoch
            line = json.dumps(metrics)
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)

    # Fixed batch from the recorded subset; exclude data loading from timing.
    size = min(args.batch_size, len(subset))
    features = torch.stack([subset[i][0] for i in range(size)])
    inference = benchmark_inference(model, features, device)
    inference["subset_indices"] = indices[:size]
    write_json(output / "inference.json", inference)
    torch.save({"model_state_dict": model.state_dict(), "metadata": metadata,
                "optimizer_state_dict": optimizer.state_dict(), "epochs": args.epochs},
               output / "checkpoint.pt")
    print(json.dumps(inference, indent=2), flush=True)
    print(f"Pilot logs saved to: {output}")


if __name__ == "__main__":
    main()
